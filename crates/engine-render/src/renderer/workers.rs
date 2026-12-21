//! The threads that create a frame's new pipelines: a small pool per
//! renderer, started when first needed, reused by every later batch and
//! stopped when the renderer is dropped.
//!
//! Reusing the threads keeps the set of threads that ever compile bounded.
//! That matters because wgpu-core (31) keeps the error scopes of every
//! thread that pushed one in a map keyed by `ThreadId` and never removes a
//! key, and thread ids are never reused: a fresh thread per batch would
//! grow that map for the life of the device.

use std::any::Any;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, mpsc};
use std::thread::{self, JoinHandle};

use crate::error::RenderError;

/// A panic's payload.
type Panic = Box<dyn Any + Send + 'static>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WorkerError {
    BatchStillHeld,
    MissingResult,
}

impl From<WorkerError> for RenderError {
    fn from(error: WorkerError) -> Self {
        let reason = match error {
            WorkerError::BatchStillHeld => "the batch is still held after the workers finished",
            WorkerError::MissingResult => "a completed batch is missing a job result",
        };
        Self::Validation(format!(
            "internal pipeline worker result validation failed: {reason}"
        ))
    }
}

/// The jobs of one [`run_jobs`] call, shared by the threads that run them.
trait Work: Send + Sync {
    /// Runs jobs until none is left.
    fn work(&self);
    /// Lets no thread take another job.
    fn stop(&self);
}

struct Batch<J, T, F> {
    jobs: Vec<J>,
    run: F,
    measurement: Option<Arc<super::precache::metrics::Counters>>,
    next: AtomicUsize,
    /// By position in `jobs`.
    results: Mutex<Vec<Option<T>>>,
}

impl<J, T, F> Batch<J, T, F> {
    fn finish(self: Arc<Self>) -> Result<Vec<T>, WorkerError> {
        // Workers release their batch reference before reporting completion.
        // Any job panic has already been sent back to the caller.
        let batch = Arc::into_inner(self).ok_or(WorkerError::BatchStillHeld)?;
        batch
            .results
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner)
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or(WorkerError::MissingResult)
    }
}

impl<J, T, F> Work for Batch<J, T, F>
where
    J: Send + Sync,
    T: Send,
    F: Fn(&J) -> T + Send + Sync,
{
    fn work(&self) {
        let run = || loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(job) = self.jobs.get(i) else {
                return;
            };
            let result = (self.run)(job);
            self.results.lock().unwrap_or_else(PoisonError::into_inner)[i] = Some(result);
        };
        if let Some(measurement) = &self.measurement {
            super::precache::metrics::scoped(Some(Arc::clone(measurement)), run);
        } else {
            run();
        }
    }

    fn stop(&self) {
        self.next.fetch_max(self.jobs.len(), Ordering::Relaxed);
    }
}

/// A batch handed to one pool thread.
struct Task {
    work: Arc<dyn Work>,
    done: mpsc::Sender<Done>,
}

/// A pool thread is done with a batch (it no longer holds it).
struct Done {
    worker: u64,
    /// Its panic, if a job (or the setup function) panicked: the thread has
    /// then ended.
    panic: Option<Panic>,
}

struct Worker {
    id: u64,
    tasks: mpsc::Sender<Task>,
    thread: JoinHandle<()>,
}

/// The threads of a renderer that help create pipelines (see the module
/// documentation). Holds nothing of a batch between calls: the device and
/// the jobs are only borrowed by a thread while the call that handed them
/// out waits.
#[derive(Default)]
pub(super) struct WorkerPool {
    workers: Vec<Worker>,
    next_id: u64,
    /// Threads started so far (also those that ended after a panic).
    started: u64,
    spawn_failure_logged: bool,
}

impl WorkerPool {
    /// Threads started over the pool's life.
    #[cfg(test)]
    pub(super) fn started(&self) -> u64 {
        self.started
    }

    /// Starts threads until there are `count` (fewer if the system refuses
    /// one), each running `setup` first.
    fn grow(&mut self, count: usize, setup: Option<fn()>) {
        while self.workers.len() < count {
            let (tasks, receiver) = mpsc::channel();
            let id = self.next_id;
            let spawned = thread::Builder::new()
                .name("w3d-pipelines".to_owned())
                .spawn(move || serve(id, setup, receiver));
            match spawned {
                Ok(thread) => {
                    self.next_id += 1;
                    self.started += 1;
                    self.workers.push(Worker { id, tasks, thread });
                }
                Err(error) => {
                    if self.spawn_failure_logged {
                        log::debug!(
                            "w3d: could not start a pipeline thread ({error}); \
                             compiling on {} helper threads",
                            self.workers.len()
                        );
                    } else {
                        self.spawn_failure_logged = true;
                        log::warn!(
                            "w3d: could not start a pipeline thread ({error}); \
                             compiling on {} helper threads",
                            self.workers.len()
                        );
                    }
                    return;
                }
            }
        }
    }

    /// Stops and joins the thread `id` (it has ended or is about to).
    fn retire(&mut self, id: u64) {
        if let Some(i) = self.workers.iter().position(|w| w.id == id) {
            let worker = self.workers.remove(i);
            drop(worker.tasks);
            // Its panic was already reported through `Done`.
            let _ = worker.thread.join();
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        // Closing every channel first lets the threads end together.
        let threads: Vec<_> = self
            .workers
            .drain(..)
            .map(|Worker { tasks, thread, .. }| {
                drop(tasks);
                thread
            })
            .collect();
        for thread in threads {
            let _ = thread.join();
        }
    }
}

/// A pool thread: runs `setup`, then the batches it is given until the
/// pool closes its channel. It ends after a panic (in `setup` or a job),
/// which it reports with the next batch it gets.
fn serve(id: u64, setup: Option<fn()>, tasks: mpsc::Receiver<Task>) {
    let mut failed = setup.and_then(|setup| panic::catch_unwind(setup).err());
    while let Ok(Task { work, done }) = tasks.recv() {
        let panic = failed
            .take()
            .or_else(|| panic::catch_unwind(AssertUnwindSafe(|| work.work())).err());
        let ended = panic.is_some();
        // Let go of the batch (and the device its jobs hold) before the
        // caller is told: it then holds the only reference.
        drop(work);
        let _ = done.send(Done { worker: id, panic });
        if ended {
            return;
        }
    }
}

/// Waits for the pool threads that took part in a batch: by
/// [`Join::finish`], or when dropped (the calling thread panicked), after
/// letting them take no further job. Either way no thread uses the batch
/// once this is gone, and threads that panicked leave the pool.
struct Join<'a> {
    pool: &'a mut WorkerPool,
    batch: &'a dyn Work,
    replies: mpsc::Receiver<Done>,
    outstanding: usize,
}

impl Join<'_> {
    /// Waits for every thread; returns the panic of the first (in the
    /// order they were started) that panicked.
    fn finish(mut self) -> Option<Panic> {
        let mut first: Option<(u64, Panic)> = None;
        while self.outstanding > 0 {
            let Ok(done) = self.replies.recv() else {
                break;
            };
            self.outstanding -= 1;
            if let Some(panic) = done.panic {
                self.pool.retire(done.worker);
                if first
                    .as_ref()
                    .is_none_or(|(worker, _)| done.worker < *worker)
                {
                    first = Some((done.worker, panic));
                }
            }
        }
        first.map(|(_, panic)| panic)
    }
}

impl Drop for Join<'_> {
    fn drop(&mut self) {
        if self.outstanding == 0 {
            return;
        }
        self.batch.stop();
        while self.outstanding > 0 {
            let Ok(done) = self.replies.recv() else {
                break;
            };
            self.outstanding -= 1;
            if done.panic.is_some() {
                self.pool.retire(done.worker);
            }
        }
    }
}

/// Runs `run` for each of `jobs` on up to `threads` threads, the calling
/// one included, and returns the results in the order of `jobs`. The
/// calling thread first runs `first` (while the pool's threads already
/// take jobs), then takes jobs too, then waits for the others.
///
/// The helpers are `pool`'s threads, started on first need (each runs
/// `setup` once, first) and kept for later calls. Each takes the next job
/// until none is left, so the calling thread never waits for a job that
/// has not started, and a thread that cannot be started only leaves more
/// work to the others. With one thread, or fewer than two jobs, no other
/// thread takes part: `first`, then the jobs in order. Whatever happens,
/// no thread runs a job of this call once it returns or unwinds. A panic
/// in a job, or in `setup`, reaches the caller with its payload. A batch
/// protocol failure returns an error with no partial results and does not
/// repeat the jobs.
pub(super) fn run_jobs<J, T, R>(
    pool: &mut WorkerPool,
    jobs: Vec<J>,
    threads: usize,
    setup: Option<fn()>,
    run: impl Fn(&J) -> T + Send + Sync + 'static,
    first: impl FnOnce() -> R,
) -> (R, Result<Vec<T>, WorkerError>)
where
    J: Send + Sync + 'static,
    T: Send + 'static,
{
    let helpers = threads.min(jobs.len()).saturating_sub(1);
    if helpers == 0 {
        let first = first();
        return (first, Ok(jobs.iter().map(run).collect()));
    }
    pool.grow(helpers, setup);
    let count = jobs.len();
    let batch = Arc::new(Batch {
        jobs,
        run,
        measurement: super::precache::metrics::current(),
        next: AtomicUsize::new(0),
        results: Mutex::new((0..count).map(|_| None).collect()),
    });
    let (done, replies) = mpsc::channel();
    let mut outstanding = 0;
    let mut gone = Vec::new();
    for worker in pool.workers.iter().take(helpers) {
        let task = Task {
            work: batch.clone(),
            done: done.clone(),
        };
        // A thread that already ended (it cannot, short of a bug) gives
        // the task back: the others do its share.
        match worker.tasks.send(task) {
            Ok(()) => outstanding += 1,
            Err(_) => gone.push(worker.id),
        }
    }
    drop(done);
    let join = Join {
        pool,
        batch: &*batch,
        replies,
        outstanding,
    };
    for id in gone {
        join.pool.retire(id);
    }
    let first = first();
    batch.work();
    if let Some(panic) = join.finish() {
        panic::resume_unwind(panic);
    }
    (first, batch.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::panic::catch_unwind;
    use std::sync::atomic::AtomicU32;
    use std::thread::ThreadId;
    use std::time::Duration;

    fn ids(pool: &mut WorkerPool, jobs: usize, threads: usize) -> Vec<ThreadId> {
        let ((), ids) = run_jobs(
            pool,
            (0..jobs).collect(),
            threads,
            None,
            |_: &usize| {
                // Long enough that every thread takes a job.
                thread::sleep(Duration::from_millis(2));
                thread::current().id()
            },
            || (),
        );
        ids.expect("completed batch")
    }

    #[test]
    fn batches_reuse_the_same_threads() {
        let mut pool = WorkerPool::default();
        let mut seen = HashSet::new();
        for batch in 0..40 {
            seen.extend(ids(&mut pool, 2 + batch % 7, 4));
        }
        // The calling thread and three helpers, started once.
        assert!(seen.len() <= 4, "{} distinct threads", seen.len());
        assert!(seen.len() > 1, "helpers took jobs");
        assert_eq!(pool.started(), 3);
    }

    #[test]
    fn results_are_in_the_order_of_the_jobs() {
        let mut pool = WorkerPool::default();
        for threads in [1, 2, 4, 9] {
            let (first, out) = run_jobs(
                &mut pool,
                (0..100u32).collect(),
                threads,
                None,
                |&i: &u32| i * 3,
                || "first",
            );
            assert_eq!(first, "first");
            assert_eq!(out, Ok((0..100).map(|i| i * 3).collect::<Vec<_>>()));
        }
    }

    #[test]
    fn incomplete_batch_returns_no_partial_results() {
        let batch = Arc::new(Batch {
            jobs: vec![1u32, 2, 3],
            run: |job: &u32| *job,
            measurement: None,
            next: AtomicUsize::new(3),
            results: Mutex::new(vec![Some(1), None, Some(3)]),
        });
        assert_eq!(batch.finish(), Err(WorkerError::MissingResult));
    }

    #[test]
    fn batch_still_held_by_a_worker_returns_an_error() {
        let batch = Arc::new(Batch {
            jobs: vec![1u32],
            run: |job: &u32| *job,
            measurement: None,
            next: AtomicUsize::new(1),
            results: Mutex::new(vec![Some(1)]),
        });
        let worker = batch.clone();
        assert_eq!(batch.finish(), Err(WorkerError::BatchStillHeld));
        assert_eq!(Arc::strong_count(&worker), 1);
    }

    #[test]
    fn one_thread_or_one_job_starts_nothing() {
        let mut pool = WorkerPool::default();
        let caller = thread::current().id();
        assert!(ids(&mut pool, 8, 1).iter().all(|&id| id == caller));
        assert!(ids(&mut pool, 1, 4).iter().all(|&id| id == caller));
        assert_eq!(pool.started(), 0);
    }

    static SETUPS: AtomicU32 = AtomicU32::new(0);

    #[test]
    fn setup_runs_once_per_thread() {
        let mut pool = WorkerPool::default();
        for _ in 0..10 {
            let ((), results) = run_jobs(
                &mut pool,
                (0..6).collect(),
                3,
                Some(|| {
                    SETUPS.fetch_add(1, Ordering::SeqCst);
                }),
                |&i: &i32| i,
                || (),
            );
            assert!(results.is_ok());
        }
        assert_eq!(SETUPS.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_panic_reaches_the_caller_and_the_pool_recovers() {
        let mut pool = WorkerPool::default();
        // Warm up: three helpers.
        ids(&mut pool, 8, 4);
        let result = catch_unwind(AssertUnwindSafe(|| {
            run_jobs(
                &mut pool,
                (0..32).collect(),
                4,
                None,
                |&i: &i32| {
                    thread::sleep(Duration::from_millis(1));
                    if i == 7 {
                        panic!("job seven failed");
                    }
                    i
                },
                || (),
            )
        }));
        let panic = result.expect_err("the panic reaches the caller");
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"job seven failed"));
        // The pool still works: a thread whose job panicked was replaced.
        let (_, out) = run_jobs(
            &mut pool,
            (0..16).collect(),
            4,
            None,
            |&i: &i32| i + 1,
            || (),
        );
        assert_eq!(out, Ok((1..17).collect::<Vec<_>>()));
        assert!(pool.started() <= 4 + 1, "{}", pool.started());
    }

    #[test]
    fn a_panic_on_the_calling_thread_waits_for_the_helpers() {
        let mut pool = WorkerPool::default();
        let running = Arc::new(AtomicU32::new(0));
        let observed = running.clone();
        let result = catch_unwind(AssertUnwindSafe(|| {
            run_jobs(
                &mut pool,
                (0..64).collect(),
                4,
                None,
                move |_: &i32| {
                    running.fetch_add(1, Ordering::SeqCst);
                    thread::sleep(Duration::from_millis(1));
                    running.fetch_sub(1, Ordering::SeqCst);
                },
                || panic!("first failed"),
            )
        }));
        assert!(result.is_err());
        // Nothing of the batch runs any more.
        assert_eq!(observed.load(Ordering::SeqCst), 0);
        assert_eq!(Arc::strong_count(&observed), 1, "the batch was let go");
    }
}
