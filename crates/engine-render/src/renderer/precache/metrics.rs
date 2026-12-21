//! Scoped counts of actual device creation calls, including failed attempts.

use std::cell::RefCell;
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
};

/// Actual engine pipeline creation calls in the measured renderer scope.
/// Creation failures still count as attempts. Extension-owned raw
/// pipelines created outside the renderer scope are excluded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineCreationCounts {
    /// Material pipelines, including depth prepass and Unlit table variants.
    pub material: u64,
    /// Directional and local shadow render pipelines.
    pub shadow: u64,
    /// Other engine render pipelines, such as sky and post-processing.
    pub feature_render: u64,
    /// Compute pipelines created by the engine.
    pub compute: u64,
}

impl PipelineCreationCounts {
    /// Returns the increase from an earlier sample in the same measurement.
    pub fn since(self, before: Self) -> Self {
        Self {
            material: self.material.saturating_sub(before.material),
            shadow: self.shadow.saturating_sub(before.shadow),
            feature_render: self.feature_render.saturating_sub(before.feature_render),
            compute: self.compute.saturating_sub(before.compute),
        }
    }
}

#[derive(Default)]
pub(in crate::renderer) struct Counters([AtomicU64; 4]);

impl Counters {
    pub(in crate::renderer) fn snapshot(&self) -> PipelineCreationCounts {
        let [material, shadow, feature_render, compute] =
            self.0.each_ref().map(|total| total.load(Ordering::Relaxed));
        PipelineCreationCounts {
            material,
            shadow,
            feature_render,
            compute,
        }
    }
}

thread_local! {
    static CURRENT: RefCell<Option<Arc<Counters>>> = const { RefCell::new(None) };
}

/// Captures the current optional measurement when handing a batch to workers.
pub(in crate::renderer) fn current() -> Option<Arc<Counters>> {
    CURRENT.with(|current| current.borrow().clone())
}

pub(in crate::renderer) fn scoped<R>(counters: Option<Arc<Counters>>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Arc<Counters>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|current| {
                current.replace(self.0.take());
            });
        }
    }
    let _restore = Restore(CURRENT.with(|current| current.replace(counters)));
    f()
}

enum RenderClass {
    Material,
    Shadow,
    Feature,
}

fn render(
    device: &wgpu::Device,
    class: RenderClass,
    desc: &wgpu::RenderPipelineDescriptor<'_>,
) -> wgpu::RenderPipeline {
    let index = match class {
        RenderClass::Material => 0,
        RenderClass::Shadow => 1,
        RenderClass::Feature => 2,
    };
    count(index);
    device.create_render_pipeline(desc)
}

fn compute(
    device: &wgpu::Device,
    desc: &wgpu::ComputePipelineDescriptor<'_>,
) -> wgpu::ComputePipeline {
    count(3);
    device.create_compute_pipeline(desc)
}

fn count(index: usize) {
    CURRENT.with(|current| {
        if let Some(counters) = current.borrow().as_ref() {
            counters.0[index].fetch_add(1, Ordering::Relaxed);
        }
    });
}

/// Engine call sites classify their work at the actual wgpu creation call.
pub(crate) trait PipelineDevice {
    fn create_material_pipeline(
        &self,
        desc: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> wgpu::RenderPipeline;
    fn create_shadow_pipeline(
        &self,
        desc: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> wgpu::RenderPipeline;
    fn create_feature_pipeline(
        &self,
        desc: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> wgpu::RenderPipeline;
    fn create_engine_compute(
        &self,
        desc: &wgpu::ComputePipelineDescriptor<'_>,
    ) -> wgpu::ComputePipeline;
}

impl PipelineDevice for wgpu::Device {
    fn create_material_pipeline(
        &self,
        desc: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> wgpu::RenderPipeline {
        render(self, RenderClass::Material, desc)
    }

    fn create_shadow_pipeline(
        &self,
        desc: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> wgpu::RenderPipeline {
        render(self, RenderClass::Shadow, desc)
    }

    fn create_feature_pipeline(
        &self,
        desc: &wgpu::RenderPipelineDescriptor<'_>,
    ) -> wgpu::RenderPipeline {
        render(self, RenderClass::Feature, desc)
    }

    fn create_engine_compute(
        &self,
        desc: &wgpu::ComputePipelineDescriptor<'_>,
    ) -> wgpu::ComputePipeline {
        compute(self, desc)
    }
}
