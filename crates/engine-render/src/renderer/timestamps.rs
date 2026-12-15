//! GPU timestamps of the main pass, written for the caller into its query set. Resolving and
//! reading them back is the caller's: on Metal a pass's end timestamp is only guaranteed once its
//! command buffer has completed, so it cannot be resolved in the frame's own command buffer.

/// Where the next frame's main-pass timestamps go: queries `first` (start) and `first + 1` (end).
#[derive(Debug)]
pub(super) struct Destination {
    pub(super) queries: wgpu::QuerySet,
    pub(super) first: u32,
}

impl Destination {
    /// The timestamp writes of a pass that starts the timed span (`start`)
    /// and/or ends it (`end`). With a depth prepass the span runs from the
    /// prepass's start to the main pass's end.
    pub(super) fn pass_writes(
        &self,
        start: bool,
        end: bool,
    ) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: start.then_some(self.first),
            end_of_pass_write_index: end.then_some(self.first + 1),
        }
    }
}
