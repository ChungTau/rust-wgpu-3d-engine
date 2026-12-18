macro_rules! owned_handle {
    ($(#[$doc:meta])* $name:ident, $raw:ty) => {
        $(#[$doc])*
        ///
        /// An opaque handle: its fields are private and it has no safe
        /// accessor of the wgpu object it wraps. Cloning it is cheap.
        #[derive(Clone, Debug)]
        pub struct $name {
            pub(crate) raw: $raw,
            pub(crate) generation: u64,
        }

        impl $name {
            /// The generation of the device it was made on.
            pub fn generation(&self) -> u64 {
                self.generation
            }

            // trusted: begin
            /// The wrapped wgpu object.
            ///
            /// # Safety
            ///
            /// The object leads to its device and the device's queue. The
            /// caller keeps the contract of
            /// [`FrameContext::trusted`](crate::FrameContext::trusted): it
            /// only creates resources, encodes and stages with it (and what
            /// it reaches from it), never submits, presents, writes the
            /// queue, polls, waits or maps, and keeps no queue.
            #[allow(unsafe_code)]
            pub unsafe fn as_raw(&self) -> &$raw {
                &self.raw
            }
            // trusted: end
        }
    };
}

macro_rules! borrowed_handle {
    ($(#[$doc:meta])* $name:ident, $owned:ident, $raw:ty) => {
        $(#[$doc])*
        ///
        /// Opaque like the owned handles: private fields, no safe accessor
        /// of the wgpu object. Made from a `&`
        #[doc = concat!("[`", stringify!($owned), "`]")]
        /// (`From`), handed out by the engine, or wrapped by an owner
        /// (`new`).
        #[derive(Clone, Copy, Debug)]
        pub struct $name<'a> {
            pub(crate) raw: &'a $raw,
            pub(crate) generation: u64,
        }

        impl<'a> $name<'a> {
            // trusted: begin
            /// Wraps `raw`, an object of device generation `generation`.
            /// Only code that holds the object can call it, so it is safe;
            /// owners use it to hand their objects to restricted code.
            pub fn new(raw: &'a $raw, generation: u64) -> Self {
                Self { raw, generation }
            }
            // trusted: end

            /// The generation of the device the object was made on.
            pub fn generation(&self) -> u64 {
                self.generation
            }

            // trusted: begin
            /// The referenced wgpu object.
            ///
            /// # Safety
            ///
            /// As for the owned handles' `as_raw`: the contract of
            /// [`FrameContext::trusted`](crate::FrameContext::trusted).
            #[allow(unsafe_code)]
            pub unsafe fn as_raw(&self) -> &'a $raw {
                self.raw
            }
            // trusted: end
        }

        impl<'a> From<&'a $owned> for $name<'a> {
            fn from(handle: &'a $owned) -> Self {
                Self {
                    raw: &handle.raw,
                    generation: handle.generation,
                }
            }
        }
    };
}

owned_handle!(
    /// A GPU buffer made with [`Gpu::create_buffer`](crate::ext::Gpu::create_buffer).
    Buffer,
    wgpu::Buffer
);
owned_handle!(
    /// A GPU texture made with [`Gpu::create_texture`](crate::ext::Gpu::create_texture).
    Texture,
    wgpu::Texture
);
owned_handle!(
    /// A view of a [`Texture`].
    TextureView,
    wgpu::TextureView
);
owned_handle!(
    /// A sampler made with [`Gpu::create_sampler`](crate::ext::Gpu::create_sampler).
    Sampler,
    wgpu::Sampler
);
owned_handle!(
    /// A shader module made with [`Gpu::create_shader`](crate::ext::Gpu::create_shader) (validated WGSL).
    ShaderModule,
    wgpu::ShaderModule
);
owned_handle!(
    /// A bind group layout.
    BindGroupLayout,
    wgpu::BindGroupLayout
);
owned_handle!(
    /// A bind group made with [`Gpu::create_bind_group`](crate::ext::Gpu::create_bind_group).
    BindGroup,
    wgpu::BindGroup
);
owned_handle!(
    /// A render pipeline made with [`Gpu::create_render_pipeline`](crate::ext::Gpu::create_render_pipeline).
    RenderPipeline,
    wgpu::RenderPipeline
);
owned_handle!(
    /// A compute pipeline made with [`Gpu::create_compute_pipeline`](crate::ext::Gpu::create_compute_pipeline).
    ComputePipeline,
    wgpu::ComputePipeline
);

borrowed_handle!(
    /// A borrowed buffer: a [`Buffer`] or an engine buffer
    /// ([`FrameContext::storage_buffer`](crate::FrameContext::storage_buffer)).
    BufferRef,
    Buffer,
    wgpu::Buffer
);
borrowed_handle!(
    /// A borrowed texture view: a [`TextureView`] or an engine view
    /// ([`FrameContext::output_view`](crate::FrameContext::output_view),
    /// [`FrameContext::scene_color`](crate::FrameContext::scene_color), …).
    TextureViewRef,
    TextureView,
    wgpu::TextureView
);
borrowed_handle!(
    /// A borrowed bind group: a [`BindGroup`] or the engine's
    /// ([`FrameContext::frame_globals`](crate::FrameContext::frame_globals)).
    BindGroupRef,
    BindGroup,
    wgpu::BindGroup
);
borrowed_handle!(
    /// A borrowed bind group layout: a [`BindGroupLayout`] or the engine's
    /// ([`FrameContext::frame_globals_layout`](crate::FrameContext::frame_globals_layout)).
    BindGroupLayoutRef,
    BindGroupLayout,
    wgpu::BindGroupLayout
);

impl Buffer {
    /// Size in bytes.
    pub fn size(&self) -> u64 {
        self.raw.size()
    }

    /// Usage flags.
    pub fn usage(&self) -> wgpu::BufferUsages {
        self.raw.usage()
    }
}

impl BufferRef<'_> {
    /// Size in bytes.
    pub fn size(&self) -> u64 {
        self.raw.size()
    }

    /// Usage flags.
    pub fn usage(&self) -> wgpu::BufferUsages {
        self.raw.usage()
    }
}

impl Texture {
    /// A view of the texture.
    pub fn create_view(&self, desc: &wgpu::TextureViewDescriptor<'_>) -> TextureView {
        TextureView {
            raw: self.raw.create_view(desc),
            generation: self.generation,
        }
    }

    /// Size of mip level 0.
    pub fn size(&self) -> wgpu::Extent3d {
        self.raw.size()
    }

    /// Texel format.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.raw.format()
    }

    /// Usage flags.
    pub fn usage(&self) -> wgpu::TextureUsages {
        self.raw.usage()
    }

    /// Number of mip levels.
    pub fn mip_level_count(&self) -> u32 {
        self.raw.mip_level_count()
    }

    /// Samples per texel.
    pub fn sample_count(&self) -> u32 {
        self.raw.sample_count()
    }

    /// Dimension.
    pub fn dimension(&self) -> wgpu::TextureDimension {
        self.raw.dimension()
    }
}

impl RenderPipeline {
    /// The layout of bind group `index` (derived from the shader or
    /// explicit). An index past the pipeline's groups is a device error.
    pub fn bind_group_layout(&self, index: u32) -> BindGroupLayout {
        BindGroupLayout {
            raw: self.raw.get_bind_group_layout(index),
            generation: self.generation,
        }
    }
}

impl ComputePipeline {
    /// The layout of bind group `index` (derived from the shader or
    /// explicit). An index past the pipeline's groups is a device error.
    pub fn bind_group_layout(&self, index: u32) -> BindGroupLayout {
        BindGroupLayout {
            raw: self.raw.get_bind_group_layout(index),
            generation: self.generation,
        }
    }
}
