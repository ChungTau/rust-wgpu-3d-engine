//! Tile shaders and imageblocks in a native Metal stage ([`NativeMetal`]), on this machine's GPU,
//! through `engine-render`'s headless engine. The native render pass is the application's own:
//! it sets the tile size, the imageblock sample length and the threadgroup memory on its
//! descriptor, keeps a value per pixel in an explicit imageblock (tile memory, never a texture),
//! dispatches tile kernels between draws and resolves the imageblock into the scene colour. A
//! second pass reads and writes the colour attachment itself from a tile kernel (an implicit
//! imageblock).
//!
//! Skipped (with a message) on GPUs without tile shaders.
#![cfg(target_vendor = "apple")]

use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use engine_core::Color;
use engine_ios::{NativeDevice, NativeMetal, NativeMetalCaps, NativeMetalHooks, NativePass};
use engine_render::{Engine, EngineConfig, FrameStage, FrameStages, GpuConfig, RenderMode};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLColorWriteMask, MTLDevice, MTLLibrary, MTLLoadAction, MTLPipelineOption, MTLPixelFormat,
    MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLSize, MTLStoreAction,
    MTLTileRenderPipelineDescriptor,
};

const SIZE: u32 = 64;
/// Tile size in pixels (each side).
const TILE: usize = 16;

/// Explicit imageblock (`Block`): every other pixel (a checkerboard) gets the sum of two draws'
/// weights; a tile kernel then gives every pixel its tile's average. Only tile memory ever holds
/// that checkerboard.
///
/// Implicit imageblock (`Pixel`): a checkerboard drawn into the colour attachment, which a tile
/// kernel replaces with each tile's average colour.
const SHADERS: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Vertex { float4 position [[position]]; };

vertex Vertex fullscreen(uint vid [[vertex_id]]) {
    float2 uv = float2((vid << 1) & 2, vid & 2);
    Vertex out;
    out.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

struct Block {
    float weight [[raster_order_group(0)]];
};

struct BlockOut {
    Block block [[imageblock_data]];
};

kernel void clear_weight(imageblock<Block> blocks, ushort2 lid [[thread_position_in_threadgroup]]) {
    blocks.data(lid)->weight = 0.0;
}

fragment BlockOut accumulate(Vertex in [[stage_in]], Block block [[imageblock_data]],
                             constant float& weight [[buffer(0)]]) {
    uint2 p = uint2(in.position.xy);
    BlockOut out;
    out.block.weight = block.weight + (((p.x + p.y) & 1) != 0 ? weight : 0.0);
    return out;
}

kernel void average(imageblock<Block> blocks,
                    threadgroup float* sums [[threadgroup(0)]],
                    ushort2 lid [[thread_position_in_threadgroup]],
                    ushort2 size [[threads_per_threadgroup]]) {
    uint index = lid.y * size.x + lid.x;
    uint count = size.x * size.y;
    sums[index] = blocks.data(lid)->weight;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = count / 2; stride > 0; stride /= 2) {
        if (index < stride) { sums[index] += sums[index + stride]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    blocks.data(lid)->weight = sums[0] / float(count);
}

fragment half4 resolve(Block block [[imageblock_data]]) {
    return half4(half3(block.weight), 1.0h);
}

fragment half4 checker(Vertex in [[stage_in]]) {
    uint2 p = uint2(in.position.xy);
    return ((p.x + p.y) & 1) != 0 ? half4(1.0h) : half4(0.0h, 0.0h, 0.0h, 1.0h);
}

struct Pixel {
    half4 color [[color(0)]];
};

kernel void average_color(imageblock<Pixel, imageblock_layout_implicit> pixels,
                          threadgroup float4* sums [[threadgroup(0)]],
                          ushort2 lid [[thread_position_in_threadgroup]],
                          ushort2 size [[threads_per_threadgroup]]) {
    uint index = lid.y * size.x + lid.x;
    uint count = size.x * size.y;
    Pixel pixel = pixels.read(lid);
    sums[index] = float4(pixel.color);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = count / 2; stride > 0; stride /= 2) {
        if (index < stride) { sums[index] += sums[index + stride]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    pixel.color = half4(sums[0] / float(count));
    pixels.write(pixel, lid);
}
"#;

type Pipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;

struct Pipelines {
    clear: Pipeline,
    accumulate: Pipeline,
    average: Pipeline,
    resolve: Pipeline,
    checker: Pipeline,
    average_color: Pipeline,
    /// The largest imageblock sample length among the explicit-imageblock pipelines.
    imageblock_sample_length: usize,
}

fn build(
    device: &ProtocolObject<dyn MTLDevice>,
    format: MTLPixelFormat,
) -> Result<Pipelines, String> {
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(SHADERS), None)
        .map_err(|e| format!("library: {e}"))?;
    let function = |name: &str| {
        library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or(format!("no function {name}"))
    };
    let tile = |name: &str| -> Result<Pipeline, String> {
        let descriptor = MTLTileRenderPipelineDescriptor::new();
        // SAFETY: a tile function of the library, for this pass's single colour attachment.
        unsafe { descriptor.setTileFunction(&*function(name)?) };
        let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setPixelFormat(format);
        descriptor.setThreadgroupSizeMatchesTileSize(true);
        device
            .newRenderPipelineStateWithTileDescriptor_options_reflection_error(
                &descriptor,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|e| format!("tile pipeline {name}: {e}"))
    };
    let render = |name: &str, write: bool| -> Result<Pipeline, String> {
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&*function("fullscreen")?));
        descriptor.setFragmentFunction(Some(&*function(name)?));
        let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setPixelFormat(format);
        if !write {
            attachment.setWriteMask(MTLColorWriteMask::None);
        }
        device
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|e| format!("render pipeline {name}: {e}"))
    };
    let pipelines = Pipelines {
        clear: tile("clear_weight")?,
        accumulate: render("accumulate", false)?,
        average: tile("average")?,
        resolve: render("resolve", true)?,
        checker: render("checker", true)?,
        average_color: tile("average_color")?,
        imageblock_sample_length: 0,
    };
    let length = [
        &pipelines.clear,
        &pipelines.accumulate,
        &pipelines.average,
        &pipelines.resolve,
    ]
    .iter()
    .map(|p| p.imageblockSampleLength())
    .max()
    .unwrap_or(0);
    Ok(Pipelines {
        imageblock_sample_length: length,
        ..pipelines
    })
}

#[derive(Debug, Default)]
struct Seen {
    caps: Option<NativeMetalCaps>,
    imageblock_sample_length: usize,
    error: Option<String>,
    encoded: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    /// Explicit imageblock, resolved without averaging.
    Resolve,
    /// Explicit imageblock, averaged per tile, then resolved.
    Average,
    /// The colour attachment, averaged per tile by a tile kernel.
    Attachment,
}

struct Tiles {
    mode: Mode,
    pipelines: Option<Pipelines>,
    seen: Arc<Mutex<Seen>>,
}

fn draw(encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>, pipeline: &Pipeline) {
    encoder.setRenderPipelineState(pipeline);
    // SAFETY: the vertex function generates a fullscreen triangle from three vertex ids.
    unsafe { encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3) };
}

// SAFETY: it encodes only into the encoder it is given, keeps nothing of the pass and never
// blocks; pipelines are built in `device_ready`.
unsafe impl NativeMetal for Tiles {
    fn stages(&mut self) -> FrameStages {
        FrameStages::NONE.with(FrameStage::AfterMainPass)
    }

    fn device_ready(&mut self, device: &NativeDevice<'_>) {
        let mut seen = self.seen.lock().unwrap();
        seen.caps = Some(device.caps);
        self.pipelines = None;
        if !device.caps.tile_shaders {
            return;
        }
        match build(device.device, device.scene_color_format) {
            Ok(pipelines) => {
                seen.imageblock_sample_length = pipelines.imageblock_sample_length;
                self.pipelines = Some(pipelines);
            }
            Err(error) => seen.error = Some(error),
        }
    }

    fn device_lost(&mut self) {
        self.pipelines = None;
    }

    fn encode(&mut self, _stage: FrameStage, pass: &mut NativePass<'_>) -> Result<(), String> {
        let Some(pipelines) = &self.pipelines else {
            return Ok(());
        };
        let descriptor = MTLRenderPassDescriptor::new();
        let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setTexture(Some(pass.scene_color()));
        attachment.setLoadAction(MTLLoadAction::Load);
        attachment.setStoreAction(MTLStoreAction::Store);
        descriptor.setTileWidth(TILE);
        descriptor.setTileHeight(TILE);
        if self.mode != Mode::Attachment {
            descriptor.setImageblockSampleLength(pipelines.imageblock_sample_length);
        }
        let sums = TILE * TILE * std::mem::size_of::<f32>();
        descriptor.setThreadgroupMemoryLength(4 * sums);
        let encoder = pass.render(&descriptor).ok_or("no render encoder")?;
        let threads = MTLSize {
            width: TILE,
            height: TILE,
            depth: 1,
        };

        if self.mode == Mode::Attachment {
            draw(encoder, &pipelines.checker);
            encoder.setRenderPipelineState(&pipelines.average_color);
            // SAFETY: one float4 per thread at offset 0, within the pass's threadgroup memory.
            unsafe { encoder.setThreadgroupMemoryLength_offset_atIndex(4 * sums, 0, 0) };
            encoder.dispatchThreadsPerTile(threads);
            self.seen.lock().unwrap().encoded += 1;
            return Ok(());
        }
        encoder.setRenderPipelineState(&pipelines.clear);
        encoder.dispatchThreadsPerTile(threads);
        for weight in [0.25f32, 0.75] {
            encoder.setRenderPipelineState(&pipelines.accumulate);
            // SAFETY: four bytes, read by `accumulate` as `constant float&` at buffer(0).
            unsafe {
                encoder.setFragmentBytes_length_atIndex(
                    NonNull::from(&weight).cast(),
                    std::mem::size_of::<f32>(),
                    0,
                );
                encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
        }
        if self.mode == Mode::Average {
            encoder.setRenderPipelineState(&pipelines.average);
            // SAFETY: `sums` bytes at offset 0, within the pass's threadgroup memory length.
            unsafe { encoder.setThreadgroupMemoryLength_offset_atIndex(sums, 0, 0) };
            encoder.dispatchThreadsPerTile(threads);
        }
        draw(encoder, &pipelines.resolve);
        self.seen.lock().unwrap().encoded += 1;
        Ok(())
    }
}

/// Renders one frame with the tile pass; `None` if the GPU has no tile shaders.
fn render(mode: Mode) -> Option<(engine_core::ImageData, Arc<Mutex<Seen>>)> {
    let config = EngineConfig {
        mode: RenderMode::OnDemand,
        headless_size: (SIZE, SIZE),
        ..EngineConfig::default()
    };
    let mut engine = Engine::new_headless(&GpuConfig::default(), config).expect("a Metal device");
    engine
        .scene_mut()
        .set_clear_color(Color::rgb(1.0, 0.0, 0.0));
    let seen = Arc::new(Mutex::new(Seen::default()));
    engine.set_hooks(Box::new(NativeMetalHooks::new(Tiles {
        mode,
        pipelines: None,
        seen: Arc::clone(&seen),
    })));
    let image = engine.render_to_image(SIZE, SIZE).expect("render");
    {
        let seen = seen.lock().unwrap();
        assert_eq!(seen.error, None);
        let caps = seen.caps.expect("device_ready was called");
        if !caps.tile_shaders {
            println!("skipped: no tile shaders on this GPU ({caps:?})");
            return None;
        }
        assert_eq!(seen.encoded, 1);
        println!(
            "tile shaders on {caps:?}: imageblock sample length {} bytes",
            seen.imageblock_sample_length
        );
    }
    Some((image, seen))
}

/// The scene colour is `Rgba8UnormSrgb`: linear 0.5 is stored as 188.
const HALF: u8 = 188;

#[test]
fn imageblock_values_accumulate_across_draws_and_resolve() {
    let Some((image, _)) = render(Mode::Resolve) else {
        return;
    };
    for y in 0..SIZE {
        for x in 0..SIZE {
            let expected = if (x + y) % 2 == 1 { 255 } else { 0 };
            let pixel = image.get_pixel(x, y).unwrap();
            assert_eq!(&pixel[..3], &[expected; 3], "({x}, {y})");
        }
    }
}

fn assert_half_grey(image: &engine_core::ImageData) {
    for y in 0..SIZE {
        for x in 0..SIZE {
            let pixel = image.get_pixel(x, y).unwrap();
            for channel in &pixel[..3] {
                assert!(
                    channel.abs_diff(HALF) <= 1,
                    "({x}, {y}): {pixel:?}, expected about {HALF}"
                );
            }
        }
    }
}

#[test]
fn a_tile_kernel_averages_each_tile_in_tile_memory() {
    if let Some((image, _)) = render(Mode::Average) {
        assert_half_grey(&image);
    }
}

#[test]
fn a_tile_kernel_reads_and_writes_the_colour_attachment() {
    if let Some((image, _)) = render(Mode::Attachment) {
        assert_half_grey(&image);
    }
}
