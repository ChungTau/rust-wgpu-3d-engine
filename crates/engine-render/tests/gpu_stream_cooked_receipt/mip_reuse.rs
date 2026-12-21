//! Differential evidence for the opt-in compressed texture promotion route.

use engine_render::streaming::session::SessionError;
use engine_render::streaming::texture::{Rejection, TextureStats};

use super::*;

const DIMENSIONS: [u32; 2] = [480, 240];
const ASTC: Format = Format::Astc6x6UnormSrgb;

fn camera(height: f32) -> Camera {
    Camera::new(Projection::Orthographic {
        height,
        near: 0.1,
        far: 20.0,
    })
    .looking_at(
        Vec3::new(-0.62, 0.05, 3.0),
        Vec3::new(-0.62, 0.05, 0.0),
        Vec3::Y,
    )
}

fn layout(level: u32) -> (u64, u64) {
    let [x, y] = DIMENSIONS.map(|d| (d >> level).max(1));
    let layout = ASTC.block_layout(x, y).unwrap();
    let alignment = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let staging = u64::from(layout.bytes_per_row).div_ceil(alignment)
        * alignment
        * u64::from(layout.block_rows);
    (layout.bytes, staging)
}

fn chain(base: u32) -> (u64, u64) {
    (base..DIMENSIONS[0].ilog2() + 1)
        .map(layout)
        .fold((0, 0), |(tight, staging), (bytes, padded)| {
            (tight + bytes, staging + padded)
        })
}

fn stats(fixture: &Fixture) -> TextureStats {
    fixture.renderer.texture_stats().unwrap()
}

fn finish_frame(fixture: &mut Fixture) -> UploadStats {
    let frame = fixture.encode();
    let (mut submitted, token, flushed) = fixture.submit(frame);
    fixture
        .renderer
        .publish_stream_frame(&fixture.scene, &mut submitted)
        .unwrap();
    assert!(fixture.retirement.complete(token));
    flushed
}

fn setup(reuse: MipReuse, wanted: wgpu::Features) -> Option<Fixture> {
    let context = context(wanted)?;
    if !context.device().features().contains(wanted) {
        return None;
    }
    let mut f = Fixture::with_textures(
        context,
        TextureLimits::default().max_view_samples,
        SessionLimits::default().max_uses,
        reuse,
        Some(DIMENSIONS),
    );
    f.scene.set_camera(camera(8.0));
    f.scene
        .set_node_visible(f.instance.nodes()[0].handle(), true)
        .unwrap();
    for index in 0..4 {
        f.request(index, 2);
    }
    f.draw_without_stream_receipt();
    let deadline = Instant::now() + TIMEOUT;
    loop {
        let report = f.renderer.service_streaming(&f.scene, 16, CEILING);
        if f.renderer.cooked_frame_ready() {
            finish_frame(&mut f);
        } else if !report.more
            && (0..4).all(|idx| f.info(idx).image.is_some_and(|img| img.visible_use))
            && f.hub.stats().jobs == 0
        {
            break;
        } else {
            std::thread::park_timeout(Duration::from_millis(1));
        }
        assert!(
            Instant::now() < deadline,
            "base texture did not settle: {:?}",
            f.info(0)
        );
    }
    let tail = f.info(0).image.unwrap();
    let format = if wanted.is_empty() {
        Format::Rgba8UnormSrgb
    } else {
        ASTC
    };
    assert_eq!(tail.format, format.wgpu_format().unwrap());
    assert_eq!(tail.source_base, 2);
    assert_eq!(tail.extent, [120, 60]);
    Some(f)
}

fn capture(f: &mut Fixture, height: f32) -> Vec<u8> {
    f.scene.set_camera(camera(height));
    finish_frame(f);
    f.target
        .read_pixels(f.context.device(), f.context.queue())
        .unwrap()
        .pixels
}

#[test]
fn compressed_promotion_reuses_suffix_under_padded_grants_and_matches_full_upload() {
    let Some(mut reuse) = setup(
        MipReuse::CompressedSuffix,
        wgpu::Features::TEXTURE_COMPRESSION_ASTC,
    ) else {
        return;
    };
    let mut full = setup(
        MipReuse::FullUpload,
        wgpu::Features::TEXTURE_COMPRESSION_ASTC,
    )
    .unwrap();
    let mut details = Vec::new();
    for base in (0..2).rev() {
        let (prefix, padded) = layout(base);
        let (total, _) = chain(base);
        let (suffix, _) = chain(base + 1);
        assert_eq!(prefix + suffix, total);
        let old = reuse.info(0).image.unwrap();
        let before = stats(&reuse);
        let previous_copies = before.copied_mip_bytes;
        let reads = reuse.reads.snapshot().len();

        reuse.request(0, base);
        reuse.until_ready(0, false);
        reuse.renderer.set_stream_upload_allowance(Some(padded - 1));
        assert_eq!(finish_frame(&mut reuse).texture_writes, 0);
        assert_eq!(reuse.info(0).image.unwrap().allocation, old.allocation);
        assert_eq!(stats(&reuse).device_used.gpu, before.device_used.gpu);

        reuse.renderer.set_stream_upload_allowance(Some(padded));
        let frame = reuse.encode();
        let recorded = stats(&reuse);
        assert_eq!(recorded.staged_bytes - before.staged_bytes, prefix);
        assert_eq!(recorded.copied_mip_bytes, previous_copies);
        assert_eq!(recorded.device_used.gpu - before.device_used.gpu, total);
        assert_eq!(recorded.device_used.staging, padded);
        drop(frame);
        reuse.renderer.frame_dropped();
        reuse.uploads.defer_into(&mut reuse.deferred);
        assert!(
            reuse
                .renderer
                .service_streaming(&reuse.scene, 8, CEILING)
                .changed
        );
        reuse.renderer.set_stream_upload_allowance(Some(0));
        let frame = reuse.encode();
        let (mut submitted, completion, upload) = reuse.submit(frame);
        assert_eq!(upload.texture_writes, 1);
        assert_eq!(
            stats(&reuse).submitted_bytes - before.submitted_bytes,
            prefix
        );
        assert_eq!(stats(&reuse).copied_mip_bytes - previous_copies, suffix);
        assert_eq!(reuse.info(0).image.unwrap().allocation, old.allocation);
        assert_eq!(
            reuse
                .renderer
                .publish_stream_frame(&reuse.scene, &mut submitted)
                .unwrap(),
            1
        );
        assert_eq!(stats(&reuse).device_used.staging, padded);
        assert_eq!(stats(&reuse).device_used.gpu, recorded.device_used.gpu);
        assert_eq!(reuse.renderer.trim_streaming(0), 0);
        assert!(reuse.retirement.complete(completion));
        assert_eq!(stats(&reuse).device_used.staging, 0);
        assert_eq!(
            stats(&reuse).resident_gpu_bytes,
            before.resident_gpu_bytes - suffix + total
        );
        assert_eq!(
            stats(&reuse).device_used.gpu,
            stats(&reuse).resident_gpu_bytes + stats(&reuse).retained_tail_gpu_bytes
        );
        assert_eq!(
            stats(&reuse).fresh_mip_bytes - before.fresh_mip_bytes,
            prefix
        );
        assert_eq!(
            stats(&reuse).captured_mip_bytes - before.captured_mip_bytes,
            prefix
        );
        let snapshot = reuse.reads.snapshot();
        assert_eq!(snapshot.len() - reads, 1);
        let read = &snapshot[reads];
        assert!(read.result.is_ok());
        assert!(
            reuse
                .mip_entries
                .iter()
                .any(|(range, part)| range == &read.range && *part == base)
        );
        reuse.renderer.set_stream_upload_allowance(None);

        let before_full = stats(&full);
        full.request(0, base);
        full.until_ready(0, false);
        assert_eq!(
            finish_frame(&mut full).texture_writes,
            DIMENSIONS[0].ilog2() + 1 - base
        );
        assert_eq!(
            stats(&full).submitted_bytes - before_full.submitted_bytes,
            total
        );
        assert_eq!(stats(&full).copied_mip_bytes, 0);
        for height in [1.0, 4.0, 8.0, 16.0] {
            let actual = capture(&mut reuse, height);
            assert!(
                actual
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|pixel| pixel != &actual[..4])
            );
            assert_eq!(
                actual,
                capture(&mut full, height),
                "base {base}, height {height}"
            );
        }
        assert!(reuse.info(0).image.unwrap().visible_use);
        details.push((base, total, prefix, suffix, padded));
    }
    println!(
        "compressed mip promotion on {:?} [base, control upload, prefix upload, copied, staging] {details:?}",
        reuse.context.adapter_info()
    );
    assert_eq!(stats(&reuse).mip_reuse_retries, 0);
}

#[test]
fn compressed_promotion_preserves_the_previous_selection_through_pressure_and_cancellation() {
    let Some(mut f) = setup(
        MipReuse::CompressedSuffix,
        wgpu::Features::TEXTURE_COMPRESSION_ASTC,
    ) else {
        return;
    };
    let tail = f.info(0).image.unwrap();
    let before = stats(&f);
    let (destination, _) = chain(1);
    for pressure in [
        Cost {
            gpu: f.device_budget.cap().gpu - before.device_used.gpu - destination + 1,
            ..Cost::default()
        },
        Cost {
            staging: f.device_budget.cap().staging - layout(1).1 + 1,
            ..Cost::default()
        },
    ] {
        let held = f.device_budget.reserve(pressure).unwrap();
        f.request(0, 2);
        f.request(0, 1);
        f.renderer.service_streaming(&f.scene, 32, CEILING);
        assert!(matches!(
            f.info(0).last_failure.unwrap().reason,
            Rejection::Budget
        ));
        assert_eq!(finish_frame(&mut f).texture_writes, 0);
        assert_eq!(f.info(0).image.unwrap().allocation, tail.allocation);
        drop(held);
    }

    f.until_ready(0, false);
    let frame = f.encode();
    let mut receipt = f.renderer.take_stream_receipt(&f.scene).unwrap().unwrap();
    f.request(0, 2);
    assert!(matches!(
        receipt.mark_flushed(),
        Err(SessionError::StaleTarget)
    ));
    drop(receipt);
    drop(frame);
    f.uploads.discard();
    finish_frame(&mut f);
    assert_eq!(stats(&f).flushed_bytes, before.flushed_bytes);
    assert_eq!(stats(&f).copied_mip_bytes, 0);
    assert_eq!(f.info(0).image.unwrap().allocation, tail.allocation);
    assert_eq!(stats(&f).device_used.gpu, before.device_used.gpu);
    assert_eq!(stats(&f).device_used.staging, 0);

    f.request(0, 1);
    f.until_ready(0, false);
    assert_eq!(finish_frame(&mut f).texture_writes, 1);
    let promoted = f.info(0).image.unwrap();
    assert_eq!(promoted.source_base, 1);
    f.request(0, 2);
    f.renderer.service_streaming(&f.scene, 32, CEILING);
    let demoted = f.info(0).image.unwrap();
    assert_eq!(demoted.allocation, tail.allocation);
    assert!(demoted.view_epoch > promoted.view_epoch);
    assert_eq!(finish_frame(&mut f).texture_writes, 0);
    assert_eq!(stats(&f).device_used.gpu, before.device_used.gpu);

    f.request(0, 1);
    f.until_ready(0, false);
    assert_eq!(finish_frame(&mut f).texture_writes, 1);
    assert_eq!(stats(&f).copied_mip_bytes, 2 * chain(2).0);
    f.renderer.clear_cooked_view(0);
    let charged = stats(&f).device_used.gpu;
    assert_eq!(f.renderer.trim_streaming(0), charged);
    assert_eq!(stats(&f).device_used.gpu, 0);
}

#[test]
fn enabling_mip_reuse_without_native_compression_uses_complete_raw_uploads() {
    let Some(mut f) = setup(MipReuse::CompressedSuffix, wgpu::Features::empty()) else {
        return;
    };
    let before = stats(&f);
    let format = Format::Rgba8UnormSrgb;
    let bytes: u64 = (1..DIMENSIONS[0].ilog2() + 1)
        .map(|mip| {
            let [width, height] = DIMENSIONS.map(|dim| (dim >> mip).max(1));
            format.block_layout(width, height).unwrap().bytes
        })
        .sum();
    f.request(0, 1);
    f.until_ready(0, false);
    assert_eq!(finish_frame(&mut f).texture_writes, DIMENSIONS[0].ilog2());
    assert_eq!(stats(&f).submitted_bytes - before.submitted_bytes, bytes);
    assert_eq!(stats(&f).copied_mip_bytes, 0);
    assert_eq!(
        f.info(0).image.unwrap().format,
        format.wgpu_format().unwrap()
    );
}
