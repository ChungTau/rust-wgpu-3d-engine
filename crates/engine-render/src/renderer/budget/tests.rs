#![cfg(test)]

use super::*;

#[test]
fn texture_sizes_round_each_mip_and_preserve_array_layers() {
    let array = TextureShape {
        size: wgpu::Extent3d {
            width: 7,
            height: 5,
            depth_or_array_layers: 3,
        },
        dimension: wgpu::TextureDimension::D2,
        mip_levels: 3,
        samples: 1,
        format: wgpu::TextureFormat::Bc7RgbaUnorm,
    };
    assert_eq!(array.bytes(), Some((4 + 1 + 1) * 3 * 16));
    let volume = TextureShape {
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R8Unorm,
        ..array
    };
    assert_eq!(volume.bytes(), Some(7 * 5 * 3 + 3 * 2 + 1));
    assert_eq!(
        TextureShape {
            format: wgpu::TextureFormat::Depth24PlusStencil8,
            ..array
        }
        .bytes(),
        None,
    );
    assert_eq!(
        TextureShape {
            size: wgpu::Extent3d {
                width: u32::MAX,
                height: u32::MAX,
                depth_or_array_layers: 1,
            },
            mip_levels: 1,
            samples: 4,
            format: wgpu::TextureFormat::Rgba8Unorm,
            ..array
        }
        .bytes(),
        None,
    );
}

#[test]
fn simultaneous_sample_peak_is_not_the_sum_of_category_peaks() {
    let mut peak = SampledMemoryPeak::default();
    peak.observe(
        Cost {
            cpu: 16,
            staging: 4,
            gpu: 12,
            slots: 0,
        },
        false,
    );
    peak.observe(
        Cost {
            cpu: 20,
            staging: 8,
            gpu: 10,
            slots: 0,
        },
        false,
    );
    assert_eq!(peak.simultaneous_bytes, 38);
    assert_eq!(peak.categories.gpu, 12);
    assert_eq!(peak.categories.cpu, 20);
    assert_eq!(peak.categories.staging, 8);
    peak.observe(
        Cost {
            cpu: u64::MAX,
            staging: 1,
            gpu: 0,
            slots: 0,
        },
        true,
    );
    assert_eq!(peak.simultaneous_bytes, 38);
    assert_eq!(peak.samples, 3);
}

#[test]
fn duplicate_source_arcs_are_counted_at_one_owner() {
    let data = Arc::new(vec![0; 256]);
    let mut collector = Collector::default();
    collector.shared_bytes(&data);
    collector.shared_bytes(&Arc::clone(&data));
    assert_eq!(collector.inventory.ordinary.cpu, 256);
}
