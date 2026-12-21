struct SurfaceSettings {
    fog_color_density: vec4<f32>,
    fog_height_aa: vec4<f32>, // reference height, falloff, variance scale, variance limit
    glass_ior_transmit: vec4<f32>, // 0 disables glass, y enables environment transmission, z is premultiplied
};

@group(2) @binding(4) var<uniform> surface_settings: SurfaceSettings;

fn surface_ray(point: vec3<f32>) -> vec4<f32> {
    // The homogeneous row's xyz is zero only for an orthographic projection.
    let projective = vec3<f32>(frame.view_proj[0].w, frame.view_proj[1].w, frame.view_proj[2].w);
    if dot(projective, projective) < 1e-12 {
        let towards_camera = safe_normalize(vec3<f32>(frame.view[0].z, frame.view[1].z, frame.view[2].z));
        let depth = max(0.0, -(frame.view * vec4<f32>(point, 1.0)).z);
        return vec4<f32>(towards_camera, depth);
    }
    let towards_camera = frame.camera_position.xyz - point;
    return vec4<f32>(safe_normalize(towards_camera), length(towards_camera));
}

fn surface_fog(rgb: vec3<f32>, point: vec3<f32>, alpha: f32) -> vec3<f32> {
    let density = surface_settings.fog_color_density.a;
    if density == 0.0 {
        return rgb;
    }
    let ray = surface_ray(point);
    if !(ray.w > 0.0) {
        return rgb;
    }
    let camera_height = point.y + ray.y * ray.w;
    let low = min(point.y, camera_height) - surface_settings.fog_height_aa.x;
    let falloff = surface_settings.fog_height_aa.y;
    var scale = 1.0;
    var relative_density = 1.0;
    if falloff > 0.0 {
        let span = clamp(abs(camera_height - point.y) * falloff, 0.0, 1e20);
        relative_density = exp(clamp(-falloff * low, -80.0, 20.0));
        if span < 0.01 {
            scale = 1.0 - span * 0.5 + span * span / 6.0;
        } else {
            scale = (1.0 - exp(-span)) / span;
        }
    }
    let optical = min(80.0, min(ray.w, 1e12) * density * relative_density * scale);
    let transmission = exp(-optical);
    let fog_color = surface_settings.fog_color_density.rgb
        * select(1.0, alpha, surface_settings.glass_ior_transmit.z != 0.0);
    return mix(fog_color, rgb, transmission);
}
