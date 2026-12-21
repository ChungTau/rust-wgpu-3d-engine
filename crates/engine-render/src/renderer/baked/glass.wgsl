fn surface_roughness(roughness: f32, normal: vec3<f32>) -> f32 {
    let settings = surface_settings.fog_height_aa.zw;
    if settings.x == 0.0 || settings.y == 0.0 {
        return roughness;
    }
    // The caller evaluates this before any per-fragment cutoff.
    let dx = dpdx(normal);
    let dy = dpdy(normal);
    let variance = min(settings.y, settings.x * (dot(dx, dx) + dot(dy, dy)));
    let alpha = roughness * roughness;
    return sqrt(sqrt(clamp(alpha * alpha + variance, 0.0, 1.0)));
}

fn thin_glass(in: VertexOutput, front_facing: bool, base: vec4<f32>, shading_normal: vec3<f32>, roughness: f32) -> vec4<f32> {
    let ior = surface_settings.glass_ior_transmit.x;
    let eta = select(ior, 1.0 / ior, front_facing);
    let view = surface_ray(in.world_position).xyz;
    let normal = select(shading_normal, -shading_normal, dot(shading_normal, view) < 0.0);
    let incident = -view;
    let reflected_ray = reflect(incident, normal);
    let refracted_ray = refract(incident, normal, eta);
    let tir = dot(refracted_ray, refracted_ray) < 1e-8;
    let f0_term = (ior - 1.0) / (ior + 1.0);
    let f0 = f0_term * f0_term;
    let cos_incident = clamp(dot(normal, view), 0.0, 1.0);
    let cos_refracted = clamp(dot(-normal, refracted_ray), 0.0, 1.0);
    let cosine = select(cos_incident, cos_refracted, !front_facing && !tir);
    let schlick = f0 + (1.0 - f0) * pow(1.0 - cosine, 5.0);
    let fresnel = select(select(schlick, 0.0, ior == 1.0), 1.0, tir);
    let reflection = surface_probe_radiance(in.world_position, reflected_ray, roughness);
    let coverage = clamp(base.a, 0.0, 1.0);
    if surface_settings.glass_ior_transmit.y != 0.0 && !tir {
        let transmission = surface_probe_radiance(in.world_position, refracted_ray, roughness) * base.rgb;
        let light = mix(transmission, reflection, fresnel);
        return vec4<f32>(surface_fog(light, in.world_position, coverage), coverage);
    }
    // Straight alpha represents how much reflection is composited over
    // the previously rendered color. The existing blend supplies the rest.
    return vec4<f32>(surface_fog(reflection, in.world_position, coverage), coverage * fresnel);
}
