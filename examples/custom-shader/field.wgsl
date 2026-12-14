// Height-field material of the custom-shader example.
//
// The engine's shader prelude (frame globals, `InstanceInput`, helpers) is
// prepended by the example at registration time.
//
// The mesh is a set of flat square tiles. Besides the position, every
// vertex carries two attributes whose meaning only this example knows:
//
//   @location(5) field: vec2<f32>  position inside its tile, 0..1
//   @location(6) tile:  u32        index of its tile
//
// Two application storage buffers are bound in @group(2):
//
//   binding 0  `table`  the displacement table, rewritten by the CPU every
//                       frame: time, wave parameters and colour ramp
//   binding 1  `lift`   one vec4 per tile, written by a compute pass every
//                       frame (x = vertical offset, y = glow)
//
// The vertex shader displaces each vertex by the sum of the waves in the
// table plus its tile's lift, and derives the normal analytically.

struct Wave {
    // xy = unit direction of travel, z = amplitude, w = wavelength.
    shape: vec4<f32>,
    // x = speed (units per second), y = phase offset, zw unused.
    motion: vec4<f32>,
};

struct DisplacementTable {
    // x = time (s), y = number of active waves (<= 4), z = lift
    // amplitude, w = lift speed.
    header: vec4<f32>,
    // x = tiles per side, y = tile pitch (world units), zw unused.
    grid: vec4<f32>,
    // Colour ramp from troughs to crests (linear RGB, a unused).
    low_color: vec4<f32>,
    high_color: vec4<f32>,
    glow_color: vec4<f32>,
    waves: array<Wave, 4>,
};

@group(2) @binding(0) var<storage, read> table: DisplacementTable;
@group(2) @binding(1) var<storage, read> lift: array<vec4<f32>>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(5) field: vec2<f32>,
    @location(6) tile: u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) field: vec2<f32>,
    @location(3) height: f32,
    @location(4) glow: f32,
};

// Height of the wave sum at `p` and its partial derivatives:
// (h, dh/dx, dh/dz).
fn waves_at(p: vec2<f32>) -> vec3<f32> {
    var result = vec3<f32>(0.0);
    let count = min(u32(table.header.y), 4u);
    for (var i = 0u; i < count; i = i + 1u) {
        let wave = table.waves[i];
        let k = 6.2831853 / max(wave.shape.w, 0.001);
        let phase = k * (dot(wave.shape.xy, p) - wave.motion.x * table.header.x) + wave.motion.y;
        let amplitude = wave.shape.z;
        result.x = result.x + amplitude * sin(phase);
        let slope = amplitude * k * cos(phase);
        result.y = result.y + slope * wave.shape.x;
        result.z = result.z + slope * wave.shape.y;
    }
    return result;
}

@vertex
fn vs_main(vertex: VertexInput, instance: InstanceInput) -> VertexOutput {
    let model = instance_model(instance);
    let base = model * vec4<f32>(vertex.position, 1.0);
    let wave = waves_at(base.xz);
    let tile = lift[vertex.tile];
    let height = wave.x + tile.x;
    let world = vec3<f32>(base.x, base.y + height, base.z);

    var out: VertexOutput;
    out.clip_position = frame.view_proj * vec4<f32>(world, 1.0);
    out.world_position = world;
    out.world_normal = normal_matrix(model) * vec3<f32>(-wave.y, 1.0, -wave.z);
    out.field = vertex.field;
    out.height = height;
    out.glow = tile.y;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Colour ramp by height, plus the tile's glow.
    let t = smoothstep(-0.45, 0.45, in.height);
    var color = mix(table.low_color.rgb, table.high_color.rgb, t);
    color = color + table.glow_color.rgb * in.glow * in.glow;

    // Darken the tile rims, using the per-vertex field coordinate.
    let edge = min(min(in.field.x, 1.0 - in.field.x), min(in.field.y, 1.0 - in.field.y));
    color = color * mix(0.35, 1.0, smoothstep(0.0, 0.07, edge));

    // Lambert plus a soft Blinn-Phong highlight.
    let n = safe_normalize(in.world_normal);
    let l = frame.light_direction.xyz;
    let v = safe_normalize(frame.camera_position.xyz - in.world_position);
    let h = safe_normalize(l + v);
    let diffuse = frame.ambient.rgb + frame.light_color.rgb * max(dot(n, l), 0.0);
    let specular = frame.light_color.rgb * pow(max(dot(n, h), 0.0), 64.0) * 0.25;
    return encode_output(vec4<f32>(color * diffuse + specular, 1.0));
}
