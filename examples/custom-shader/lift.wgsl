// Compute pass of the custom-shader example: writes one `vec4` per tile
// into the `lift` buffer, which the material's vertex shader reads in the
// same frame. A ring-shaped pulse travels outwards from the centre:
//
//   lift.x = lift amplitude * sin(distance * 0.9 - time * lift speed)
//   lift.y = glow, the positive part of the same pulse
//
// It reads the same displacement table as the material (time, grid size
// and lift parameters).

struct Wave {
    shape: vec4<f32>,
    motion: vec4<f32>,
};

struct DisplacementTable {
    header: vec4<f32>,
    grid: vec4<f32>,
    low_color: vec4<f32>,
    high_color: vec4<f32>,
    glow_color: vec4<f32>,
    waves: array<Wave, 4>,
};

@group(0) @binding(0) var<storage, read> table: DisplacementTable;
@group(0) @binding(1) var<storage, read_write> lift: array<vec4<f32>>;

@compute @workgroup_size(64)
fn update_lift(@builtin(global_invocation_id) id: vec3<u32>) {
    let side = u32(table.grid.x);
    if id.x >= side * side || id.x >= arrayLength(&lift) {
        return;
    }
    let half = f32(side - 1u) * 0.5;
    let cell = vec2<f32>(f32(id.x % side), f32(id.x / side)) - vec2<f32>(half);
    let distance = length(cell * table.grid.y);
    let pulse = sin(distance * 0.9 - table.header.x * table.header.w);
    lift[id.x] = vec4<f32>(table.header.z * pulse, max(pulse, 0.0), 0.0, 0.0);
}
