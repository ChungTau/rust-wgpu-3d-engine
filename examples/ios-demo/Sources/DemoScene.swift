import Foundation
import simd
import WGPU3DEngine

/// The demo's scene: a ground plane, lit primitives, an instanced ring, a textured cube, a
/// "field" drawn by an application shader that reads an application storage buffer and a custom
/// vertex attribute, both rewritten every frame, a row of beacons that share one mesh and
/// one material but get their colour from per-node immediate data, and a lens whose MSL fragment
/// stage blends with what is behind it (experimental programmable blending). For the self-test's
/// render-feature steps it also has a coarser sphere for the blue sphere's level of detail and a
/// translucent pane, hidden until a step shows it.
@MainActor
final class DemoScene {
    let engine: Engine

    private let spinner: Node
    private let bobber: Node
    private let texturedCube: Node
    private let ring: Node
    private let field: Node
    private let fieldMesh: Mesh
    private let fieldBuffer: StorageBuffer
    private var fieldVertices: [FieldVertex]
    private var mutations = 0
    private var beacons: [Node] = []
    private var lens: (node: Node, material: Material)?
    /// A coarser version of the bobber's sphere, for its level of detail.
    private let coarseSphere: Mesh
    /// A translucent pane drawn by the built-in lit shader with alpha blending; hidden.
    private let glassPane: Node
    /// The coloured local lights, while they are on.
    private var localLights: [Light] = []

    /// Whether the lens is built. The simulator's Metal cannot read render targets in a fragment
    /// function ("reading from a rendertarget is not supported"), so there the lens's pipeline
    /// would be rejected (reported as a render error, the lens skipped).
    static let programmableBlending: Bool = {
        #if targetEnvironment(simulator)
        return false
        #else
        return true
        #endif
    }()

    /// Bytes of immediate data the host enables: one `vec4<f32>` per beacon.
    static let immediateSize = 16
    /// Beacons in the row.
    static let beaconCount = 5

    /// Grid of the field: `fieldCells` x `fieldCells` quads.
    private static let fieldCells = 48
    private static let fieldSize: Float = 2.6
    /// Instances in the ring.
    static let ringInstances = 72

    /// One vertex of the field: a position and one application-defined attribute.
    struct FieldVertex {
        var x: Float
        var y: Float
        var z: Float
        /// Read by the shader at `@location(5)`; the engine attaches no meaning to it.
        var weight: Float
    }

    /// The storage buffer of the field shader (mirrors `FieldParams` in the WGSL).
    struct FieldParams {
        /// x = time (s), y = height amplitude, z = ripple frequency, w unused.
        var wave: SIMD4<Float>
        var lowColor: SIMD4<Float>
        var highColor: SIMD4<Float>
    }

    init(engine: Engine) throws {
        self.engine = engine
        try engine.setClearColor([0.045, 0.05, 0.065, 1])
        try engine.setDirectionalLight(direction: [-0.4, -1, -0.35], color: [1, 0.96, 0.9],
                                       intensity: 2.2)
        try engine.setAmbientLight(color: [0.35, 0.4, 0.5], intensity: 0.35)
        try engine.setPerspective(fovY: 50 * .pi / 180, near: 0.1, far: 200)
        try engine.setOrbitLimits(minDistance: 2, maxDistance: 40, minPitch: 0.05, maxPitch: 1.45)
        // Far enough for a portrait phone screen (the field of view is vertical).
        try engine.setOrbit(target: [0, 0.4, 0], distance: 17, yaw: 0.55, pitch: 0.55)

        // Ground.
        let plane = try engine.makeMesh(.plane(width: 16, depth: 16, subdivisions: 1))
        let groundMaterial = try engine.makeMaterial(.lit(color: [0.32, 0.34, 0.37, 1]))
        _ = try engine.makeNode(mesh: plane, material: groundMaterial)

        // Lit primitives.
        let box = try engine.makeMesh(.box(width: 1, height: 1, depth: 1))
        let sphere = try engine.makeMesh(.sphere(radius: 0.6, segments: 48, rings: 24))
        let cylinder = try engine.makeMesh(.cylinder(radius: 0.45, height: 1.2, segments: 40))
        let torus = try engine.makeMesh(.torus(majorRadius: 0.55, minorRadius: 0.18,
                                               majorSegments: 48, minorSegments: 20))
        let red = try engine.makeMaterial(.lit(color: [0.85, 0.22, 0.18, 1]))
        let blue = try engine.makeMaterial(.lit(color: [0.2, 0.42, 0.9, 1]))
        let green = try engine.makeMaterial(.lit(color: [0.25, 0.75, 0.35, 1]))
        let gold = try engine.makeMaterial(.lit(color: [0.95, 0.7, 0.2, 1]))
        _ = try engine.makeNode(mesh: box, material: red,
                                transform: .translation([-2.6, 0.5, -0.8]))
        bobber = try engine.makeNode(mesh: sphere, material: blue,
                                     transform: .translation([2.6, 0.7, -0.8]))
        _ = try engine.makeNode(mesh: cylinder, material: green,
                                transform: .translation([-1.7, 0.6, 2.2]))
        spinner = try engine.makeNode(mesh: torus, material: gold,
                                      transform: .translation([1.7, 0.5, 2.2]))

        // A textured cube with a procedural checker texture.
        let checker = try engine.makeTexture(rgba8: Self.checkerPixels(size: 256, squares: 8),
                                             width: 256, height: 256)
        let checkered = try engine.makeMaterial(.lit(color: .one, texture: checker))
        texturedCube = try engine.makeNode(mesh: box, material: checkered,
                                           transform: .translation([0, 0.7, -3.0]))

        // An instanced ring of small boxes with rainbow tints.
        let bead = try engine.makeMesh(.box(width: 0.22, height: 0.22, depth: 0.22))
        let white = try engine.makeMaterial(.lit(color: .one))
        ring = try engine.makeNode(mesh: bead, material: white)
        let instances = (0..<Self.ringInstances).map { index -> Instance in
            let angle = Float(index) / Float(Self.ringInstances) * 2 * .pi
            let position = SIMD3<Float>(cos(angle) * 4.6, 0.3 + 0.15 * sin(angle * 6),
                                        sin(angle) * 4.6)
            return Instance(transform: .translation(position) * .rotationY(-angle),
                            tint: Self.hue(Float(index) / Float(Self.ringInstances)))
        }
        try engine.setInstances(instances, of: ring)

        // The field: custom shader + storage buffer + custom vertex attribute.
        let (vertices, indices) = Self.fieldGeometry()
        fieldVertices = vertices
        fieldMesh = try engine.makeMesh(
            vertices: vertices,
            attributes: [
                VertexAttribute(.position, format: .float32x3, offset: 0, shaderLocation: 0),
                VertexAttribute(.custom(id: 1), format: .float32,
                                offset: MemoryLayout<FieldVertex>.offset(of: \.weight) ?? 12,
                                shaderLocation: 5),
            ],
            indices: .uint32(indices), usage: .dynamic)
        fieldBuffer = try engine.makeStorageBuffer([Self.fieldParams(time: 0)])
        let shader = try engine.makeShader(wgsl: ShaderSource.prelude + fieldShaderSource,
                                           name: "field")
        var fieldMaterial = MaterialDescriptor.custom(
            shader: shader, parameters: SIMD4<Float>(1, 1, 1, 1), buffers: [fieldBuffer])
        fieldMaterial.cull = .none
        let material = try engine.makeMaterial(fieldMaterial)
        field = try engine.makeNode(mesh: fieldMesh, material: material,
                                    transform: .translation([0, 0.3, 0.3]))

        // Beacons: one mesh, one material; the colour is each node's immediate data.
        let beaconShader = try engine.makeShader(wgsl: ShaderSource.prelude + beaconShaderSource,
                                                 name: "beacon")
        let beaconMaterial = try engine.makeMaterial(.custom(shader: beaconShader))
        let beaconMesh = try engine.makeMesh(.sphere(radius: 0.16, segments: 20, rings: 10))
        for index in 0..<Self.beaconCount {
            let x = (Float(index) - Float(Self.beaconCount - 1) / 2) * 0.8
            beacons.append(try engine.makeNode(mesh: beaconMesh, material: beaconMaterial,
                                               transform: .translation([x, 1.9, -0.8])))
        }

        // For the render-feature steps of the self-test: a coarser sphere for the bobber's level
        // of detail, and a translucent pane for order-independent transparency (hidden).
        coarseSphere = try engine.makeMesh(.sphere(radius: 0.6, segments: 12, rings: 6))
        var glassDescriptor = MaterialDescriptor.lit(color: [0.55, 0.8, 1, 0.45])
        glassDescriptor.blend = .alpha
        glassDescriptor.cull = .none
        glassPane = try engine.makeNode(mesh: engine.makeMesh(.quad(width: 1.6, height: 1)),
                                        material: engine.makeMaterial(glassDescriptor),
                                        transform: .translation([1.5, 1.0, 1.4]))
        try engine.setVisible(false, of: glassPane)

        // The lens: a WGSL vertex stage with an MSL fragment stage that reads the colour already
        // in the target (`[[color(0)]]`) and blends it itself.
        if Self.programmableBlending {
            lens = try Self.makeLens(engine)
        }
        try update(time: 0)
    }

    /// Visible examples of typed PBR and an opaque alpha mask.
    func makeProfileSamples() throws -> [Node] {
        let polished = try engine.makePBRMaterial(
            PBRMaterialDescriptor(baseColor: [0.12, 0.65, 0.8, 1], metallic: 0.8, roughness: 0.2))
        let texture = try engine.makeTexture(
            rgba8: Data([255, 255, 255, 255, 255, 255, 255, 0,
                         255, 255, 255, 0, 255, 255, 255, 255]), width: 2, height: 2)
        var mask = AlphaMaskMaterialDescriptor(baseColor: [0.65, 1, 0.4, 1], texture: texture)
        mask.cull = .none
        let cutout = try engine.makeMaskMaterial(mask)
        let sphere = try engine.makeNode(mesh: engine.makeMesh(.sphere(radius: 0.48)),
                                         material: polished, transform: .translation([-1.1, 1.05, -1.7]))
        let panel = try engine.makeNode(mesh: engine.makeMesh(.quad(width: 1.5, height: 1.5)),
                                        material: cutout, transform: .translation([1.2, 1.05, -1.7]))
        try engine.setCastsShadows(true, of: sphere)
        try engine.setCastsShadows(true, of: panel)
        return [sphere, panel]
    }

    private static func makeLens(_ engine: Engine) throws -> (node: Node, material: Material) {
        let lensShader = try engine.makeShader(wgsl: ShaderSource.prelude + lensShaderSource,
                                               mslFragment: lensFragmentSource, name: "lens")
        var lensDescriptor = MaterialDescriptor.custom(
            shader: lensShader, parameters: Self.lensParams(time: 0))
        lensDescriptor.blend = .programmable
        lensDescriptor.cull = .none
        let material = try engine.makeMaterial(lensDescriptor)
        let mesh = try engine.makeMesh(.quad(width: 1.5, height: 1.5))
        let node = try engine.makeNode(mesh: mesh, material: material,
                                       transform: .translation([-1.5, 1.1, 1.4]))
        return (node, material)
    }

    /// Advances the animation to `time` seconds.
    func update(time: Double) throws {
        let t = Float(time.truncatingRemainder(dividingBy: 3600))
        try engine.setTransform(.rotationY(t * 0.25), of: ring)
        try engine.setTransform(.translation([1.7, 0.5, 2.2]) * .rotationY(t * 1.3)
                                    * .rotationX(t * 0.7), of: spinner)
        try engine.setTransform(.translation([2.6, 0.7 + 0.25 * sin(t * 2), -0.8]), of: bobber)
        try engine.setTransform(.translation([0, 0.7, -3.0]) * .rotationY(t * 0.5),
                                of: texturedCube)

        // The custom attribute: a ripple from the centre, computed on the CPU.
        let half = Self.fieldSize / 2
        for index in fieldVertices.indices {
            let x = fieldVertices[index].x / half
            let z = fieldVertices[index].z / half
            let distance = (x * x + z * z).squareRoot()
            fieldVertices[index].weight = 0.5 + 0.5 * sin(distance * 9 - t * 3)
        }
        try engine.updateVertices(of: fieldMesh, with: fieldVertices)
        // The storage buffer: time and a slowly cycling colour ramp.
        try engine.updateStorageBuffer(fieldBuffer, with: [Self.fieldParams(time: t)])
        // Immediate data: each beacon's colour, a hue running along the row.
        for (index, beacon) in beacons.enumerated() {
            let phase = Float(index) / Float(Self.beaconCount) + t * 0.15
            let color = Self.hue(phase - phase.rounded(.down))
            try engine.setImmediates(color * (0.75 + 0.25 * sin(t * 3 + Float(index))), of: beacon)
        }
        // The lens turns to and fro, its rings drifting outwards.
        if let lens {
            try engine.setTransform(.translation([-1.5, 1.1, 1.4]) * .rotationY(0.5 * sin(t * 0.6)),
                                    of: lens.node)
            try engine.setParameters(Self.lensParams(time: t), of: lens.material)
        }
    }

    /// One visible scene change (used by the self-test): toggles the textured cube's tint.
    func mutateOnce() throws {
        mutations += 1
        let tint: SIMD4<Float> = mutations % 2 == 1 ? [1, 0.6, 0.6, 1] : .one
        try engine.setTint(tint, of: texturedCube)
    }

    /// How the blue sphere is drawn (used by the self-test).
    enum Detail {
        /// Its own mesh.
        case full
        /// The coarser sphere, from any distance on.
        case coarse
        /// Not at all: hidden by its cull distance.
        case culled
    }

    /// Sets the blue sphere's level of detail.
    func setBobberDetail(_ detail: Detail) throws {
        switch detail {
        case .full:
            try engine.clearLevelsOfDetail(of: bobber)
        case .coarse:
            try engine.setLevelsOfDetail([LevelOfDetail(mesh: coarseSphere, distance: 0.01)],
                                         of: bobber)
        case .culled:
            try engine.setLevelsOfDetail([], cullDistance: 0.01, of: bobber)
        }
    }

    /// Shows or hides the translucent pane.
    func setGlassVisible(_ visible: Bool) throws {
        try engine.setVisible(visible, of: glassPane)
    }

    /// The number of local lights ``setLocalLights(_:)`` adds.
    static let localLightCount = 5

    /// Adds (or removes) coloured local lights over the ground: four point lights around the
    /// primitives and a white spot light over the centre (used by the self-test).
    func setLocalLights(_ on: Bool) throws {
        for light in localLights {
            try engine.destroy(light)
        }
        localLights = []
        guard on else { return }
        let points: [(SIMD3<Float>, SIMD3<Float>)] = [
            ([-2.6, 1.6, 0.6], [1, 0.35, 0.2]), ([2.6, 1.6, 0.6], [0.25, 0.5, 1]),
            ([0, 1.4, -2.4], [0.3, 1, 0.45]), ([0, 1.4, 2.4], [1, 0.8, 0.3]),
        ]
        localLights = try points.map { position, color in
            try engine.makeLight(.point(at: position, color: color, intensity: 3, range: 6))
        }
        localLights.append(try engine.makeLight(
            .spot(at: [0, 4, 0], direction: [0, -1, 0], innerAngle: 0.35, outerAngle: 0.6,
                  intensity: 12, range: 9)))
    }

    // MARK: Geometry and data

    private static func fieldGeometry() -> ([FieldVertex], [UInt32]) {
        let cells = fieldCells
        let step = fieldSize / Float(cells)
        let half = fieldSize / 2
        var vertices: [FieldVertex] = []
        vertices.reserveCapacity((cells + 1) * (cells + 1))
        for row in 0...cells {
            for column in 0...cells {
                vertices.append(FieldVertex(x: Float(column) * step - half, y: 0,
                                            z: Float(row) * step - half, weight: 0.5))
            }
        }
        var indices: [UInt32] = []
        indices.reserveCapacity(cells * cells * 6)
        let stride = UInt32(cells + 1)
        for row in 0..<UInt32(cells) {
            for column in 0..<UInt32(cells) {
                let a = row * stride + column
                let b = a + 1
                let c = a + stride
                let d = c + 1
                // Counter-clockwise seen from +Y.
                indices += [a, c, b, b, c, d]
            }
        }
        return (vertices, indices)
    }

    private static func fieldParams(time: Float) -> FieldParams {
        let phase = time * 0.2
        return FieldParams(
            wave: [time, 0.18, 9, 0],
            lowColor: [0.05, 0.12 + 0.05 * sin(phase), 0.35, 1],
            highColor: [0.2 + 0.2 * sin(phase + 1), 0.9, 0.85, 1])
    }

    /// A checker of `squares` x `squares` squares, RGBA8, sRGB-encoded.
    static func checkerPixels(size: Int, squares: Int) -> Data {
        var pixels = Data(count: size * size * 4)
        let cell = max(size / squares, 1)
        pixels.withUnsafeMutableBytes { raw in
            let bytes = raw.bindMemory(to: UInt8.self)
            for y in 0..<size {
                for x in 0..<size {
                    let dark = ((x / cell) + (y / cell)) % 2 == 0
                    let offset = (y * size + x) * 4
                    bytes[offset] = dark ? 40 : 235
                    bytes[offset + 1] = dark ? 44 : 225
                    bytes[offset + 2] = dark ? 60 : 200
                    bytes[offset + 3] = 255
                }
            }
        }
        return pixels
    }

    /// A saturated colour around the hue circle (linear RGB).
    /// The lens's parameters (mirrors `LensParams` in the WGSL and the MSL).
    struct LensParams {
        var color: SIMD4<Float>
        /// x = ring phase, yzw unused.
        var wave: SIMD4<Float>
    }

    private static func lensParams(time: Float) -> LensParams {
        LensParams(color: [0.95, 0.75, 0.2, 1], wave: [time * 0.4, 0, 0, 0])
    }

    static func hue(_ h: Float) -> SIMD4<Float> {
        let r = 0.5 + 0.5 * cos(2 * .pi * (h + 0.0))
        let g = 0.5 + 0.5 * cos(2 * .pi * (h + 2.0 / 3.0))
        let b = 0.5 + 0.5 * cos(2 * .pi * (h + 1.0 / 3.0))
        return [r * r, g * g, b * b, 1]
    }
}

/// The field's WGSL, appended to `ShaderSource.prelude`.
let fieldShaderSource = """

// Application data, rewritten by the app every frame.
struct FieldParams {
    // x = time (s), y = height amplitude, z = ripple frequency.
    wave: vec4<f32>,
    low_color: vec4<f32>,
    high_color: vec4<f32>,
};

struct MaterialParams {
    tint: vec4<f32>,
};

@group(1) @binding(0) var<uniform> material: MaterialParams;
@group(2) @binding(0) var<storage, read> field: FieldParams;

struct VertexInput {
    @location(0) position: vec3<f32>,
    // The application's custom attribute.
    @location(5) weight: f32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) weight: f32,
};

@vertex
fn vs_main(vertex: VertexInput, instance: InstanceInput) -> VertexOutput {
    let model = instance_model(instance);
    let lifted = vec3<f32>(vertex.position.x, (vertex.weight - 0.5) * 2.0 * field.wave.y,
                           vertex.position.z);
    let world = model * vec4<f32>(lifted, 1.0);
    var out: VertexOutput;
    out.clip_position = frame.view_proj * world;
    out.world_position = world.xyz;
    out.weight = vertex.weight;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Flat shading from screen-space derivatives of the world position.
    let normal = safe_normalize(cross(dpdy(in.world_position), dpdx(in.world_position)));
    let n = select(normal, -normal, normal.y < 0.0);
    let base = mix(field.low_color.rgb, field.high_color.rgb, in.weight) * material.tint.rgb;
    let diffuse = frame.ambient.rgb + frame.light_color.rgb * max(dot(n, frame.light_direction.xyz), 0.0);
    return encode_output(vec4<f32>(base * diffuse, 1.0));
}
"""

/// The beacons' shader (appended to `ShaderSource.prelude`): an unlit colour read from the
/// node's immediate data, set per draw.
private let beaconShaderSource = """

var<immediate> beacon: vec4<f32>;

@vertex
fn vs_main(@location(0) position: vec3<f32>, instance: InstanceInput) -> @builtin(position) vec4<f32> {
    return frame.view_proj * instance_model(instance) * vec4<f32>(position, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return encode_output(vec4<f32>(beacon.rgb, 1.0));
}
"""

/// The lens's vertex stage and interface (appended to `ShaderSource.prelude`). Its fragment
/// stage is `lensFragmentSource`; any WGSL fragment entry point would be ignored.
private let lensShaderSource = """

struct LensParams {
    color: vec4<f32>,
    wave: vec4<f32>,
};
@group(1) @binding(0) var<uniform> lens: LensParams;

struct LensOutput {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@location(0) position: vec3<f32>, @location(2) uv: vec2<f32>,
           instance: InstanceInput) -> LensOutput {
    var out: LensOutput;
    out.clip = frame.view_proj * instance_model(instance) * vec4<f32>(position, 1.0);
    out.uv = uv;
    return out;
}
"""

/// The lens's MSL fragment stage. `[[user(loc0)]]` is the WGSL output at `@location(0)`;
/// `buffer(1)` is the material parameters (`buffer(0)` holds the frame globals). Inside a
/// disc it alternates rings of difference blending with the lens colour and inversion of the
/// colour behind; fragments outside the disc are discarded.
private let lensFragmentSource = """
#include <metal_stdlib>
using namespace metal;

struct LensParams {
    float4 color;
    float4 wave;
};

struct LensInput {
    float2 uv [[user(loc0)]];
};

fragment float4 fs_main(LensInput in [[stage_in]], float4 dst [[color(0)]],
                        constant LensParams& lens [[buffer(1)]]) {
    float r = length(in.uv - 0.5) * 2.0;
    if (r > 1.0) {
        discard_fragment();
    }
    float ring = step(0.5, fract(r * 3.0 - lens.wave.x));
    float3 difference = abs(lens.color.rgb - dst.rgb);
    float3 inverted = saturate(1.0 - dst.rgb);
    float3 rgb = mix(difference, inverted, ring);
    float rim = smoothstep(0.93, 0.98, r);
    return float4(mix(rgb, lens.color.rgb, rim), 1.0);
}
"""

extension simd_float4x4 {
    static func translation(_ t: SIMD3<Float>) -> simd_float4x4 {
        simd_float4x4(columns: ([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [t.x, t.y, t.z, 1]))
    }

    static func rotationY(_ angle: Float) -> simd_float4x4 {
        let c = cos(angle), s = sin(angle)
        return simd_float4x4(columns: ([c, 0, -s, 0], [0, 1, 0, 0], [s, 0, c, 0], [0, 0, 0, 1]))
    }

    static func rotationX(_ angle: Float) -> simd_float4x4 {
        let c = cos(angle), s = sin(angle)
        return simd_float4x4(columns: ([1, 0, 0, 0], [0, c, s, 0], [0, -s, c, 0], [0, 0, 0, 1]))
    }
}
