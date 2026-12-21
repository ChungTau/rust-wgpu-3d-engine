import Foundation
import Metal
import os
import QuartzCore
import simd
import UIKit
import WGPU3DEngine

@MainActor
final class BenchmarkRunner: ObservableObject {
    @Published private(set) var status = "Loading workload"
    private(set) var engine: Engine?
    weak var view: EngineUIView?

    var targetFPS: Int { options?.targetFPS ?? 60 }

    var alignedDrawableSize: CGSize? {
        guard let pack, pack.usesAlignedDrawable else { return nil }
        return CGSize(width: CGFloat(pack.referenceSize[0]), height: CGFloat(pack.referenceSize[1]))
    }

    private let signposter = OSSignposter(subsystem: "com.wgpu3d.bench.unreal.rust", category: .pointsOfInterest)
    private var options: BenchmarkOptions?
    private var pack: BenchmarkPack?
    private var scene: BenchSceneController?
    private var drawableCapture: DrawableCapture?
    private var output: URL?
    private var visibleSurface: SurfaceHandle?
    private var collecting = false
    private var failure: String?
    private var engineError: String?
    private var activeReplay: ActiveReplay?
    private var pacerIntervals: [Double] = []
    private var replayResult: [String: Any]?
    private var completedFootprint: FootprintSchedule?
    private var completedThermalWindow = FootprintThermalWindow.Report()
    private var initialProfile: [String: Any]?
    private var currentProfile: [String: Any]?
    private var checkpointRecords: [[String: Any]] = []
    private var isIFCMeshExperiment = false
    private var ifcMeshObservations: [IFCMeshLayout.MeshObservation] = []
    private var ifcSceneBuildNS: UInt64?
    private var ifcSceneToFirstHostPresentNS: UInt64?

    init(arguments: [String]) {
        Task { @MainActor [weak self] in await self?.run(arguments: arguments) }
    }

    @MainActor
    private final class ActiveReplay {
        var clock: ReplayWindow
        let duration: Double
        let runID: String
        let continuation: CheckedContinuation<Void, any Error>
        var watchdog: Task<Void, Never>?
        var warmupInterval: OSSignpostIntervalState?
        var measureInterval: OSSignpostIntervalState?
        var baseline: ReplayCounters?
        var firstFrame: UInt64?
        var lastFrame: UInt64?
        var memorySamples: [[String: Any]] = []
        var footprint: FootprintSchedule?
        var thermalObserver: FootprintThermalObserver?
        var thermalReport = FootprintThermalWindow.Report()
        var lastMemoryTime: Double = -.infinity
        var thermalStates: Set<String> = []

        init(clock: ReplayWindow, duration: Double, runID: String, footprint: FootprintSchedule?,
             continuation: CheckedContinuation<Void, any Error>) {
            self.clock = clock
            self.duration = duration
            self.runID = runID
            self.footprint = footprint
            self.continuation = continuation
        }
    }

    private struct ReplayCounters {
        let presented: UInt64
        let diagnostics: Diagnostics?
        let engine: EngineStats

        @MainActor init(engine: Engine) {
            presented = EngineHost.status.presented
            diagnostics = EngineHost.diagnostics
            self.engine = engine.stats
        }
    }

    func interruptIfMeasuring() {
        guard collecting || activeReplay != nil else { return }
        failRun("App became inactive during the benchmark.")
    }

    func onStateChange(_ state: EngineUIView.State) {
        if let error = state.lastError {
            engineError = "\(error)"
            if activeReplay != nil { failRun("Render error during replay: \(error)") }
        }
        if (collecting || activeReplay != nil), visibleSurface != state.surface {
            failRun("The render surface changed during the benchmark.")
        }
    }

    private func failRun(_ message: String) {
        if failure == nil { failure = message }
        if let activeReplay { finishReplay(activeReplay, error: BenchmarkFailure(message)) }
    }

    private var hasThirtyHzPacer: Bool {
        pacerIntervals.count == 8 && pacerIntervals.allSatisfy { $0 > 0 && abs(1 / $0 - 30) <= 0.5 }
    }

    func onFrame(_ frame: FrameInfo) {
        if targetFPS == 30 {
            let interval = frame.targetTimestamp - frame.timestamp
            if pacerIntervals.count == 8 { pacerIntervals.removeFirst() }
            pacerIntervals.append(interval.isFinite && interval > 0 ? interval : 0)
        }
        guard let replay = activeReplay, let pack, let engine else { return }
        let now = CACurrentMediaTime()
        do {
            let elapsed: Double
            var sampleFootprint = false
            switch try replay.clock.tick(at: now) {
            case let .warmup(phase, first):
                if first {
                    replay.warmupInterval = signposter.beginInterval("W3D Replay Warmup", "\(replay.runID, privacy: .public)")
                    armReplayWatchdog(replay)
                }
                elapsed = phase
            case let .measure(phase, first):
                if first {
                    if let warmup = replay.warmupInterval {
                        signposter.endInterval("W3D Replay Warmup", warmup)
                        replay.warmupInterval = nil
                    }
                    replay.firstFrame = frame.index
                    if replay.footprint == nil { replay.thermalStates.insert(Self.thermalState()) }
                    replay.baseline = ReplayCounters(engine: engine)
                    if let footprint = replay.footprint {
                        replay.thermalObserver = FootprintThermalObserver(duration: footprint.duration) {
                            CACurrentMediaTime() - now
                        }
                    }
                    replay.measureInterval = signposter.beginInterval("W3D Replay Measure", "\(replay.runID, privacy: .public)")
                    armReplayWatchdog(replay)
                }
                elapsed = phase
                replay.lastFrame = frame.index
                sampleFootprint = replay.footprint != nil
                if !sampleFootprint, elapsed - replay.lastMemoryTime >= 1.0 {
                    replay.lastMemoryTime = elapsed
                    replay.thermalStates.insert(Self.thermalState())
                    if let footprint = ProcessMemory.physFootprintMB() {
                        replay.memorySamples.append(["elapsed_s": elapsed, "bytes": UInt64(footprint * 1_048_576)])
                    }
                }
            case .finish(let summary):
                // EngineUIView calls onFrame before asking the host to encode this tick.
                // Close the interval and take counters before the excluded boundary tick.
                if let measured = replay.measureInterval {
                    signposter.endInterval("W3D Replay Measure", measured)
                    replay.measureInterval = nil
                    if let observer = replay.thermalObserver {
                        replay.thermalReport = observer.close(elapsed: summary.observedDuration)
                        replay.thermalObserver = nil
                    }
                }
                replay.footprint?.finish(at: now)
                replayResult = try replayReport(replay, summary: summary, end: ReplayCounters(engine: engine),
                                                excludedFrame: frame.index)
                finishReplay(replay)
                return
            }
            let pose = LinearReplay.pose(pack.manifest.camera_path, cuts: pack.contract.camera_cuts_s, at: elapsed)
            try engine.lookAt(eye: pose.eye, target: pose.target, up: pose.up)
            if sampleFootprint {
                replay.footprint?.record(tick: now, clock: CACurrentMediaTime, read: ProcessMemory.taskVMFootprintBytes)
                replay.thermalObserver?.sample(elapsed: elapsed)
            }
        } catch let error as ReplayWindow.Failure {
            switch error {
            case .invalidClock: replay.footprint?.invalidateClock()
            case .lateBoundary: replay.footprint?.finish(at: now)
            default: break
            }
            failRun(error.message)
        } catch {
            failRun("Replay failed: \(error.localizedDescription)")
        }
    }

    private func armReplayWatchdog(_ replay: ActiveReplay) {
        replay.watchdog?.cancel()
        let delay = max(0, replay.clock.watchdogDeadline - CACurrentMediaTime()) + 0.001
        replay.watchdog = Task { @MainActor [weak self, weak replay] in
            do { try await Task.sleep(nanoseconds: UInt64((delay * 1_000_000_000).rounded(.up))) }
            catch { return }
            guard let self, let replay, self.activeReplay === replay else { return }
            do { try replay.clock.checkWatchdog(at: CACurrentMediaTime()) }
            catch let error as ReplayWindow.Failure {
                if error == .invalidClock { replay.footprint?.invalidateClock() }
                self.failRun(error.message)
            }
            catch { self.failRun(error.localizedDescription) }
        }
    }

    private func finishReplay(_ replay: ActiveReplay, error: (any Error)? = nil) {
        guard activeReplay === replay else { return }
        activeReplay = nil
        replay.watchdog?.cancel()
        if let warmup = replay.warmupInterval { signposter.endInterval("W3D Replay Warmup", warmup) }
        if let measured = replay.measureInterval { signposter.endInterval("W3D Replay Measure", measured) }
        if let observer = replay.thermalObserver {
            replay.thermalReport = observer.close(elapsed: nil)
            replay.thermalObserver = nil
        }
        completedFootprint = replay.footprint
        completedThermalWindow = replay.thermalReport
        if let error {
            replay.clock.interrupt()
            replay.continuation.resume(throwing: error)
        } else {
            replay.continuation.resume()
        }
    }

    private func run(arguments: [String]) async {
        isIFCMeshExperiment = arguments.contains(IFCMeshLayout.argument)
        do {
            let options = try BenchmarkOptions(arguments: arguments)
            self.options = options
            try prepareOutput(id: options.runID)
            let pack = try BenchmarkPack(options: options)
            self.pack = pack
            let unsupported = pack.unavailableFeatures
            guard unsupported.isEmpty else {
                try report(result: "unsupported", supplemental: ["unsupported_features": unsupported])
                status = "Unsupported scene features: \(unsupported.joined(separator: ", "))."
                return
            }
            if options.mode == .checkpoints, !EngineHost.capabilities.contains(.nativeMetal) {
                try report(result: "unsupported", supplemental: ["unsupported_features": ["resolved_drawable_capture"]])
                status = "This engine build cannot read back the resolved drawable."
                return
            }
            try pack.validateMaterials()
            try EngineHost.configure(HostConfiguration(renderMode: .continuous, immediateSize: 0))
            let engine = try Engine(configuration: EngineConfiguration(sampleCount: options.profile.samples))
            if options.mode == .checkpoints {
                let capture = DrawableCapture()
                try engine.setNativeHooks(capture)
                drawableCapture = capture
            }
            let sceneBuildStart = options.ifcMeshLayout.map { _ in DispatchTime.now().uptimeNanoseconds }
            let meshFactory: BenchSceneController.MeshFactory?
            if let layout = options.ifcMeshLayout {
                meshFactory = { spec, payload, loaderNS, makeStandard in
                    let result = try layout.createMesh(
                        spec: spec, payload: payload, manifest: pack.manifest, loaderNS: loaderNS,
                        standard: makeStandard,
                        staticUnlit: {
                            try engine.makeStaticUnlitMesh(standardVertexData: payload.vertexBytes, indices: payload.indices)
                        }
                    )
                    self.ifcMeshObservations.append(result.observation)
                    return result.mesh
                }
            } else {
                meshFactory = nil
            }
            let scene = try BenchSceneController(engine: engine, manifest: pack.manifest, assetDir: pack.assetDir,
                                                 meshFactory: meshFactory)
            let sceneReady = sceneBuildStart.map { _ in DispatchTime.now().uptimeNanoseconds }
            if let sceneBuildStart, let sceneReady {
                ifcSceneBuildNS = sceneReady - sceneBuildStart
            }
            self.scene = scene
            // Publish only after scene setup and resource preparation succeeded.
            self.engine = engine
            status = "Waiting for first render"
            try await waitFor("first presented frame", timeout: 25) {
                EngineHost.status.state == .running && EngineHost.status.presented >= 1
            }
            if let sceneReady {
                ifcSceneToFirstHostPresentNS = DispatchTime.now().uptimeNanoseconds - sceneReady
            }
            visibleSurface = EngineHost.status.surface
            #if !targetEnvironment(simulator)
            if options.targetFPS == 30 {
                try await waitFor("eight consecutive 30 Hz display-link targets") { hasThirtyHzPacer }
            }
            #endif
            let initialPose = CameraReplay.evaluate(path: pack.manifest.camera_path, timeSeconds: 0)
            initialProfile = try observedProfile(engine: engine, scene: scene, pack: pack,
                                                 options: options, lightPose: initialPose)
            currentProfile = initialProfile
            var result: [String: Any]
            let finalCheckpoint = pack.manifest.checkpoints.last
            if let drawableCapture {
                result = try await captureCheckpoints(drawableCapture, engine: engine, scene: scene,
                                                      pack: pack, options: options)
            } else {
                result = try await replay(pack: pack, options: options)
                if pack.entry.scene == "U03", let finalCheckpoint {
                    // The measurement has ended. Hold a known pose so independently
                    // computed bounds can be tied to actual encoded-frame counters.
                    let before = EngineHost.status.presented
                    let pose = CameraReplay.pose(from: finalCheckpoint)
                    try engine.lookAt(eye: pose.eye, target: pose.target, up: pose.up)
                    try await waitFor("final lighting probe pose") { EngineHost.status.presented >= before + 3 }
                    result["post_measurement_light_probe_checkpoint"] = finalCheckpoint.id
                }
            }
            // Replacing native hooks resets the engine's latest frame observations.
            // Validate the encoded capture profile while its hooks are still installed.
            currentProfile = try observedProfile(engine: engine, scene: scene, pack: pack, options: options,
                                                 lightPose: finalCheckpoint.map { CameraReplay.pose(from: $0) })
            if drawableCapture != nil { try engine.setNativeHooks(nil) }
            let errors = engine.drainErrors()
            guard errors.isEmpty, engineError == nil, failure == nil, EngineHost.status.halt == .none else {
                throw BenchmarkFailure(failure ?? engineError ?? "Renderer errors: \(errors)")
            }
            stopDrawing()
            #if targetEnvironment(simulator)
            try report(result: isIFCMeshExperiment ? "simulator_experiment" : "simulator_functional",
                       supplemental: result)
            #else
            try report(result: "device_capture_pending_trace", supplemental: result)
            #endif
            status = "Finished"
        } catch {
            drawableCapture?.cancel()
            if drawableCapture != nil { try? engine?.setNativeHooks(nil) }
            stopDrawing()
            status = error.localizedDescription
            if output == nil { try? prepareOutput(id: "invalid-\(UUID().uuidString.lowercased())") }
            do {
                try report(result: "failed", supplemental: ["error": status])
            } catch {
                FileHandle.standardError.write(Data("W3D-RUST-REPORT-ERROR \(error)\n".utf8))
            }
        }
    }

    private func observedProfile(engine: Engine, scene: BenchSceneController, pack: BenchmarkPack,
                                 options: BenchmarkOptions, lightPose: CameraPose?) throws -> [String: Any] {
        let effective = engine.effectiveRenderFeatures
        let counters = engine.renderStats
        guard let view else { throw BenchmarkFailure("No view for the encoded frame.") }
        let renderSurface = EngineHost.status.surface
        guard effective.frame > 0, !effective.isPending, renderSurface == visibleSurface else {
            throw BenchmarkFailure(
                "Frame observation mismatch: frame=\(effective.frame), pending=\(effective.isPending), " +
                "surface=\(String(describing: renderSurface)), expected surface=\(String(describing: visibleSurface))."
            )
        }
        guard effective.sampleCount == options.profile.samples,
              effective.requestedSampleCount == options.profile.samples else {
            throw BenchmarkFailure(
                "MSAA mismatch: observed=\(effective.sampleCount), requested=\(effective.requestedSampleCount), " +
                "expected=\(options.profile.samples)."
            )
        }
        let drawable = view.metalLayer.drawableSize
        let dimensions = [Int(drawable.width), Int(drawable.height)]
        #if targetEnvironment(simulator)
        let checkReferenceSize = pack.usesAlignedDrawable
        #else
        let checkReferenceSize = true
        #endif
        guard !checkReferenceSize || dimensions == pack.referenceSize else {
            throw BenchmarkFailure("The drawable size \(dimensions) differs from the profile \(pack.referenceSize).")
        }
        guard dimensions.allSatisfy({ $0 > 0 }) else {
            throw BenchmarkFailure("The drawable size must be positive, observed \(dimensions).")
        }
        guard effective.toneMapping == .off, effective.ambientOcclusion == .off, effective.bloom == .off,
              effective.requested == scene.requestedRenderFeatures,
              effective.effective == scene.requestedRenderFeatures else {
            throw BenchmarkFailure(
                "Feature mismatch: requested=\(effective.requested.rawValue), effective=\(effective.effective.rawValue), " +
                "expected=\(scene.requestedRenderFeatures.rawValue), " +
                "tone mapping=\(effective.toneMapping), ambient occlusion=\(effective.ambientOcclusion), " +
                "bloom=\(effective.bloom)."
            )
        }
        let lights = try observedLights(scene: scene, pack: pack, features: effective.effective,
                                        selected: Int(counters.localLights), size: dimensions, pose: lightPose)
        var profile: [String: Any] = [
            "drawable_px": dimensions, "drawable_metal_pixel_format_raw": view.metalLayer.pixelFormat.rawValue,
            "msaa_samples_engine_reported": effective.sampleCount, "requested_fps": options.targetFPS,
            "nominal_panel_maximum_fps": view.window?.windowScene?.screen.maximumFramesPerSecond as Any? ?? NSNull(),
            "configured_features": pack.contract.required_features.sorted(),
            "engine_feature_mask": effective.effective.rawValue, "tone_mapping_engine_reported": false,
            "render_attachment_extent_from_trace": NSNull(), "compositor_presentation_from_trace": NSNull(),
        ]
        for (key, value) in lights { profile[key] = value }
        if options.targetFPS == 30 {
            let range = view.preferredFrameRateRange
            #if !targetEnvironment(simulator)
            guard range.minimum == 30, range.maximum == 30, range.preferred == 30, hasThirtyHzPacer else {
                throw BenchmarkFailure("The 30 Hz display-link target did not hold: intervals=\(pacerIntervals).")
            }
            #endif
            let preferredFPS: Any = range.preferred.map { $0 as Any } ?? NSNull()
            profile["display_link_pacer"] = [
                "minimum_fps": range.minimum, "maximum_fps": range.maximum, "preferred_fps": preferredFPS,
                "target_intervals_s": pacerIntervals,
            ]
        }
        if pack.usesAlignedDrawable {
            guard let screen = view.window?.screen else { throw BenchmarkFailure("Panel geometry unavailable.") }
            let panel = [Int(screen.nativeBounds.width.rounded()), Int(screen.nativeBounds.height.rounded())]
            #if !targetEnvironment(simulator)
            guard panel == [1206, 2622] else {
                throw BenchmarkFailure("The aligned iPhone benchmark requires a 1206 × 2622 physical panel, observed \(panel).")
            }
            #endif
            profile["pixel_protocol"] = pack.contract.pixel_protocol
            profile["physical_or_simulated_panel_px"] = panel
            profile["drawable_minus_panel_px"] = [dimensions[0] - panel[0], dimensions[1] - panel[1]]
            profile["viewport_presentation_policy"] = "centered_unscaled_drawable_full_readback"
        }
        if options.ifcMeshLayout != nil {
            let range = view.preferredFrameRateRange
            guard range.minimum == 60, range.maximum == 60, range.preferred == 60,
                  view.metalLayer.pixelFormat == .bgra8Unorm_srgb else {
                throw BenchmarkFailure("IFC mesh layout capture requires the 60 Hz display-link target and sRGB drawable.")
            }
        }
        if options.capturesGeometryMask {
            let range = view.preferredFrameRateRange
            let fps = Float(options.targetFPS)
            guard range.minimum == fps, range.maximum == fps, range.preferred == fps,
                  profile["physical_or_simulated_panel_px"] as? [Int] == [1206, 2622],
                  view.metalLayer.pixelFormat == .bgra8Unorm_srgb,
                  scene.registeredNodes == pack.manifest.nodes.count else {
                throw BenchmarkFailure("geometry-v2 requires the aligned panel, sRGB drawable, fixed pace and authored nodes.")
            }
            profile["registered_nodes"] = scene.registeredNodes
            profile["manifest_instance_group_entries"] = pack.manifest.instances.reduce(0) { $0 + $1.count }
        }
        if pack.entry.density == "ifc_v1" {
            let manifest = pack.manifest
            let frame = engine.stats
            let triangles = manifest.meshes.reduce(0) { $0 + $1.triangle_count }
            guard scene.registeredMeshes == manifest.meshes.count, scene.registeredNodes == manifest.nodes.count,
                  scene.registeredMeshTriangles == triangles, frame.nodesDrawn > 0,
                  Int(frame.nodesDrawn) <= manifest.nodes.count, frame.triangles > 0, Int(frame.triangles) <= triangles else {
                throw BenchmarkFailure(
                    "IFC geometry mismatch: registered meshes=\(scene.registeredMeshes)/\(manifest.meshes.count), " +
                    "nodes=\(scene.registeredNodes)/\(manifest.nodes.count), triangles=\(scene.registeredMeshTriangles)/\(triangles); " +
                    "frame nodes=\(frame.nodesDrawn), triangles=\(frame.triangles)."
                )
            }
            profile["registered_meshes"] = scene.registeredMeshes
            profile["registered_nodes"] = scene.registeredNodes
            profile["registered_mesh_triangles"] = scene.registeredMeshTriangles
            profile["frame_nodes_drawn"] = frame.nodesDrawn
            profile["frame_triangles"] = frame.triangles
        }
        switch pack.entry.scene {
        case "U05":
            profile["foliage"] = try observedFoliage(engine: engine, scene: scene, enabled: true)
        case "U08":
            profile["pbr"] = try observedPBR(scene: scene)
        default:
            break
        }
        return profile
    }

    private func observedFoliage(engine: Engine, scene: BenchSceneController,
                                 enabled: Bool) throws -> [String: Any] {
        guard scene.registeredMaskedInstances == 364, scene.registeredShadowCastingNodes == 2,
              scene.textureSizes["leaf_mask"] == SIMD2(64, 64), scene.srgbTextures.contains("leaf_mask"),
              scene.typedMaterials.count == 1, let leaf = scene.typedMaterials.first,
              leaf.id == "leaves", leaf.cutoff == 0.5, leaf.textureID == "leaf_mask",
              let revision = scene.profileRevision, let report = engine.renderDiagnostics,
              report.requestedRevision == revision, report.appliedRevision == revision, !report.isPending,
              report.rawRefusal == 0, let requested = report.requested,
              requested.shadows.cascades == 1, requested.shadows.distance == 70,
              let frame = report.frame, frame.stage == .admitted,
              frame.sampleCount == requested.policy.sampleCount,
              frame.localShadow.state == .disabled else {
            throw BenchmarkFailure("U05 has no current admitted profile and authored mask/caster evidence.")
        }
        let shadow = frame.directionalShadow
        guard enabled
            ? (shadow.state == .recorded && shadow.requestedMapSize == 1024
                && shadow.recordedMapSize == 1024 && shadow.drawCalls > 0 && shadow.casters > 0)
            : (shadow.state == .disabled && shadow.requestedMapSize == 0 && shadow.drawCalls == 0)
        else {
            throw BenchmarkFailure("U05 directional shadow evidence mismatch: \(shadow).")
        }
        return [
            "registered_masked_instances": scene.registeredMaskedInstances,
            "alpha_cutoff": 0.5, "mask_texture_px": [64, 64], "mask_texture_srgb": true,
            "registered_shadow_casting_nodes": scene.registeredShadowCastingNodes,
            "admitted_profile_revision": revision, "frame_stage": "admitted",
            "directional_cascades_requested": requested.shadows.cascades,
            "directional_distance_m_requested": requested.shadows.distance,
            "directional_map_px_requested": shadow.requestedMapSize,
            "directional_map_px_recorded": shadow.recordedMapSize.map { $0 as Any } ?? NSNull(),
            "directional_shadow_draws": shadow.drawCalls, "directional_casters": shadow.casters,
        ]
    }

    private func observedPBR(scene: BenchSceneController) throws -> [String: Any] {
        guard scene.typedMaterials.count == 13, scene.registeredNodes == 13,
              scene.textureSizes["tile"] == SIMD2(2048, 2048), scene.srgbTextures.contains("tile") else {
            throw BenchmarkFailure("U08 requires 13 registered PBR materials and the decoded 2048×2048 sRGB texture.")
        }
        var factors: [[String: Any]] = []
        for material in scene.typedMaterials {
            guard let metallic = material.metallic, let roughness = material.roughness,
                  material.cutoff == nil, material.textureID == "tile" else {
                throw BenchmarkFailure("U08 typed material factors are missing for \(material.id).")
            }
            factors.append(["id": material.id, "metallic": metallic, "roughness": roughness])
        }
        return ["registered_material_factors": factors, "base_color_texture_px": [2048, 2048],
                "base_color_texture_srgb": true, "frame_nodes_drawn": scene.engine.stats.nodesDrawn]
    }

    private func observedLights(scene: BenchSceneController, pack: BenchmarkPack,
                                features: RenderFeatures, selected: Int, size: [Int],
                                pose: CameraPose?) throws -> [String: Int] {
        let expected = pack.contract.local_light_count
        let registered = scene.registeredLocalLights
        guard registered == expected else {
            throw BenchmarkFailure("Local light registration mismatch: registered=\(registered), expected=\(expected).")
        }
        // The regular and tiled shader loop limits are part of Engine's LocalLight contract.
        let cap = features.contains(.tiledLighting) ? 256 : 16
        var reachable = expected...expected
        if pack.entry.scene == "U03" {
            guard let pose else { throw BenchmarkFailure("No fixed camera pose for the U03 local light observation.") }
            reachable = reachableLightCount(pack.manifest, pose: pose, size: size)
        }
        guard reachable.upperBound <= cap, reachable.contains(selected) else {
            throw BenchmarkFailure(
                "Local light selection mismatch: registered=\(registered), selected=\(selected), " +
                "expected selected=\(reachable), cap=\(cap)."
            )
        }
        return ["registered_local_lights": registered, "selected_local_lights": selected,
                "local_lights_engine_reported": selected, "local_light_selection_cap": cap,
                "reachable_local_lights_min": reachable.lowerBound, "reachable_local_lights_max": reachable.upperBound]
    }

    private func reachableLightCount(_ manifest: SceneManifest, pose: CameraPose, size: [Int]) -> ClosedRange<Int> {
        // Independent camera-space test of a light range sphere against the six view planes.
        // A small tolerance leaves rounding at a plane as indeterminate.
        let forward = simd_normalize(pose.target - pose.eye)
        let right = simd_normalize(simd_cross(forward, pose.up))
        let up = simd_cross(right, forward)
        let camera = manifest.camera_path
        let vertical = tan(camera.fov_y_deg * .pi / 360)
        let horizontal = vertical * Float(size[0]) / Float(size[1])
        let horizontalNormal = sqrt(1 + horizontal * horizontal)
        let verticalNormal = sqrt(1 + vertical * vertical)
        let tolerance: Float = 0.0001
        var minimum = 0
        var maximum = 0
        for light in manifest.lighting.local_lights {
            let delta = CameraReplay.vec3(light.position) - pose.eye
            let depth = simd_dot(delta, forward)
            let x = abs(simd_dot(delta, right))
            let y = abs(simd_dot(delta, up))
            let nearest = min(depth - camera.near, camera.far - depth,
                              (depth * horizontal - x) / horizontalNormal,
                              (depth * vertical - y) / verticalNormal)
            if light.range <= 0 || nearest + light.range >= tolerance { minimum += 1 }
            if light.range <= 0 || nearest + light.range >= -tolerance { maximum += 1 }
        }
        return minimum...maximum
    }

    private func replay(pack: BenchmarkPack, options: BenchmarkOptions) async throws -> [String: Any] {
        let smoke = options.mode == .smoke
        let warmup = smoke ? 0.6 : pack.contract.warmup_s
        let duration = smoke ? 1.8 : pack.manifest.render_config.duration_s
        replayResult = nil
        completedThermalWindow = FootprintThermalWindow.Report()
        var footprint: FootprintSchedule?
        if options.measuresFootprint {
            guard let schedule = FootprintSchedule(duration: duration) else {
                throw BenchmarkFailure("--footprint task-vm-v1 requires a replay duration of 1–600 whole seconds.")
            }
            footprint = schedule
        }
        try Task.checkCancellation()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
                if Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }
                let replay = ActiveReplay(clock: ReplayWindow(armedAt: CACurrentMediaTime(), warmup: warmup, duration: duration),
                                          duration: duration, runID: options.runID,
                                          footprint: footprint, continuation: continuation)
                footprint = nil
                activeReplay = replay
                armReplayWatchdog(replay)
            }
        } onCancel: {
            Task { @MainActor [weak self] in self?.failRun("Replay was cancelled.") }
        }
        guard var result = replayResult else { throw BenchmarkFailure("Replay ended without a measurement report.") }
        result["warmup_s"] = warmup
        if smoke && options.scene == "U09" { result["camera_oracle"] = try verifyCutReplay(pack) }
        return result
    }

    private func replayReport(_ replay: ActiveReplay, summary: ReplayWindow.Summary, end: ReplayCounters,
                              excludedFrame: UInt64) throws -> [String: Any] {
        guard let start = replay.baseline, let firstFrame = replay.firstFrame, let lastFrame = replay.lastFrame,
              end.engine.framesEncoded > start.engine.framesEncoded, end.presented > start.presented,
              (end.diagnostics?.buffersErrored ?? 0) == (start.diagnostics?.buffersErrored ?? 0),
              (end.diagnostics?.deviceLosses ?? 0) == (start.diagnostics?.deviceLosses ?? 0)
        else { throw BenchmarkFailure("The measured window had no rendered frames or observed a Metal failure.") }
        if replay.footprint == nil { replay.thermalStates.insert(Self.thermalState()) }
        return [
            "requested_measure_s": replay.duration, "observed_measure_s": summary.observedDuration,
            "end_overshoot_s": summary.observedDuration - replay.duration,
            "max_end_overshoot_s": ReplayWindow.maximumEndOvershoot,
            "first_included_display_link_index": firstFrame, "last_included_display_link_index": lastFrame,
            "last_included_route_elapsed_s": summary.lastIncludedElapsed, "excluded_end_display_link_index": excludedFrame,
            "display_link_callbacks": summary.callbacks,
            "host_present_calls": end.presented - start.presented,
            "engine_encoded_frames": end.engine.framesEncoded - start.engine.framesEncoded,
            "engine_draw_calls_last_frame": end.engine.drawCalls,
            "engine_triangles_last_frame": end.engine.triangles,
            "engine_instances_last_frame": end.engine.instances, "engine_upload_bytes_total": end.engine.uploadBytesTotal,
            "host_dropped_frames_delta": delta(end.diagnostics?.framesDropped, start.diagnostics?.framesDropped),
            "thermal_states": replay.thermalStates.sorted(),
            "process_footprint_samples": replay.footprint?.legacySamples() ?? replay.memorySamples,
        ]
    }

    private func verifyCutReplay(_ pack: BenchmarkPack) throws -> [String: Any] {
        let cuts = pack.contract.camera_cuts_s
        let path = pack.manifest.camera_path
        let quarter = LinearReplay.pose(path, cuts: cuts, at: 3)
        let hold = LinearReplay.pose(path, cuts: cuts, at: 20)
        let cut = LinearReplay.pose(path, cuts: cuts, at: 22)
        let loop = LinearReplay.pose(path, cuts: cuts, at: 63)
        guard simd_distance(quarter.eye, [0, 3.1, 34.5]) < 0.00001,
              simd_distance(quarter.target, [0, 3.75, -4.5]) < 0.00001,
              hold.eye == SIMD3<Float>(15, 14, 32), cut.eye == SIMD3<Float>(-21, 18, -28), loop.eye == quarter.eye
        else { throw BenchmarkFailure("Linear/cut replay did not match U09's fixed camera examples.") }
        return ["t3_eye": array(quarter.eye), "t3_target": array(quarter.target), "t20_eye": array(hold.eye),
                "t22_eye": array(cut.eye), "t63_eye": array(loop.eye)]
    }

    private func array(_ vector: SIMD3<Float>) -> [Float] { [vector.x, vector.y, vector.z] }

    private func captureCheckpoints(_ capture: DrawableCapture, engine: Engine, scene: BenchSceneController,
                                    pack: BenchmarkPack, options: BenchmarkOptions) async throws -> [String: Any] {
        collecting = true
        defer { collecting = false }
        _ = DrawableCapture.prepareLayer()
        var lastGeometryFrame: UInt64 = 0
        for (index, checkpoint) in pack.manifest.checkpoints.enumerated() {
            let interval = signposter.beginInterval("W3D Checkpoint", "\(checkpoint.id, privacy: .public)")
            defer { signposter.endInterval("W3D Checkpoint", interval) }
            let before = EngineHost.status.presented
            try scene.setCheckpoint(index)
            try await waitFor("checkpoint pose") { EngineHost.status.presented >= before + 3 }
            let file = "\(pack.entry.scene)_\(pack.entry.density)_\(checkpoint.id).png"
            let pose = CameraReplay.pose(from: checkpoint)
            let viewport = try await captureCheckpointImage(capture, engine: engine, scene: scene, pack: pack,
                                                            options: options, file: file, pose: pose)
            var record: [String: Any] = [
                "id": checkpoint.id, "file": viewport.file, "sha256": viewport.hash,
                "width": viewport.width, "height": viewport.height, "metal_pixel_format_raw": viewport.pixelFormat,
                "encoded_frame_index": viewport.frame, "observed_render_profile": viewport.profile,
            ]
            if options.capturesGeometryMask {
                let clear = CameraReplay.vec4(pack.manifest.render_config.clear_color)
                var mask = GeometryMaskCapture(checkpoint: checkpoint.id, originalClear: clear,
                                               previousFrame: lastGeometryFrame)
                try viewport.record(in: &mask, as: .viewport)
                record["geometry_mask"] = try await captureGeometryControls(
                    capture, engine: engine, scene: scene, pack: pack, options: options,
                    pose: pose, mask: &mask, viewport: viewport)
                lastGeometryFrame = mask.lastFrame
            }
            checkpointRecords.append(record)
        }
        var result: [String: Any] = ["checkpoint_kind": "resolved_drawable_srgb8", "checkpoints": checkpointRecords]
        #if targetEnvironment(simulator)
        if pack.entry.scene == "U05" || pack.entry.scene == "U08",
           let checkpoint = pack.manifest.checkpoints.last {
            result["material_image_control"] = try await captureMaterialControl(
                capture, engine: engine, scene: scene, sceneID: pack.entry.scene, checkpoint: checkpoint.id)
        }
        #endif
        return result
    }

    private struct CheckpointImage {
        let file: String
        let hash: String
        let width: Int
        let height: Int
        let pixelFormat: UInt
        let frame: UInt64
        let profile: [String: Any]
        let drawStats: [String: UInt32]?

        func record(in mask: inout GeometryMaskCapture, as role: GeometryMaskCapture.Role) throws {
            try mask.record(role, file: file, sha256: hash, width: width, height: height, frameIndex: frame)
        }
    }

    private func captureCheckpointImage(_ capture: DrawableCapture, engine: Engine, scene: BenchSceneController,
                                        pack: BenchmarkPack, options: BenchmarkOptions, file: String,
                                        pose: CameraPose) async throws -> CheckpointImage {
        let frame = try await captureFrame(capture)
        let profile = try observedProfile(engine: engine, scene: scene, pack: pack, options: options, lightPose: pose)
        guard let output else { throw BenchmarkFailure("Checkpoint output is unavailable.") }
        #if targetEnvironment(simulator)
        let checkReferenceSize = pack.usesAlignedDrawable
        #else
        let checkReferenceSize = true
        #endif
        guard !checkReferenceSize || [frame.width, frame.height] == pack.referenceSize else {
            throw BenchmarkFailure("Checkpoint drawable does not have the reference extent.")
        }
        var drawStats: [String: UInt32]?
        if options.capturesGeometryMask {
            try checkGeometryCaptureState()
            guard frame.pixelFormat == .bgra8Unorm_srgb else {
                throw BenchmarkFailure("geometry-v2 readback did not acquire the observed sRGB drawable format.")
            }
            let latest = engine.stats
            guard latest.nodesDrawn > 0, latest.triangles > 0, latest.instances > 0 else {
                throw BenchmarkFailure("geometry-v2 has no latest-frame geometry counters.")
            }
            drawStats = ["nodes": latest.nodesDrawn, "triangles": latest.triangles, "instances": latest.instances]
        }
        let hash = try DrawableCapture.writePNG(frame, to: output.appendingPathComponent(file))
        return CheckpointImage(file: file, hash: hash, width: frame.width, height: frame.height,
                               pixelFormat: frame.pixelFormat.rawValue, frame: frame.frameIndex,
                               profile: profile, drawStats: drawStats)
    }

    private func captureGeometryControls(_ capture: DrawableCapture, engine: Engine, scene: BenchSceneController,
                                         pack: BenchmarkPack, options: BenchmarkOptions, pose: CameraPose,
                                         mask: inout GeometryMaskCapture, viewport: CheckpointImage) async throws -> [String: Any] {
        do {
            for role in GeometryMaskCapture.Role.allCases.dropFirst() {
                try checkGeometryCaptureState()
                let commandsBefore = engine.stats.commandsApplied
                try engine.setClearColor(role.clearColor(original: mask.originalClear))
                try await waitFor("geometry-v2 \(role.rawValue) clear command") {
                    engine.stats.commandsApplied > commandsBefore
                }
                let presented = EngineHost.status.presented
                try await waitFor("geometry-v2 \(role.rawValue) frames") { EngineHost.status.presented >= presented + 3 }
                let control = try await captureCheckpointImage(
                    capture, engine: engine, scene: scene, pack: pack, options: options,
                    file: role.filename(checkpoint: mask.checkpoint), pose: pose)
                guard control.drawStats == viewport.drawStats,
                      control.profile["selected_local_lights"] as? Int == viewport.profile["selected_local_lights"] as? Int else {
                    throw BenchmarkFailure("Geometry or light counters changed for \(mask.checkpoint)/\(role.rawValue).")
                }
                try control.record(in: &mask, as: role)
            }
            var report = try mask.report()
            // These are host snapshots after the readbacks, rather than per-frame GPU trace events.
            report["observed_draw_stats"] = viewport.drawStats
            report["draw_stats_source"] = "latest_host_counters_after_each_readback"
            return report
        } catch {
            capture.cancel()
            do {
                try engine.setClearColor(mask.originalClear)
            } catch let restorationError {
                throw BenchmarkFailure("\(error.localizedDescription) Clear restore failed: \(restorationError.localizedDescription)")
            }
            throw error
        }
    }

    #if targetEnvironment(simulator)
    /// Keeps the last authored checkpoint camera, attachment and material inputs. Only
    /// directional shadow recording (U05) or the sample factors (U08) change.
    private func captureMaterialControl(_ capture: DrawableCapture, engine: Engine, scene: BenchSceneController,
                                        sceneID: String, checkpoint: String) async throws -> [String: Any] {
        let foliage = sceneID == "U05"
        let before = EngineHost.status.presented
        if foliage {
            try scene.setDirectionalShadowsEnabled(false)
        } else {
            try scene.setPBRControlEnabled(true)
        }
        try await waitFor("material control frame") {
            EngineHost.status.presented >= before + 3
                && (!foliage || engine.renderDiagnostics?.frame?.directionalShadow.state == .disabled)
        }
        let frame = try await captureFrame(capture)
        let file = foliage ? "U05_shadow_disabled_control.png" : "U08_constant_pbr_factors_control.png"
        guard let output else { throw BenchmarkFailure("Material control output is unavailable.") }
        let hash = try DrawableCapture.writePNG(frame, to: output.appendingPathComponent(file))
        var record: [String: Any] = [
            "file": file, "sha256": hash, "width": frame.width, "height": frame.height,
            "checkpoint": checkpoint, "encoded_frame_index": frame.frameIndex,
            "kind": foliage ? "directional_shadow_disabled" : "uniform_sample_pbr_factors",
        ]
        if foliage {
            record["foliage"] = try observedFoliage(engine: engine, scene: scene, enabled: false)
        } else {
            record["metallic"] = 0.5
            record["roughness"] = 0.38
        }

        let beforeRestore = EngineHost.status.presented
        if foliage {
            try scene.setDirectionalShadowsEnabled(true)
        } else {
            try scene.setPBRControlEnabled(false)
        }
        try await waitFor("restored material frame") {
            EngineHost.status.presented >= beforeRestore + 3
                && (!foliage || engine.renderDiagnostics?.frame?.directionalShadow.state == .recorded)
        }
        return record
    }
    #endif

    private func captureFrame(_ capture: DrawableCapture) async throws -> DrawableCapture.Frame {
        let strict = options?.capturesGeometryMask == true
        let attempts = strict ? 1 : 3
        let dropped = capture.counters.droppedRetries
        for _ in 0..<attempts {
            guard let before = EngineHost.diagnostics else { throw BenchmarkFailure("Metal completion diagnostics are unavailable.") }
            let request = capture.request()
            try await waitFor("checkpoint readback encode") {
                _ = DrawableCapture.prepareLayer()
                switch capture.currentState {
                case .encoded, .refused: return true
                default: return false
                }
            }
            if let refusal = capture.refusalReason { throw BenchmarkFailure(refusal) }
            guard case let .encoded(id, frame) = capture.currentState, id == request else { continue }
            let presented = EngineHost.status.presented
            try await waitFor("checkpoint render submission") { EngineHost.status.presented >= presented + 2 }
            guard let coveringCommit = EngineHost.diagnostics?.buffersCommitted else {
                throw BenchmarkFailure("Metal submission diagnostics are unavailable.")
            }
            try await waitFor("checkpoint readback completion") {
                guard let diagnostics = EngineHost.diagnostics else { return false }
                return diagnostics.buffersCompleted + diagnostics.buffersErrored >= coveringCommit
            }
            if (!strict || capture.counters.droppedRetries == dropped),
               EngineHost.diagnostics?.buffersErrored == before.buffersErrored,
               capture.currentState == .encoded(id: request, frameIndex: frame),
               let captured = capture.take(id: request) { return captured }
            capture.cancel()
        }
        throw BenchmarkFailure(strict ? "geometry-v2 readback dropped or did not complete."
                                       : "Checkpoint readback did not complete successfully in three attempts.")
    }

    private func delta(_ finish: UInt64?, _ start: UInt64?) -> Any {
        guard let finish, let start, finish >= start else { return NSNull() }
        return finish - start
    }

    private func waitFor(_ item: String, timeout: Double = 8.0, until test: () -> Bool) async throws {
        let deadline = CACurrentMediaTime() + timeout
        while !test() {
            if let failure { throw BenchmarkFailure(failure) }
            if collecting, options?.capturesGeometryMask == true { try checkGeometryCaptureState() }
            guard CACurrentMediaTime() < deadline else { throw BenchmarkFailure("Timed out waiting for \(item).") }
            try await Task.sleep(nanoseconds: 30_000_000)
        }
        if collecting, options?.capturesGeometryMask == true { try checkGeometryCaptureState() }
    }

    private func checkGeometryCaptureState() throws {
        let host = EngineHost.status
        guard failure == nil, engineError == nil, host.halt == .none, host.state == .running,
              host.surface == visibleSurface else {
            throw BenchmarkFailure(failure ?? engineError ?? "The host stopped or changed surface during geometry-v2 capture.")
        }
    }

    private func stopDrawing() {
        collecting = false
        if let activeReplay { finishReplay(activeReplay, error: BenchmarkFailure("Replay stopped.")) }
        if engine != nil { EngineHost.renderMode = .onDemand }
    }

    private func prepareOutput(id: String) throws {
        let documents = try FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                                   appropriateFor: nil, create: true)
        let folder = isIFCMeshExperiment ? "unreal-ios-ifc-mesh-layout" : "unreal-ios"
        let url = documents.appendingPathComponent(folder, isDirectory: true).appendingPathComponent(id, isDirectory: true)
        guard !FileManager.default.fileExists(atPath: url.path) else { throw BenchmarkFailure("Run ID already exists: \(id).") }
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        output = url
    }

    private func report(result: String, supplemental: [String: Any]) throws {
        guard let output else { throw BenchmarkFailure("No output directory for the run.") }
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        var record: [String: Any] = [
            "schema": "w3d-unreal-ios/rust-run/1", "status": result,
            "engine": "rust", "renderer": "wgpu_metal", "run_id": output.lastPathComponent,
            "recorded_at_utc": formatter.string(from: Date()),
            "os_version": UIDevice.current.systemVersion, "observation_source": "app_diagnostics",
        ]
        if isIFCMeshExperiment {
            record["schema"] = "w3d-unreal-ios/ifc-mesh-layout/1"
            record["observation_source"] = "local_ifc_mesh_layout_diagnostics"
            if let layout = options?.ifcMeshLayout {
                record["ifc_mesh_layout"] = layout.report(
                    meshes: ifcMeshObservations, sceneBuildNS: ifcSceneBuildNS,
                    sceneToFirstHostPresentNS: ifcSceneToFirstHostPresentNS
                )
            }
        }
        #if targetEnvironment(simulator)
        record["platform"] = "ios_simulator"
        #else
        record["platform"] = "ios_device"
        #endif
        if let options {
            record["profile"] = options.profile.rawValue
            record["target_fps"] = options.targetFPS
            record["scene"] = options.scene
            record["density"] = options.density
            record["mode"] = options.mode.rawValue
        }
        if let pack {
            record["manifest_sha256"] = pack.entry.manifest_sha256
            record["replay_sha256"] = pack.entry.replay_sha256
            record["requested_features"] = pack.contract.required_features.sorted()
        }
        record["initial_render_profile"] = initialProfile
        record["observed_render_profile"] = currentProfile
        if let completedFootprint { record["process_footprint"] = completedFootprint.report() }
        if !checkpointRecords.isEmpty { record["checkpoints"] = checkpointRecords }
        record.merge(supplemental) { _, right in right }
        if options?.measuresFootprint == true {
            record["process_pid"] = ProcessInfo.processInfo.processIdentifier
            record["thermal_window_observed"] = result != "failed" && completedThermalWindow.observed
            record["thermal_states"] = completedThermalWindow.states
        }
        let data = try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys, .prettyPrinted])
        try data.write(to: output.appendingPathComponent("report.json"), options: .atomic)
        FileHandle.standardOutput.write(Data("W3D-RUST-RUN \(output.lastPathComponent) \(result)\n".utf8))
    }

    private static func thermalState() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }
}
