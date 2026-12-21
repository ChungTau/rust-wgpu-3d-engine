import SwiftUI
import WGPU3DEngine

struct ContentView: View {
    @ObservedObject var model: DemoModel

    var body: some View {
        ZStack(alignment: .topLeading) {
            Color.black.ignoresSafeArea()
            if let engine = model.engine, model.attached {
                EngineView(engine: engine)
                    .cameraControls(true)
                    .preferredFrameRateRange(CAFrameRateRange(minimum: 30, maximum: 120,
                                                              preferred: 120))
                    .cadencePolicy(model.cadencePolicy)
                    .onFrame { [model] frame in model.onFrame(frame) }
                    .onStateChange { [model] state in model.onStateChange(state) }
                    .padding(model.shrunk ? 48 : 0)
                    .ignoresSafeArea()
            } else {
                Text(model.engine == nil ? "No engine" : "Engine view detached")
                    .foregroundColor(.gray)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            Overlay(model: model)
                .padding(8)
        }
    }
}

/// The compact overlay: state, counters and controls.
private struct Overlay: View {
    @ObservedObject var model: DemoModel

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(stateLine).foregroundColor(stateColor)
            Text("presented \(model.status.presented)  surface \(model.status.surface?.rawValue ?? 0)")
            Text("draws \(model.stats.drawCalls)  tris \(model.stats.triangles)  inst \(model.stats.instances)  msaa \(model.stats.sampleCount)")
            Text(passesLine)
            Text(invariantLine).foregroundColor(invariantsHold ? .green : .red)
            Text("dropped \(d.framesDropped)  surf dropped \(d.surfacesDropped)  retained \(d.surfacesRetained)  losses \(d.deviceLosses)  in flight \(d.framesInFlight)")
            if let error = model.setupError {
                Text(error).foregroundColor(.red).lineLimit(3)
            }
            if let line = model.selfTestLine {
                Text(line).foregroundColor(line.contains("PASS") ? .green : .red).lineLimit(2)
            }
            if let profile = model.profileFigures {
                Text(profile)
            }
            HStack(spacing: 6) {
                Button(model.renderMode == .continuous ? "Continuous" : "On demand") {
                    model.setRenderMode(model.renderMode == .continuous ? .onDemand : .continuous)
                }
                Button(model.animate ? "Animate: on" : "Animate: off") {
                    model.animate.toggle()
                }
                Button(model.attached ? "Detach" : "Attach") {
                    model.toggleAttached()
                }
            }
            .buttonStyle(.bordered)
            .padding(.top, 2)
            Button(model.cadencePolicy == nil ? "Mobile profile" : "Default profile") {
                model.toggleMobileProfile()
            }
            .buttonStyle(.bordered)
        }
        .font(.system(size: 11, design: .monospaced))
        .foregroundColor(.white)
        .padding(8)
        .background(Color.black.opacity(0.55))
        .cornerRadius(8)
    }

    private var d: Diagnostics { model.diagnostics }

    private var stateLine: String {
        let state = model.viewState
        var line = "state \(state.surfaceState.rawValue)  halt \(state.halt.rawValue)"
        if state.surfaceState != .running {
            line += "  refusal \(state.refusal.rawValue)"
        }
        if state.isWaitingForAnotherView { line += "  waiting" }
        if state.isRetiringSurface { line += "  retiring" }
        return line
    }

    private var stateColor: Color {
        model.viewState.halt == .none ? .white : .red
    }

    private var invariantsHold: Bool {
        d.commitsAfterClose == 0 && d.commitsOutsideSections == 0 && d.unseen == 0
            && d.forwarded == 0
    }

    /// The optional passes of the last frame (render features, ambient occlusion, LOD).
    private var passesLine: String {
        let r = model.renderStats
        return "prepass \(r.prepassDrawCalls)  ao \(r.ambientOcclusionPasses)  lod \(r.nodesLODReduced)/\(r.nodesLODCulled)  occl \(r.occlusionCulledDraws)  lights \(r.localLights)  tiles \(r.lightTiles)  oit \(r.transparencyDrawCalls)"
    }

    private var invariantLine: String {
        "afterClose \(d.commitsAfterClose)  outside \(d.commitsOutsideSections)  unseen \(d.unseen)  fwd \(d.forwarded)"
    }
}
