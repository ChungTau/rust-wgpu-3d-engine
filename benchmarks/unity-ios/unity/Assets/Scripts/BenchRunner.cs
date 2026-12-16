using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using UnityEngine;
using UnityEngine.Rendering;

namespace WGPU3DBench
{
    public sealed class BenchRunner : MonoBehaviour
    {
        [DllImport("__Internal")]
        private static extern ulong w3d_unity_signpost_begin(string name, string message);

        [DllImport("__Internal")]
        private static extern void w3d_unity_signpost_end(string name, ulong sid);

        [DllImport("__Internal")]
        private static extern double w3d_unity_phys_footprint_mb();

        [DllImport("__Internal")]
        private static extern string w3d_unity_process_args_joined();

        [DllImport("__Internal")]
        private static extern string w3d_unity_thermal_state();

        // Startup clock shared with the Rust apps (BenchSignpost.mm, ProcessClock.swift).
        [DllImport("__Internal")]
        private static extern double w3d_unity_ms_since_process_start();

        [DllImport("__Internal")]
        private static extern IntPtr w3d_unity_first_present_event_func();

        [DllImport("__Internal")]
        private static extern double w3d_unity_first_present_ms();

        // Must equal kW3DFirstPresentEvent in BenchSignpost.mm.
        private const int FirstPresentEventId = 0x57334450;
        // startup_clock.source values; the first is the Rust app's too (ProcessClock.firstPresentSource).
        private const string FirstPresentClockSource = "process_start_to_first_present_submit_v1";
        private const string EndOfFrameClockSource = "process_start_to_end_of_first_frame_v1";

        private string _scene = "S09";
        private string _density = "1x";
        private string _mode = "bench";
        private int _targetFps = 60;
        private double _warmupS = 2.0;
        private double _settleS = 1.0;
        private double _measureS = 6.0;
        private double _checkpointDwellS = 2.0;
        private string _runId = "unity-local";

        private Camera _cam;
        private SceneManifest _manifest;
        private BenchSceneLoader _loader;
        private OnDemandController _onDemand;
        private readonly List<string> _frameLines = new List<string>(1024);
        private bool _animate;
        private double _animStart;
        private double _currentPhase;
        private bool _recording;
        private double _prevFrameTime;
        private ulong _frameIndex;
        private double _peakFootprintMb;
        private string _initialThermal = "unknown";
        // Milliseconds since process start at BenchRunner.Awake (the player and graphics are up) and
        // after the scene was built; -1 if not measured.
        private double _firstScriptMs = -1.0;
        private double _sceneLoadMs = -1.0;

        private static bool IsIOS => Application.platform == RuntimePlatform.IPhonePlayer;

        private void Awake()
        {
            _firstScriptMs = IsIOS ? w3d_unity_ms_since_process_start() : -1.0;
            ParseArgs();
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = _targetFps;
            _cam = Camera.main;
            _onDemand = gameObject.AddComponent<OnDemandController>();
            _initialThermal = SampleThermal();
        }

        private IEnumerator Start()
        {
            while (!SplashScreen.isFinished)
            {
                yield return null;
            }
            if (_scene != "S00")
            {
                string dir = BenchManifestLoader.SceneDir(_scene, _density);
                _manifest = BenchManifestLoader.Load(dir);
                if (_manifest.render_config.initialize_renderer)
                {
                    _loader = new BenchSceneLoader();
                    _loader.Build(_manifest, dir, _cam);
                }
            }
            _sceneLoadMs = IsIOS ? w3d_unity_ms_since_process_start() : -1.0;

            if (_mode == "startup")
            {
                // The end of the first frame that rendered the loaded scene. The plugin event runs on
                // the render thread after this frame's commands, right before its present: the same
                // instant the Rust app records (the present call of frame 1), on the same clock
                // (process start, BenchSignpost.mm).
                yield return new WaitForEndOfFrame();
                double playerClockMs = Time.realtimeSinceStartupAsDouble * 1000.0;
                double endOfFrameMs = IsIOS ? w3d_unity_ms_since_process_start() : -1.0;
                if (IsIOS)
                {
                    GL.IssuePluginEvent(w3d_unity_first_present_event_func(), FirstPresentEventId);
                }
                double firstPresentedMs = -1.0;
                for (int i = 0; i < 30 && firstPresentedMs < 0.0 && IsIOS; i++)
                {
                    yield return null;
                    firstPresentedMs = w3d_unity_first_present_ms();
                }
                string clockSource = FirstPresentClockSource;
                string firstPresent = "render-thread plugin event after the first scene frame, before its present";
                string status = "PASS";
                var errors = new List<string>();
                if (firstPresentedMs < 0.0)
                {
                    // No render-thread event: fall back to the main thread's end of frame, under
                    // another clock source, which compare refuses to set against the Rust value.
                    firstPresentedMs = endOfFrameMs;
                    clockSource = EndOfFrameClockSource;
                    firstPresent = "main-thread end of the first scene frame (render-thread event not received)";
                    status = "PROVISIONAL";
                    errors.Add("first-present render event not received; startup_first_presented_ms is the end of the first frame");
                }
                if (firstPresentedMs < 0.0)
                {
                    status = "FAIL";
                    errors.Add("process start time unavailable (sysctl KERN_PROC_PID); startup not measured");
                }
                double tInput = Time.realtimeSinceStartupAsDouble;
                if (_cam != null)
                {
                    _cam.transform.position += new Vector3(0.01f, 0f, 0f);
                }
                _onDemand.MarkDirty();
                yield return new WaitForEndOfFrame();
                double interactiveMs = (Time.realtimeSinceStartupAsDouble - tInput) * 1000.0;
                double resident = Application.platform == RuntimePlatform.IPhonePlayer ? w3d_unity_phys_footprint_mb() : 0.0;
                var startupMetrics = new Dictionary<string, object>
                {
                    { "startup_interactive_response_ms", interactiveMs },
                    { "startup_player_clock_first_frame_ms", playerClockMs },
                    { "phys_footprint_peak_mb", resident },
                };
                if (firstPresentedMs >= 0.0) startupMetrics["startup_first_presented_ms"] = firstPresentedMs;
                if (_firstScriptMs >= 0.0) startupMetrics["startup_first_script_ms"] = _firstScriptMs;
                if (_sceneLoadMs >= 0.0) startupMetrics["startup_scene_load_ms"] = _sceneLoadMs;
                var startupClock = new Dictionary<string, string>
                {
                    { "source", clockSource },
                    { "origin", "sysctl(KERN_PROC_PID).kp_proc.p_starttime, CLOCK_REALTIME" },
                    { "first_present", firstPresent },
                };
                ExportDone(status, startupMetrics, startupClock, errors);
                yield break;
            }

            if (_mode == "checkpoints")
            {
                _animate = false;
                string shotsDir = Path.Combine(Application.persistentDataPath, "bench-runs", _runId, "screenshots");
                Directory.CreateDirectory(shotsDir);
                int count = _manifest != null && _manifest.checkpoints != null ? _manifest.checkpoints.Length : 0;
                for (int i = 0; i < count; i++)
                {
                    var cp = _manifest.checkpoints[i];
                    CameraReplay.ApplyCheckpoint(_cam, cp);
                    _currentPhase = cp.t;
                    _onDemand.MarkDirty();
                    yield return null;
                    yield return null;
                    yield return new WaitForEndOfFrame();
                    var tex = new Texture2D(Screen.width, Screen.height, TextureFormat.RGBA32, false);
                    tex.ReadPixels(new Rect(0, 0, Screen.width, Screen.height), 0, 0);
                    tex.Apply(false, false);
                    byte[] png = ImageConversion.EncodeToPNG(tex);
                    Destroy(tex);
                    string fileName = $"{_scene}_{_density}_CP{i + 1:D2}.png";
                    File.WriteAllBytes(Path.Combine(shotsDir, fileName), png);
                    Debug.Log($"W3D-PHASE0-CP {cp.id} {cp.label} {fileName}");
                    if (_checkpointDwellS > 0.0)
                    {
                        yield return new WaitForSecondsRealtime((float)Math.Min(_checkpointDwellS, 0.25));
                    }
                }
                double ckptMem = Application.platform == RuntimePlatform.IPhonePlayer ? w3d_unity_phys_footprint_mb() : 0.0;
                ExportDone("PASS", new Dictionary<string, object>
                {
                    { "checkpoint_count", count },
                    { "phys_footprint_peak_mb", ckptMem },
                });
                yield break;
            }

            if (_mode == "idle")
            {
                _animate = false;
                _currentPhase = 0.0;
                _onDemand.OnDemandEnabled = true;
                _onDemand.IdleInterval = 3600;
                yield return new WaitForSecondsRealtime((float)_warmupS);
                yield return new WaitForSecondsRealtime((float)_settleS);
                double idleT0 = Time.realtimeSinceStartupAsDouble;
                ulong idleSid = Application.platform == RuntimePlatform.IPhonePlayer
                    ? w3d_unity_signpost_begin("idle-window", $"{_scene}:{_density}")
                    : 0;
                yield return new WaitForSecondsRealtime((float)_measureS);
                if (Application.platform == RuntimePlatform.IPhonePlayer)
                    w3d_unity_signpost_end("idle-window", idleSid);
                double idleT1 = Time.realtimeSinceStartupAsDouble;
                double wakeStart = Time.realtimeSinceStartupAsDouble;
                if (_cam != null)
                {
                    _cam.transform.position += new Vector3(0.01f, 0f, 0f);
                }
                _onDemand.MarkDirty();
                yield return new WaitForEndOfFrame();
                double wakeMs = (Time.realtimeSinceStartupAsDouble - wakeStart) * 1000.0;
                double idleMem = Application.platform == RuntimePlatform.IPhonePlayer ? w3d_unity_phys_footprint_mb() : 0.0;
                ExportDone("PASS", new Dictionary<string, object>
                {
                    { "measured_duration_s", idleT1 - idleT0 },
                    { "idle_wake_response_ms", wakeMs },
                    { "phys_footprint_peak_mb", idleMem },
                });
                yield break;
            }

            // Warmup
            _animate = true;
            _animStart = Time.realtimeSinceStartupAsDouble;
            yield return new WaitForSecondsRealtime((float)_warmupS);

            // Settle
            yield return new WaitForSecondsRealtime((float)_settleS);

            // Timed measurement window
            _frameLines.Clear();
            _frameLines.Add("frame_index,presented_delta,display_interval_ms,thermal_state,phys_footprint_mb");
            _prevFrameTime = Time.realtimeSinceStartupAsDouble;
            _frameIndex = 0;
            ulong sid = Application.platform == RuntimePlatform.IPhonePlayer
                ? w3d_unity_signpost_begin("bench-window", $"{_scene}:{_density}")
                : 0;
            double t0 = Time.realtimeSinceStartupAsDouble;
            _recording = true;
            yield return new WaitForSecondsRealtime((float)_measureS);
            _recording = false;
            double t1 = Time.realtimeSinceStartupAsDouble;
            if (Application.platform == RuntimePlatform.IPhonePlayer)
                w3d_unity_signpost_end("bench-window", sid);

            WriteResults(t1 - t0);
        }

        private void Update()
        {
            if (_manifest != null && _loader != null)
            {
                if (_animate)
                {
                    double elapsed = Time.realtimeSinceStartupAsDouble - _animStart;
                    CameraReplay.ApplyToCamera(_cam, _manifest.camera_path, elapsed);
                    _loader.UpdateAndRender(elapsed);
                }
                else
                {
                    _loader.UpdateAndRender(_currentPhase);
                }
            }

            if (_recording)
            {
                double now = Time.realtimeSinceStartupAsDouble;
                double dtMs = (now - _prevFrameTime) * 1000.0;
                _prevFrameTime = now;
                _frameIndex++;
                double mem = Application.platform == RuntimePlatform.IPhonePlayer ? w3d_unity_phys_footprint_mb() : 0.0;
                if (mem > _peakFootprintMb) _peakFootprintMb = mem;
                _frameLines.Add(string.Format(CultureInfo.InvariantCulture, "{0},1,{1:F4},{2},{3:F3}", _frameIndex, dtMs, SampleThermal(), mem));
            }
        }

        private void WriteResults(double elapsed)
        {
            string dir = Path.Combine(Application.persistentDataPath, "bench-runs", _runId);
            Directory.CreateDirectory(dir);
            File.WriteAllLines(Path.Combine(dir, "frames.csv"), _frameLines, Encoding.UTF8);
            double mem = Application.platform == RuntimePlatform.IPhonePlayer ? w3d_unity_phys_footprint_mb() : 0.0;
            if (mem > _peakFootprintMb) _peakFootprintMb = mem;
            ExportDone("PASS", new Dictionary<string, object>
            {
                { "measured_duration_s", elapsed },
                { "presented_frames", _frameIndex },
                { "delivered_fps", elapsed > 0 ? _frameIndex / elapsed : 0.0 },
                { "phys_footprint_peak_mb", _peakFootprintMb },
            });
        }

        private string SampleThermal()
        {
            return Application.platform == RuntimePlatform.IPhonePlayer
                ? (w3d_unity_thermal_state() ?? "unknown")
                : "unknown";
        }

        private static int ThermalRank(string t) => t switch
        {
            "nominal" => 0,
            "fair" => 1,
            "serious" => 2,
            "critical" => 3,
            _ => -1,
        };

        private static string JsonString(string s)
        {
            var sb = new StringBuilder("\"");
            foreach (char c in s ?? "")
            {
                if (c == '"' || c == '\\') sb.Append('\\').Append(c);
                else if (c < ' ') sb.Append(' ');
                else sb.Append(c);
            }
            return sb.Append('"').ToString();
        }

        // Which additional-light loop the bench lit shader ran (the record's render_features.light_loop):
        // "cluster" (Forward+: every light of the pixel's cluster) or "per_object" (Forward: at most
        // the per-object limit, 8). URP enables the global _CLUSTER_LIGHT_LOOP keyword on every
        // Forward+ frame; the shader must declare it too, or the per-object variant runs
        // ("cluster_undeclared"). The suite refuses a run whose loop is not its renderer variant's.
        private static string LightLoop()
        {
            bool clusterOn = Shader.IsKeywordEnabled("_CLUSTER_LIGHT_LOOP");
            Shader lit = Shader.Find("WGPU3DBench/Lambert");
            bool declared = lit != null && lit.keywordSpace.FindKeyword("_CLUSTER_LIGHT_LOOP").isValid;
            if (!clusterOn)
            {
                return "per_object";
            }
            return declared ? "cluster" : "cluster_undeclared";
        }

        private void ExportDone(string status, Dictionary<string, object> metrics)
        {
            ExportDone(status, metrics, null, null);
        }

        private void ExportDone(string status, Dictionary<string, object> metrics, Dictionary<string, string> startupClock, List<string> errors)
        {
            string finalThermal = SampleThermal();
            string maxThermal = ThermalRank(finalThermal) >= ThermalRank(_initialThermal) ? finalThermal : _initialThermal;
            var sb = new StringBuilder();
            sb.Append("{\"status\":\"").Append(status).Append('"');
            sb.Append(",\"width_px\":").Append(Screen.width);
            sb.Append(",\"height_px\":").Append(Screen.height);
            sb.Append(",\"render_mode\":\"").Append(_mode == "idle" ? "onDemand" : "continuous").Append('"');
            sb.Append(",\"render_features\":{\"light_loop\":\"").Append(LightLoop()).Append("\"}");
            sb.Append(",\"thermal_state\":{\"initial\":\"").Append(_initialThermal)
              .Append("\",\"final\":\"").Append(finalThermal)
              .Append("\",\"max_observed\":\"").Append(maxThermal).Append("\"}");
            sb.Append(",\"metrics\":{");
            bool first = true;
            foreach (var kv in metrics)
            {
                if (!first) sb.Append(',');
                first = false;
                sb.Append('"').Append(kv.Key).Append("\":").Append(JsonValue(kv.Value));
            }
            sb.Append('}');
            if (startupClock != null)
            {
                sb.Append(",\"startup_clock\":{");
                bool firstClock = true;
                foreach (var kv in startupClock)
                {
                    if (!firstClock) sb.Append(',');
                    firstClock = false;
                    sb.Append(JsonString(kv.Key)).Append(':').Append(JsonString(kv.Value));
                }
                sb.Append('}');
            }
            if (errors != null && errors.Count > 0)
            {
                sb.Append(",\"errors\":[");
                for (int i = 0; i < errors.Count; i++)
                {
                    if (i > 0) sb.Append(',');
                    sb.Append(JsonString(errors[i]));
                }
                sb.Append(']');
            }
            sb.Append('}');
            string json = sb.ToString();
            string dir = Path.Combine(Application.persistentDataPath, "bench-runs", _runId);
            Directory.CreateDirectory(dir);
            File.WriteAllText(Path.Combine(dir, "measurements.json"), json, Encoding.UTF8);
            Console.WriteLine("W3D-PHASE0-DONE " + json);
            Debug.Log("W3D-PHASE0-DONE " + json);
        }

        // Numbers in invariant culture, booleans as JSON booleans.
        private static string JsonValue(object v)
        {
            if (v is bool b) return b ? "true" : "false";
            return Convert.ToString(v, CultureInfo.InvariantCulture);
        }

        private void ParseArgs()
        {
            string[] args = Application.platform == RuntimePlatform.IPhonePlayer
                ? (w3d_unity_process_args_joined() ?? "").Split('\n')
                : Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
            {
                if (args[i] == "--scene") _scene = args[i + 1];
                else if (args[i] == "--density") _density = args[i + 1];
                else if (args[i] == "--mode") _mode = args[i + 1];
                else if (args[i] == "--target-fps" && int.TryParse(args[i + 1], out int fps)) _targetFps = fps;
                else if (args[i] == "--warmup" && double.TryParse(args[i + 1], NumberStyles.Float, CultureInfo.InvariantCulture, out double w)) _warmupS = w;
                else if (args[i] == "--settle" && double.TryParse(args[i + 1], NumberStyles.Float, CultureInfo.InvariantCulture, out double s)) _settleS = s;
                else if (args[i] == "--measure" && double.TryParse(args[i + 1], NumberStyles.Float, CultureInfo.InvariantCulture, out double m)) _measureS = m;
                else if (args[i] == "--checkpoint-dwell" && double.TryParse(args[i + 1], NumberStyles.Float, CultureInfo.InvariantCulture, out double cd)) _checkpointDwellS = cd;
                else if (args[i] == "--run-id") _runId = args[i + 1];
            }
        }
    }
}
