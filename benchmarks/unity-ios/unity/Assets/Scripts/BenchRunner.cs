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

        private void Awake()
        {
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

            if (_mode == "startup")
            {
                yield return new WaitForEndOfFrame();
                double firstPresentedMs = Time.realtimeSinceStartupAsDouble * 1000.0;
                double tInput = Time.realtimeSinceStartupAsDouble;
                if (_cam != null)
                {
                    _cam.transform.position += new Vector3(0.01f, 0f, 0f);
                }
                _onDemand.MarkDirty();
                yield return new WaitForEndOfFrame();
                double interactiveMs = (Time.realtimeSinceStartupAsDouble - tInput) * 1000.0;
                double resident = Application.platform == RuntimePlatform.IPhonePlayer ? w3d_unity_phys_footprint_mb() : 0.0;
                ExportDone("PASS", new Dictionary<string, object>
                {
                    { "startup_first_presented_ms", firstPresentedMs },
                    { "startup_interactive_response_ms", interactiveMs },
                    { "phys_footprint_peak_mb", resident },
                });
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

        private void ExportDone(string status, Dictionary<string, object> metrics)
        {
            string finalThermal = SampleThermal();
            string maxThermal = ThermalRank(finalThermal) >= ThermalRank(_initialThermal) ? finalThermal : _initialThermal;
            var sb = new StringBuilder();
            sb.Append("{\"status\":\"").Append(status).Append('"');
            sb.Append(",\"width_px\":").Append(Screen.width);
            sb.Append(",\"height_px\":").Append(Screen.height);
            sb.Append(",\"render_mode\":\"").Append(_mode == "idle" ? "onDemand" : "continuous").Append('"');
            sb.Append(",\"thermal_state\":{\"initial\":\"").Append(_initialThermal)
              .Append("\",\"final\":\"").Append(finalThermal)
              .Append("\",\"max_observed\":\"").Append(maxThermal).Append("\"}");
            sb.Append(",\"metrics\":{");
            bool first = true;
            foreach (var kv in metrics)
            {
                if (!first) sb.Append(',');
                first = false;
                sb.Append('"').Append(kv.Key).Append("\":").Append(Convert.ToString(kv.Value, CultureInfo.InvariantCulture));
            }
            sb.Append("}}");
            string json = sb.ToString();
            string dir = Path.Combine(Application.persistentDataPath, "bench-runs", _runId);
            Directory.CreateDirectory(dir);
            File.WriteAllText(Path.Combine(dir, "measurements.json"), json, Encoding.UTF8);
            Console.WriteLine("W3D-PHASE0-DONE " + json);
            Debug.Log("W3D-PHASE0-DONE " + json);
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
