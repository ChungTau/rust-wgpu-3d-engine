using System;
using System.Collections;
using System.Globalization;
using System.IO;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.Rendering;

namespace WGPU3DBench
{
    public sealed class ShellStartup : MonoBehaviour
    {
        [DllImport("__Internal")]
        private static extern double w3d_unity_phys_footprint_mb();

        [DllImport("__Internal")]
        private static extern string w3d_unity_process_args_joined();

        [DllImport("__Internal")]
        private static extern string w3d_unity_thermal_state();

        [DllImport("__Internal")]
        private static extern double w3d_unity_ms_since_process_start();

        // The Rust shell ends at its first main-queue turn (no rendering); this one at the end of the
        // first frame, so the sources differ and compare does not set them against each other.
        private const string ShellClockSource = "process_start_to_end_of_first_frame_v1";

        private string _runId = "unity-shell";

        private void Awake()
        {
            Application.targetFrameRate = 60;
            string[] args = Application.platform == RuntimePlatform.IPhonePlayer
                ? (w3d_unity_process_args_joined() ?? "").Split('\n')
                : Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++)
            {
                if (args[i] == "--run-id")
                {
                    _runId = args[i + 1];
                }
            }
        }

        private IEnumerator Start()
        {
            while (!SplashScreen.isFinished)
            {
                yield return null;
            }
            yield return new WaitForEndOfFrame();
            // From the process start (BenchSignpost.mm), as every startup time of the suite; the
            // player clock of earlier records is kept as startup_player_clock_ready_ms.
            double playerClockMs = Time.realtimeSinceStartupAsDouble * 1000.0;
            double readyMs = Application.platform == RuntimePlatform.IPhonePlayer ? w3d_unity_ms_since_process_start() : -1.0;
            string status = readyMs >= 0.0 ? "PASS" : "FAIL";
            double mem = Application.platform == RuntimePlatform.IPhonePlayer ? w3d_unity_phys_footprint_mb() : 0.0;
            string thermal = Application.platform == RuntimePlatform.IPhonePlayer ? (w3d_unity_thermal_state() ?? "unknown") : "unknown";
            string readyStr = readyMs.ToString("F6", CultureInfo.InvariantCulture);
            string memStr = mem.ToString("F6", CultureInfo.InvariantCulture);
            string playerStr = playerClockMs.ToString("F6", CultureInfo.InvariantCulture);
            string json = "{\"status\":\"" + status + "\",\"render_mode\":\"none\",\"thermal_state\":{\"initial\":\"" + thermal + "\",\"final\":\"" + thermal + "\",\"max_observed\":\"" + thermal + "\"},"
                + "\"startup_clock\":{\"source\":\"" + ShellClockSource + "\",\"origin\":\"sysctl(KERN_PROC_PID).kp_proc.p_starttime, CLOCK_REALTIME\",\"end\":\"end of the first player frame\"},"
                + "\"metrics\":{" + (readyMs >= 0.0 ? "\"startup_shell_ready_ms\":" + readyStr + "," : "") + "\"startup_player_clock_ready_ms\":" + playerStr + ",\"phys_footprint_peak_mb\":" + memStr + "}"
                + (readyMs >= 0.0 ? "" : ",\"errors\":[\"process start time unavailable (sysctl KERN_PROC_PID)\"]") + "}";
            string dir = Path.Combine(Application.persistentDataPath, "bench-runs", _runId);
            Directory.CreateDirectory(dir);
            File.WriteAllText(Path.Combine(dir, "measurements.json"), json);
            Console.WriteLine("W3D-PHASE0-DONE " + json);
            Debug.Log("W3D-PHASE0-DONE " + json);
        }
    }
}
