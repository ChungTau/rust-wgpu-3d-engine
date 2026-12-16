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
            double readyMs = Time.realtimeSinceStartupAsDouble * 1000.0;
            double mem = Application.platform == RuntimePlatform.IPhonePlayer ? w3d_unity_phys_footprint_mb() : 0.0;
            string thermal = Application.platform == RuntimePlatform.IPhonePlayer ? (w3d_unity_thermal_state() ?? "unknown") : "unknown";
            string readyStr = readyMs.ToString("F6", CultureInfo.InvariantCulture);
            string memStr = mem.ToString("F6", CultureInfo.InvariantCulture);
            string json = "{\"status\":\"PASS\",\"render_mode\":\"none\",\"thermal_state\":{\"initial\":\"" + thermal + "\",\"final\":\"" + thermal + "\",\"max_observed\":\"" + thermal + "\"},\"metrics\":{\"startup_shell_ready_ms\":" + readyStr + ",\"phys_footprint_peak_mb\":" + memStr + "}}";
            string dir = Path.Combine(Application.persistentDataPath, "bench-runs", _runId);
            Directory.CreateDirectory(dir);
            File.WriteAllText(Path.Combine(dir, "measurements.json"), json);
            Console.WriteLine("W3D-PHASE0-DONE " + json);
            Debug.Log("W3D-PHASE0-DONE " + json);
        }
    }
}
