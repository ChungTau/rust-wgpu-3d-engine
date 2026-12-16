using UnityEngine;

namespace WGPU3DBench
{
    public static class CameraReplay
    {
        public static float Smoothstep(double t)
        {
            double c = System.Math.Min(1.0, System.Math.Max(0.0, t));
            return (float)(c * c * (3.0 - 2.0 * c));
        }

        public static void ApplyToCamera(Camera cam, CameraPathSpec path, double elapsedSeconds)
        {
            var kfs = path.keyframes;
            if (kfs == null || kfs.Length == 0) return;

            Vector3 eye, target, up;
            if (kfs.Length == 1 || path.loop_duration_s <= 0.0)
            {
                eye = CoordConvert.RhToLhPoint(kfs[0].eye[0], kfs[0].eye[1], kfs[0].eye[2]);
                target = CoordConvert.RhToLhPoint(kfs[0].target[0], kfs[0].target[1], kfs[0].target[2]);
                up = CoordConvert.RhToLhNormal(kfs[0].up[0], kfs[0].up[1], kfs[0].up[2]);
            }
            else
            {
                double t = System.Math.Max(0.0, elapsedSeconds) % path.loop_duration_s;
                eye = CoordConvert.RhToLhPoint(kfs[kfs.Length - 1].eye[0], kfs[kfs.Length - 1].eye[1], kfs[kfs.Length - 1].eye[2]);
                target = CoordConvert.RhToLhPoint(kfs[kfs.Length - 1].target[0], kfs[kfs.Length - 1].target[1], kfs[kfs.Length - 1].target[2]);
                up = CoordConvert.RhToLhNormal(kfs[kfs.Length - 1].up[0], kfs[kfs.Length - 1].up[1], kfs[kfs.Length - 1].up[2]);

                for (int i = 0; i < kfs.Length - 1; i++)
                {
                    var a = kfs[i];
                    var b = kfs[i + 1];
                    if (a.t <= t && t <= b.t)
                    {
                        double span = b.t - a.t;
                        float alpha = span > 1e-9 ? Smoothstep((t - a.t) / span) : 0.0f;
                        eye = Vector3.Lerp(
                            CoordConvert.RhToLhPoint(a.eye[0], a.eye[1], a.eye[2]),
                            CoordConvert.RhToLhPoint(b.eye[0], b.eye[1], b.eye[2]),
                            alpha);
                        target = Vector3.Lerp(
                            CoordConvert.RhToLhPoint(a.target[0], a.target[1], a.target[2]),
                            CoordConvert.RhToLhPoint(b.target[0], b.target[1], b.target[2]),
                            alpha);
                        up = Vector3.Lerp(
                            CoordConvert.RhToLhNormal(a.up[0], a.up[1], a.up[2]),
                            CoordConvert.RhToLhNormal(b.up[0], b.up[1], b.up[2]),
                            alpha).normalized;
                        break;
                    }
                }
            }

            cam.transform.position = eye;
            cam.transform.LookAt(target, up);
        }

        public static void ApplyCheckpoint(Camera cam, Checkpoint cp)
        {
            Vector3 eye = CoordConvert.RhToLhPoint(cp.eye[0], cp.eye[1], cp.eye[2]);
            Vector3 target = CoordConvert.RhToLhPoint(cp.target[0], cp.target[1], cp.target[2]);
            Vector3 up = CoordConvert.RhToLhNormal(cp.up[0], cp.up[1], cp.up[2]);
            cam.transform.position = eye;
            cam.transform.LookAt(target, up);
        }
    }
}
