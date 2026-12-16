using UnityEngine;

namespace WGPU3DBench
{
    /// <summary>
    /// Converts canonical right-handed engine coordinates (+Y up, -Z forward, CCW, top-left UV)
    /// into Unity left-handed coordinates (+Y up, +Z forward, CW, bottom-left UV).
    /// </summary>
    public static class CoordConvert
    {
        public static Vector3 RhToLhPoint(float x, float y, float z) => new Vector3(x, y, -z);

        public static Vector3 RhToLhNormal(float x, float y, float z) => new Vector3(x, y, -z);

        public static Vector2 RhToLhUV(float u, float v) => new Vector2(u, 1.0f - v);

        /// <summary>
        /// Converts column-major 4x4 RH matrix M to LH via S * M * S where S = diag(1, 1, -1, 1).
        /// </summary>
        public static Matrix4x4 RhToLhMatrix(float[] cols, int offset = 0)
        {
            Matrix4x4 m = new Matrix4x4();
            // Column-major input: cols[col * 4 + row]
            m.m00 = cols[offset + 0];  m.m10 = cols[offset + 1];  m.m20 = -cols[offset + 2];  m.m30 = cols[offset + 3];
            m.m01 = cols[offset + 4];  m.m11 = cols[offset + 5];  m.m21 = -cols[offset + 6];  m.m31 = cols[offset + 7];
            m.m02 = -cols[offset + 8]; m.m12 = -cols[offset + 9]; m.m22 = cols[offset + 10];  m.m32 = -cols[offset + 11];
            m.m03 = cols[offset + 12]; m.m13 = cols[offset + 13]; m.m23 = -cols[offset + 14]; m.m33 = cols[offset + 15];
            return m;
        }
    }
}
