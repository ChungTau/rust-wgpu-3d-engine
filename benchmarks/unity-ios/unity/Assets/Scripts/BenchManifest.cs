using System;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using UnityEngine;

namespace WGPU3DBench
{
    [Serializable]
    public class SceneManifest
    {
        public string schema_version;
        public string scene_id;
        public string scene_version;
        public string density_label;
        public ulong seed;
        public RenderConfig render_config;
        public LightingSpec lighting;
        public TextureSpec[] textures;
        public MaterialSpec[] materials;
        public MeshSpec[] meshes;
        public NodeSpec[] nodes;
        public InstanceGroupSpec[] instances;
        public CameraPathSpec camera_path;
        public Checkpoint[] checkpoints;
        public LODGroupSpec[] lod_config;
        public AssetHashes asset_hashes;
    }

    [Serializable]
    public class RenderConfig
    {
        public bool initialize_renderer;
        public string orientation;
        public float render_scale;
        public int msaa;
        public string color_space;
        public bool hdr;
        public bool dynamic_resolution;
        public int target_fps;
        public float[] clear_color;
        public double duration_s;
        public bool depth_prepass;
        public bool occlusion_culling;
        public bool tiled_lighting;
    }

    [Serializable]
    public class LightingSpec
    {
        public DirectionalLightSpec directional;
        public AmbientLightSpec ambient;
        public LocalLightSpec[] local_lights;
    }

    [Serializable]
    public class DirectionalLightSpec
    {
        public float[] direction;
        public float[] color;
        public float intensity;
    }

    [Serializable]
    public class AmbientLightSpec
    {
        public float[] color;
        public float intensity;
    }

    [Serializable]
    public class LocalLightSpec
    {
        public string id;
        public string kind;
        public float[] position;
        public float[] direction;
        public float[] color;
        public float intensity;
        public float range;
        public float inner_angle_rad;
        public float outer_angle_rad;
    }

    [Serializable]
    public class TextureSpec
    {
        public string id;
        public int width;
        public int height;
        public bool srgb;
        public bool mipmaps;
        public string filter;
        public string address_mode;
        public string binary_file;
        public string sha256;
    }

    [Serializable]
    public class MaterialSpec
    {
        public string id;
        public string shader_model;
        public float[] base_color;
        public string texture_id;
        public string blend;
        public string cull;
        public bool depth_test;
        public bool depth_write;
    }

    [Serializable]
    public class MeshSpec
    {
        public string id;
        public int vertex_count;
        public int index_count;
        public int triangle_count;
        public string usage;
        public string binary_file;
        public string sha256;
    }

    [Serializable]
    public class NodeSpec
    {
        public string id;
        public string mesh_id;
        public string material_id;
        public float[] transform_cols;
        public float[] tint;
        public bool visible;
        public string instance_group_id;
        public string lod_group_id;
    }

    [Serializable]
    public class InstanceGroupSpec
    {
        public string id;
        public int count;
        public bool dynamic;
        public double update_fraction;
        public string binary_file;
        public string sha256;
    }

    [Serializable]
    public class Keyframe
    {
        public double t;
        public float[] eye;
        public float[] target;
        public float[] up;
    }

    [Serializable]
    public class CameraPathSpec
    {
        public float fov_y_deg;
        public float near;
        public float far;
        public double loop_duration_s;
        public Keyframe[] keyframes;
    }

    [Serializable]
    public class Checkpoint
    {
        public string id;
        public string label;
        public double t;
        public float[] eye;
        public float[] target;
        public float[] up;
    }

    [Serializable]
    public class LODLevelSpec
    {
        public string mesh_id;
        public float distance;
    }

    [Serializable]
    public class LODGroupSpec
    {
        public string id;
        public float hysteresis;
        public float cull_distance;
        public LODLevelSpec[] levels;
    }

    [Serializable]
    public class AssetHashes
    {
        public string manifest_content_sha256;
    }

    public static class BenchManifestLoader
    {
        public static string SceneDir(string scene, string density)
        {
            return Path.Combine(Application.streamingAssetsPath, "Generated", $"{scene}_{density}");
        }

        public static SceneManifest Load(string dir)
        {
            string json = File.ReadAllText(Path.Combine(dir, "manifest.json"), Encoding.UTF8);
            return JsonUtility.FromJson<SceneManifest>(json);
        }

        public static byte[] ReadVerifiedBinary(string dir, string relFile, string expectedSha256)
        {
            byte[] data = File.ReadAllBytes(Path.Combine(dir, relFile));
            using (var sha = SHA256.Create())
            {
                byte[] hash = sha.ComputeHash(data);
                var sb = new StringBuilder(64);
                for (int i = 0; i < hash.Length; i++) sb.Append(hash[i].ToString("x2"));
                string actual = sb.ToString();
                if (!string.Equals(actual, expectedSha256, StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidDataException($"SHA-256 mismatch for {relFile}: {actual} != {expectedSha256}");
                }
            }
            return data;
        }

        public static Mesh DecodeMesh(byte[] data, string name)
        {
            if (data.Length < 32) throw new InvalidDataException("Mesh binary too short");
            uint kind = BitConverter.ToUInt32(data, 8);
            if (kind != 1) throw new InvalidDataException($"Expected mesh kind 1, got {kind}");
            int vcount = (int)BitConverter.ToUInt32(data, 16);
            int icount = (int)BitConverter.ToUInt32(data, 20);
            int stride = (int)BitConverter.ToUInt32(data, 24);
            if (stride != 48 || data.Length != 32 + vcount * 48 + icount * 4)
                throw new InvalidDataException("Mesh binary size mismatch");

            var vertices = new Vector3[vcount];
            var normals = new Vector3[vcount];
            var uvs = new Vector2[vcount];
            var colors = new Color[vcount];

            int off = 32;
            for (int i = 0; i < vcount; i++)
            {
                float px = BitConverter.ToSingle(data, off + 0);
                float py = BitConverter.ToSingle(data, off + 4);
                float pz = BitConverter.ToSingle(data, off + 8);
                float nx = BitConverter.ToSingle(data, off + 12);
                float ny = BitConverter.ToSingle(data, off + 16);
                float nz = BitConverter.ToSingle(data, off + 20);
                float u = BitConverter.ToSingle(data, off + 24);
                float v = BitConverter.ToSingle(data, off + 28);
                float r = BitConverter.ToSingle(data, off + 32);
                float g = BitConverter.ToSingle(data, off + 36);
                float b = BitConverter.ToSingle(data, off + 40);
                float a = BitConverter.ToSingle(data, off + 44);
                vertices[i] = CoordConvert.RhToLhPoint(px, py, pz);
                normals[i] = CoordConvert.RhToLhNormal(nx, ny, nz);
                uvs[i] = CoordConvert.RhToLhUV(u, v);
                colors[i] = new Color(r, g, b, a);
                off += 48;
            }

            // Flip CCW -> CW winding for Unity left-handed coordinates
            int[] indices = new int[icount];
            for (int i = 0; i < icount; i += 3)
            {
                int i0 = (int)BitConverter.ToUInt32(data, off + i * 4);
                int i1 = (int)BitConverter.ToUInt32(data, off + (i + 1) * 4);
                int i2 = (int)BitConverter.ToUInt32(data, off + (i + 2) * 4);
                indices[i] = i0;
                indices[i + 1] = i2;
                indices[i + 2] = i1;
            }

            var mesh = new Mesh { name = name };
            if (vcount > 65535) mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;
            mesh.SetVertices(vertices);
            mesh.SetNormals(normals);
            mesh.SetUVs(0, uvs);
            mesh.SetColors(colors);
            mesh.SetTriangles(indices, 0);
            mesh.RecalculateBounds();
            return mesh;
        }

        public static Texture2D DecodeTexture(byte[] data, TextureSpec spec)
        {
            int width = (int)BitConverter.ToUInt32(data, 16);
            int height = (int)BitConverter.ToUInt32(data, 20);
            int byteCount = (int)BitConverter.ToUInt32(data, 28);
            // Flip rows top-down -> bottom-up for Unity Texture2D
            byte[] flipped = new byte[byteCount];
            int rowBytes = width * 4;
            for (int y = 0; y < height; y++)
            {
                Buffer.BlockCopy(data, 32 + y * rowBytes, flipped, (height - 1 - y) * rowBytes, rowBytes);
            }
            var tex = new Texture2D(width, height, TextureFormat.RGBA32, spec.mipmaps, !spec.srgb);
            tex.filterMode = spec.filter == "nearest" ? FilterMode.Point : FilterMode.Bilinear;
            tex.wrapMode = spec.address_mode == "clamp" ? TextureWrapMode.Clamp : (spec.address_mode == "mirror" ? TextureWrapMode.Mirror : TextureWrapMode.Repeat);
            tex.SetPixelData(flipped, 0);
            tex.Apply(spec.mipmaps, makeNoLongerReadable: true);
            return tex;
        }

        public static (Matrix4x4[] matrices, Vector4[] tints) DecodeInstances(byte[] data)
        {
            int count = (int)BitConverter.ToUInt32(data, 16);
            var matrices = new Matrix4x4[count];
            var tints = new Vector4[count];
            float[] tmp = new float[16];
            int off = 32;
            for (int i = 0; i < count; i++)
            {
                for (int k = 0; k < 16; k++) tmp[k] = BitConverter.ToSingle(data, off + k * 4);
                matrices[i] = CoordConvert.RhToLhMatrix(tmp, 0);
                tints[i] = new Vector4(
                    BitConverter.ToSingle(data, off + 64),
                    BitConverter.ToSingle(data, off + 68),
                    BitConverter.ToSingle(data, off + 72),
                    BitConverter.ToSingle(data, off + 76)
                );
                off += 80;
            }
            return (matrices, tints);
        }
    }
}
