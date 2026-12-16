using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace WGPU3DBench
{
    public sealed class InstancedBatch
    {
        public Mesh Mesh;
        public Material Material;
        public Matrix4x4[] Matrices;
        public Matrix4x4[] BaseMatrices;
        public MaterialPropertyBlock PropertyBlock;
        public bool Dynamic;
        public int UpdateCount;
    }

    public sealed class BenchSceneLoader
    {
        public readonly List<InstancedBatch> InstancedBatches = new List<InstancedBatch>();
        private readonly List<GameObject> _createdObjects = new List<GameObject>();

        public void Build(SceneManifest manifest, string assetDir, Camera cam)
        {
            var rc = manifest.render_config;
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(rc.clear_color[0], rc.clear_color[1], rc.clear_color[2], rc.clear_color[3]).gamma;
            cam.fieldOfView = manifest.camera_path.fov_y_deg;
            cam.nearClipPlane = manifest.camera_path.near;
            cam.farClipPlane = manifest.camera_path.far;
            cam.allowHDR = rc.hdr;
            cam.allowDynamicResolution = false;

            // Shader globals matching shaders/standard.wgsl directional + ambient terms
            var dirSpec = manifest.lighting.directional;
            var ambSpec = manifest.lighting.ambient;
            Vector3 dirTowardLight = -CoordConvert.RhToLhNormal(dirSpec.direction[0], dirSpec.direction[1], dirSpec.direction[2]).normalized;
            Shader.SetGlobalVector("_BenchDirLightDir", new Vector4(dirTowardLight.x, dirTowardLight.y, dirTowardLight.z, 0f));
            Shader.SetGlobalVector("_BenchDirLightColor", new Vector4(
                dirSpec.color[0] * dirSpec.intensity,
                dirSpec.color[1] * dirSpec.intensity,
                dirSpec.color[2] * dirSpec.intensity,
                1f));
            Shader.SetGlobalVector("_BenchAmbientColor", new Vector4(
                ambSpec.color[0] * ambSpec.intensity,
                ambSpec.color[1] * ambSpec.intensity,
                ambSpec.color[2] * ambSpec.intensity,
                1f));

            // Local lights
            foreach (var l in manifest.lighting.local_lights)
            {
                var lgo = new GameObject($"LocalLight_{l.id}");
                _createdObjects.Add(lgo);
                lgo.transform.position = CoordConvert.RhToLhPoint(l.position[0], l.position[1], l.position[2]);
                var light = lgo.AddComponent<Light>();
                light.type = l.kind == "spot" ? LightType.Spot : LightType.Point;
                light.color = new Color(l.color[0], l.color[1], l.color[2], 1f);
                light.intensity = l.intensity;
                light.range = l.range;
                light.shadows = LightShadows.None;
                if (l.kind == "spot" && l.direction != null && l.direction.Length >= 3)
                {
                    light.transform.forward = CoordConvert.RhToLhNormal(l.direction[0], l.direction[1], l.direction[2]).normalized;
                    light.innerSpotAngle = l.inner_angle_rad * Mathf.Rad2Deg * 2f;
                    light.spotAngle = l.outer_angle_rad * Mathf.Rad2Deg * 2f;
                }
            }

            // Textures
            var textures = new Dictionary<string, Texture2D>();
            foreach (var t in manifest.textures)
            {
                byte[] bin = BenchManifestLoader.ReadVerifiedBinary(assetDir, t.binary_file, t.sha256);
                textures[t.id] = BenchManifestLoader.DecodeTexture(bin, t);
            }

            // Materials
            Shader unlitShader = Shader.Find("WGPU3DBench/Unlit");
            Shader lambertShader = Shader.Find("WGPU3DBench/Lambert");
            var materials = new Dictionary<string, Material>();
            foreach (var ms in manifest.materials)
            {
                Shader sh = ms.shader_model == "unlit" ? unlitShader : lambertShader;
                var mat = new Material(sh) { name = ms.id, enableInstancing = true };
                mat.SetVector("_BaseColor", new Vector4(ms.base_color[0], ms.base_color[1], ms.base_color[2], ms.base_color[3]));
                if (!string.IsNullOrEmpty(ms.texture_id) && textures.TryGetValue(ms.texture_id, out var tex))
                    mat.SetTexture("_BaseMap", tex);
                if (ms.blend == "alpha")
                {
                    mat.SetFloat("_SrcBlend", (float)BlendMode.SrcAlpha);
                    mat.SetFloat("_DstBlend", (float)BlendMode.OneMinusSrcAlpha);
                    mat.SetFloat("_ZWrite", 0f);
                    mat.renderQueue = (int)RenderQueue.Transparent;
                }
                else
                {
                    mat.SetFloat("_SrcBlend", (float)BlendMode.One);
                    mat.SetFloat("_DstBlend", (float)BlendMode.Zero);
                    mat.SetFloat("_ZWrite", ms.depth_write ? 1f : 0f);
                }
                mat.SetFloat("_Cull", ms.cull == "none" ? (float)CullMode.Off : (ms.cull == "front" ? (float)CullMode.Front : (float)CullMode.Back));
                materials[ms.id] = mat;
            }

            // Meshes
            var meshes = new Dictionary<string, Mesh>();
            foreach (var mspec in manifest.meshes)
            {
                byte[] bin = BenchManifestLoader.ReadVerifiedBinary(assetDir, mspec.binary_file, mspec.sha256);
                meshes[mspec.id] = BenchManifestLoader.DecodeMesh(bin, mspec.id);
            }

            // Instances
            var instanceData = new Dictionary<string, (Matrix4x4[] matrices, Vector4[] tints, bool dynamic, double frac)>();
            foreach (var ig in manifest.instances)
            {
                byte[] bin = BenchManifestLoader.ReadVerifiedBinary(assetDir, ig.binary_file, ig.sha256);
                var decoded = BenchManifestLoader.DecodeInstances(bin);
                instanceData[ig.id] = (decoded.matrices, decoded.tints, ig.dynamic, ig.update_fraction);
            }

            // Nodes
            foreach (var ns in manifest.nodes)
            {
                if (!ns.visible) continue;
                if (!meshes.TryGetValue(ns.mesh_id, out var mesh) || !materials.TryGetValue(ns.material_id, out var mat)) continue;

                if (!string.IsNullOrEmpty(ns.instance_group_id) && instanceData.TryGetValue(ns.instance_group_id, out var ig))
                {
                    // Chunk into <= 1023 instances per Graphics.RenderMeshInstanced batch (Unity Metal instancing batch limit)
                    const int maxBatch = 1023;
                    int total = ig.matrices.Length;
                    int updateTotal = ig.dynamic && ig.frac > 0.0 ? Mathf.Max(1, Mathf.RoundToInt((float)(total * ig.frac))) : 0;
                    for (int start = 0; start < total; start += maxBatch)
                    {
                        int count = Mathf.Min(maxBatch, total - start);
                        var subMats = new Matrix4x4[count];
                        var subBase = new Matrix4x4[count];
                        var subTints = new Vector4[count];
                        System.Array.Copy(ig.matrices, start, subMats, 0, count);
                        System.Array.Copy(ig.matrices, start, subBase, 0, count);
                        System.Array.Copy(ig.tints, start, subTints, 0, count);
                        var mpb = new MaterialPropertyBlock();
                        mpb.SetVectorArray("_InstanceTint", subTints);
                        int batchUpdateCount = Mathf.Clamp(updateTotal - start, 0, count);
                        InstancedBatches.Add(new InstancedBatch
                        {
                            Mesh = mesh,
                            Material = mat,
                            Matrices = subMats,
                            BaseMatrices = subBase,
                            PropertyBlock = mpb,
                            Dynamic = ig.dynamic,
                            UpdateCount = batchUpdateCount,
                        });
                    }
                }
                else
                {
                    var go = new GameObject(ns.id);
                    _createdObjects.Add(go);
                    Matrix4x4 mtx = CoordConvert.RhToLhMatrix(ns.transform_cols, 0);
                    go.transform.position = mtx.GetColumn(3);
                    go.transform.rotation = mtx.rotation;
                    go.transform.localScale = mtx.lossyScale;
                    var mf = go.AddComponent<MeshFilter>();
                    mf.sharedMesh = mesh;
                    var mr = go.AddComponent<MeshRenderer>();
                    mr.sharedMaterial = mat;
                    var mpb = new MaterialPropertyBlock();
                    mpb.SetVector("_InstanceTint", new Vector4(ns.tint[0], ns.tint[1], ns.tint[2], ns.tint[3]));
                    mr.SetPropertyBlock(mpb);
                }
            }

            CameraReplay.ApplyToCamera(cam, manifest.camera_path, 0.0);
        }

        public void UpdateAndRender(double elapsedSeconds)
        {
            float phase = (float)elapsedSeconds;
            for (int b = 0; b < InstancedBatches.Count; b++)
            {
                var batch = InstancedBatches[b];
                if (batch.Dynamic && batch.UpdateCount > 0)
                {
                    for (int i = 0; i < batch.UpdateCount; i++)
                    {
                        Matrix4x4 m = batch.BaseMatrices[i];
                        m.m13 += 0.25f * Mathf.Sin(phase * 2.5f + i * 0.1f);
                        batch.Matrices[i] = m;
                    }
                }
                var rp = new RenderParams(batch.Material)
                {
                    matProps = batch.PropertyBlock,
                    worldBounds = new Bounds(Vector3.zero, Vector3.one * 100000f),
                };
                Graphics.RenderMeshInstanced(rp, batch.Mesh, 0, batch.Matrices, batch.Matrices.Length);
            }
        }
    }
}
