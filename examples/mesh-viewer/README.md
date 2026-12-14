# mesh-viewer

An orbit / pan / zoom camera (`engine_core::OrbitController`) around
procedural meshes standing on a ground plane, rendered in
`RenderMode::OnDemand`: frames are produced only on input or resize.

| Input | Action |
|---|---|
| `1`–`5` | sphere, torus, cylinder, cube, plane |
| `0` | the model given with `--model` |
| `F` | frame the bounds (`OrbitController::frame_aabb`; exact bounds of the placed meshes from `MeshData::bounds_transformed`) |
| `O` | toggle perspective / orthographic |
| left-drag / right-drag (shift + drag) / scroll | orbit / pan / zoom |

```sh
cargo run -p engine-examples --bin mesh-viewer
cargo run -p engine-examples --bin mesh-viewer -- --frames 120
# glTF 2.0 (.glb or embedded .gltf), behind the crate feature `gltf`:
cargo run -p engine-examples --features gltf --bin mesh-viewer -- --model path/to/model.glb
```

Without `--model` the example needs no files at all.

![mesh viewer](../../docs/images/mesh-viewer.png)
