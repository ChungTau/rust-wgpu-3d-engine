use std::fs::File;
use std::io::Write;
use std::sync::Arc;

use engine_render::streaming::{
    geometry::{CityOptions, CityPlan},
    manifest::{AssetKey, Geometry, Limits, Material},
};
use engine_render::{Material as SceneMaterial, Node, Scene};

use crate::{
    contract::{Audit, Fault, Outcome},
    fail,
    publish::Pending,
    report::Report,
    reserve,
};

pub(super) fn publish(
    pending: &Pending,
    geometry: &Geometry,
    materials: &[Material],
    key: AssetKey,
    limits: Limits,
    work: u64,
    report: &mut Report,
) -> Outcome<()> {
    let mut scene = Scene::new();
    let mut meshes = reserve(geometry.meshes().len())?;
    for mesh in geometry.meshes() {
        meshes.push(
            scene
                .add_shared_mesh(Arc::clone(mesh))
                .map_err(|error| fail(Fault::Source, error))?,
        );
    }
    let mut bindings = reserve(materials.len())?;
    for material in materials {
        bindings.push(
            scene
                .add_material(SceneMaterial::from_desc(&material.factors, None))
                .map_err(|error| fail(Fault::Source, error))?,
        );
    }
    let default = scene
        .add_material(SceneMaterial::from_desc(
            &engine_core::MaterialDesc::default(),
            None,
        ))
        .map_err(|error| fail(Fault::Source, error))?;
    for row in geometry.primitives() {
        let material = row.material.map_or(default, |id| bindings[id as usize]);
        scene
            .add_node(Node::new(meshes[row.mesh as usize], material).with_transform(row.transform));
    }
    let mut options = CityOptions::default();
    options.max_bytes = options.max_bytes.min(work / 3);
    let plan = CityPlan::compile(key, &scene, options).map_err(city_error)?;
    let sidecar = plan.encode(limits).map_err(city_error)?;
    let mut output = File::options()
        .write(true)
        .create_new(true)
        .open(pending.path().join("city.w3dcity"))
        .map_err(|error| fail(Fault::Io, error))?;
    output
        .write_all(&sidecar)
        .and_then(|()| output.sync_all())
        .map_err(|error| fail(Fault::Io, error))?;
    let fine: usize = plan
        .groups()
        .iter()
        .map(|group| group.fine().triangle_count())
        .sum();
    let proxy: usize = plan
        .groups()
        .iter()
        .map(|group| group.proxy().triangle_count())
        .sum();
    report.record(
        "city_geometry",
        &[
            ("groups", &plan.groups().len().to_string()),
            ("fine_triangles", &fine.to_string()),
            ("proxy_triangles", &proxy.to_string()),
            ("sidecar_bytes", &sidecar.len().to_string()),
        ],
    )
}

fn city_error(error: engine_render::streaming::manifest::Error) -> crate::contract::Failure {
    use engine_render::streaming::manifest::Error;
    fail(
        match error {
            Error::Limit(_) | Error::Allocation => Fault::Limit,
            _ => Fault::Source,
        },
        error,
    )
}
