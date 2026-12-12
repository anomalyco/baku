//! Read non-mesh Geometry Nodes components through Blender's own evaluation.
//! Depsgraph.object_instances is iterator-only: its pointers die at the
//! next iteration. Instead route the component into a temporary mesh on an
//! object copy. No modifier or node tree on the source object is edited.
use super::{Doc, R, Result, attach, mesh, rna::Arg, with_mesh};
use serde_json::json;

pub(super) fn gather(doc: &mut Doc, source: R, node: usize) -> Result<()> {
    let data = R::data()?;
    let objects = data.ptr("objects")?;
    let groups = data.ptr("node_groups")?;
    let copy = source.call("copy", &[])?;
    let mut temporary = Vec::new();
    let result = (|| {
        R::context()?
            .ptr("scene")?
            .ptr("collection")?
            .ptr("objects")?
            .exec("link", &[Arg::Ptr(copy)])?;
        let modifier = copy
            .ptr("modifiers")?
            .make("new", &[Arg::Str("Extract Component"), Arg::Str("NODES")])?;
        for points in [true, false] {
            if points && !doc.opt("export_pointclouds", true) {
                continue;
            }
            let group = groups.make(
                "new",
                &[Arg::Str("Extract Component"), Arg::Str("GeometryNodeTree")],
            )?;
            temporary.push(group);
            configure(group, points)?;
            modifier.set_ptr("node_group", Some(group))?;
            with_mesh(copy, &[], true, |evaluated| {
                if evaluated.ptr("vertices")?.len()? == 0 {
                    return Ok(());
                }
                if points {
                    if let Some(id) = mesh::pointcloud(doc, evaluated)? {
                        doc.root["meshes"][id]["name"] = json!("PointCloud");
                        let child = doc.push("nodes", json!({"name":"GN Instance","mesh":id}));
                        attach(doc, Some(node), child);
                    }
                } else if let Some(id) = mesh::write(doc, copy, evaluated, None, &[])? {
                    let primitives = std::mem::take(
                        doc.root["meshes"][id]["primitives"].as_array_mut().unwrap(),
                    );
                    for (i, primitive) in primitives.into_iter().enumerate() {
                        let item =
                            json!({"name":evaluated.string("name")?,"primitives":[primitive]});
                        let index = if i == 0 {
                            doc.root["meshes"][id] = item;
                            id
                        } else {
                            doc.push("meshes", item)
                        };
                        let child = doc.push("nodes", json!({"name":"GN Instance","mesh":index}));
                        attach(doc, Some(node), child);
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    })();
    let mut cleanup = objects.exec("remove", &[Arg::Ptr(copy), Arg::Bool(true)]);
    for group in temporary {
        cleanup = cleanup.and(groups.exec("remove", &[Arg::Ptr(group), Arg::Bool(true)]));
    }
    cleanup.and(result)
}

fn configure(group: R, points: bool) -> Result<()> {
    let interface = group.ptr("interface")?;
    for direction in ["INPUT", "OUTPUT"] {
        interface.make(
            "new_socket",
            &[
                Arg::Str("Geometry"),
                Arg::Skip,
                Arg::Str(direction),
                Arg::Str("NodeSocketGeometry"),
            ],
        )?;
    }
    let nodes = group.ptr("nodes")?;
    let node = |kind: &str| nodes.make("new", &[Arg::Str(kind)]);
    let links = group.ptr("links")?;
    let link = |src: R, output: usize, dst: R, input: usize| {
        links.exec(
            "new",
            &[
                Arg::Ptr(dst.ptr("inputs")?.at(input)?),
                Arg::Ptr(src.ptr("outputs")?.at(output)?),
            ],
        )
    };
    let input = node("NodeGroupInput")?;
    let output = node("NodeGroupOutput")?;
    let separate = node("GeometryNodeSeparateComponents")?;
    link(input, 0, separate, 0)?;
    if points {
        let store = node("GeometryNodeStoreNamedAttribute")?;
        store.write("data_type", Arg::Str("FLOAT"))?;
        store
            .ptr("inputs")?
            .at(2)?
            .write("default_value", Arg::Str("baku_point_radius"))?;
        link(separate, 3, store, 0)?;
        link(node("GeometryNodeInputRadius")?, 0, store, 3)?;
        let vertices = node("GeometryNodePointsToVertices")?;
        link(store, 0, vertices, 0)?;
        link(vertices, 0, output, 0)
    } else {
        let realize = node("GeometryNodeRealizeInstances")?;
        link(separate, 5, realize, 0)?;
        link(realize, 0, output, 0)
    }
}
