//! Geometry Nodes' legacy auto-smooth conversion. Match the connected
//! fields rather than a translated node group name or a modifier label.
use super::{Blend, Mesh, geometry, stack_geometry};
use anyhow::{Result, ensure};
use ba_data_abi::blend::material::{Node, NodeTree};
use glam::Vec3;

pub(super) fn decode(file: &Blend<'_>, old: u64) -> Option<f32> {
    let modifier = file.get(old)?;
    let group = modifier.follow("node_group")?;
    if group.ty() != "bNodeTree" || group.ptr("adt") != 0 {
        return None;
    }
    let tree = NodeTree::from_value(group);
    if tree.nodes.len() != 10
        || tree.links.len() != 9
        || tree.links.iter().any(|l| l.muted)
        || tree.nodes.iter().any(|n| n.flag & 512 != 0)
    {
        return None;
    }
    let source = |dest: &Node, input: &str, kind: &str, output: &str| {
        let socket = dest.inputs.iter().find(|s| s.identifier == input)?.old;
        let l = tree
            .links
            .iter()
            .find(|l| l.to_node == dest.old && l.to_socket == socket)?;
        tree.nodes.iter().find(|n| {
            n.old == l.from_node
                && n.idname == kind
                && n.outputs
                    .iter()
                    .any(|s| s.identifier == output && s.old == l.from_socket)
        })
    };
    let output = tree.node_by_idname("NodeGroupOutput")?;
    let face = source(output, "Socket_0", "GeometryNodeSetShadeSmooth", "Geometry")?;
    let edge = source(face, "Geometry", "GeometryNodeSetShadeSmooth", "Geometry")?;
    source(edge, "Geometry", "NodeGroupInput", "Socket_1")?;
    source(edge, "Selection", "GeometryNodeInputEdgeSmooth", "Smooth")?;
    let and = source(edge, "Shade Smooth", "FunctionNodeBooleanMath", "Boolean")?;
    source(and, "Boolean_001", "GeometryNodeInputShadeSmooth", "Smooth")?;
    let cmp = source(and, "Boolean", "FunctionNodeCompare", "Result")?;
    source(cmp, "A", "GeometryNodeInputMeshEdgeAngle", "Unsigned Angle")?;
    source(cmp, "B", "NodeGroupInput", "Socket_2")?;
    let storage = file.get(cmp.old)?.follow("storage")?;
    if storage.ty() != "NodeFunctionCompare"
        || storage.int("operation") != 1
        || storage.int("data_type") != 0
        || file.get(and.old)?.int("custom1") != 0
        || file.get(face.old)?.int("custom1") != 2
        || file.get(edge.old)?.int("custom1") != 1
        || !face.input("Selection")?.bool_value()
        || !face.input("Shade Smooth")?.bool_value()
    {
        return None;
    }
    let mut angle = None;
    for property in modifier
        .field("settings")?
        .follow("properties")?
        .list("data.group")
    {
        match property.string("name") {
            "Socket_2" if property.int("type") == 2 => angle = Some(property.float("data.val")),
            "Socket_2_use_attribute" if property.int("data.val") != 0 => return None,
            _ => {}
        }
    }
    angle.filter(|a| (0.0..=std::f32::consts::PI).contains(a))
}

pub(super) fn apply(mesh: &mut Mesh, angle: f32) -> Result<()> {
    stack_geometry::edges(mesh)?;
    ensure!(
        mesh.sharp_edge.is_empty() || mesh.sharp_edge.len() == mesh.edges.len(),
        "invalid sharp edge domain"
    );
    mesh.sharp_edge.resize(mesh.edges.len(), false);
    let normals = geometry::face_normals(mesh, 1);
    let threshold = angle.cos();
    let mut first = vec![usize::MAX; mesh.edges.len()];
    for (i, pair) in mesh.face_offsets.windows(2).enumerate() {
        for &edge in &mesh.corner_edges[pair[0] as usize..pair[1] as usize] {
            let e = edge as usize;
            ensure!(e < first.len(), "invalid smooth edge");
            if mesh.sharp_face.get(i).copied().unwrap_or(false) {
                mesh.sharp_edge[e] = true;
            }
            let previous = std::mem::replace(&mut first[e], i);
            if previous != usize::MAX
                && Vec3::from(normals[previous]).dot(Vec3::from(normals[i])) < threshold
            {
                mesh.sharp_edge[e] = true;
            }
        }
    }
    mesh.sharp_face.clear();
    mesh.normals.clear();
    Ok(())
}
