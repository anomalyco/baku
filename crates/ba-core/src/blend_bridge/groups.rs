//! Inline group *instances*, not datablocks. Socket addresses are local to
//! their owning node, so only node IDs need remapping. Keep original BHead
//! addresses for reading node-specific SDNA storage after inlining.
use ba_blend::{
    Blend,
    material::{Link, NodeTree, Socket, SocketValue},
};
use std::collections::HashMap;

pub(super) struct Flat {
    pub tree: NodeTree,
    pub original: HashMap<u64, u64>,
}

const MAX_NODES: usize = 4096;
const MAX_LINKS: usize = 16384;

pub(super) fn flatten(file: &Blend<'_>, tree: &NodeTree) -> Option<Flat> {
    if tree.nodes.len() > MAX_NODES
        || tree.links.len() > MAX_LINKS
        || !tree.nodes.iter().any(|n| n.idname == "ShaderNodeGroup")
    {
        return None;
    }
    let mut flat = Flat {
        tree: tree.clone(),
        original: HashMap::new(),
    };
    let mut next = tree.nodes.iter().map(|n| n.old).max()?;
    // Recursive and mutually recursive references exhaust this bound.
    for _ in 0..64 {
        let Some(index) = flat
            .tree
            .nodes
            .iter()
            .position(|n| n.idname == "ShaderNodeGroup" && n.flag & (1 << 9) == 0)
        else {
            return Some(flat);
        };
        inline(file, &mut flat, index, &mut next)?;
    }
    None
}

enum Source {
    Link(u64, u64),
    Default(SocketValue),
}

fn port<'a>(sockets: &'a [Socket], identifier: &str) -> Option<&'a Socket> {
    sockets.iter().find(|s| s.identifier == identifier)
}

fn inline(file: &Blend<'_>, flat: &mut Flat, index: usize, next: &mut u64) -> Option<()> {
    let tree = &mut flat.tree;
    let group = tree.nodes.remove(index);
    let inner = NodeTree::from_value(file.get(group.id).filter(|v| v.ty() == "bNodeTree")?);
    if tree.nodes.len() + inner.nodes.len() > MAX_NODES
        || tree.links.len() + inner.links.len() > MAX_LINKS
    {
        return None;
    }
    let output = inner
        .nodes
        .iter()
        .filter(|n| n.idname == "NodeGroupOutput")
        .max_by_key(|n| n.flag & 0x40)?;
    let mut remap = HashMap::new();
    for node in &inner.nodes {
        if !matches!(node.idname.as_str(), "NodeGroupInput" | "NodeGroupOutput") {
            *next = next.checked_add(1)?;
            remap.insert(node.old, *next);
            flat.original.insert(*next, node.old);
        }
    }
    let mut into = HashMap::new();
    let mut outgoing = Vec::new();
    tree.links.retain(|l| {
        if l.muted {
            return false;
        }
        if l.to_node == group.old {
            into.insert(l.to_socket, (l.from_node, l.from_socket));
            false
        } else if l.from_node == group.old {
            outgoing.push(l.clone());
            false
        } else {
            true
        }
    });
    let source = |l: &Link| -> Option<Source> {
        if let Some(&id) = remap.get(&l.from_node) {
            return Some(Source::Link(id, l.from_socket));
        }
        let node = inner
            .nodes
            .iter()
            .find(|n| n.old == l.from_node && n.idname == "NodeGroupInput")?;
        let socket = node.outputs.iter().find(|s| s.old == l.from_socket)?;
        let input = port(&group.inputs, &socket.identifier)?;
        Some(match into.get(&input.old) {
            Some(&(n, s)) => Source::Link(n, s),
            None => Source::Default(input.default.clone()),
        })
    };
    let mut defaults = Vec::new();
    let mut connect = |mut link: Link, src: Source| match src {
        Source::Link(node, socket) => {
            link.from_node = node;
            link.from_socket = socket;
            tree.links.push(link);
        }
        Source::Default(value) => defaults.push((link.to_node, link.to_socket, value)),
    };
    for link in inner.links.iter().filter(|l| !l.muted) {
        if let Some(&dst) = remap.get(&link.to_node) {
            let mut new = link.clone();
            new.to_node = dst;
            connect(new, source(link)?);
        }
    }
    for link in outgoing {
        let external = group.outputs.iter().find(|s| s.old == link.from_socket)?;
        let socket = port(&output.inputs, &external.identifier)?;
        let src = match inner
            .links
            .iter()
            .find(|l| !l.muted && l.to_node == output.old && l.to_socket == socket.old)
        {
            Some(l) => source(l)?,
            None => Source::Default(socket.default.clone()),
        };
        connect(link, src);
    }
    for mut node in inner.nodes {
        if let Some(&id) = remap.get(&node.old) {
            node.old = id;
            tree.nodes.push(node);
        }
    }
    for (node, socket, value) in defaults {
        let dest = tree
            .nodes
            .iter_mut()
            .find(|n| n.old == node)?
            .inputs
            .iter_mut()
            .find(|s| s.old == socket)?;
        dest.default = value;
        dest.linked = false;
    }
    Some(())
}
