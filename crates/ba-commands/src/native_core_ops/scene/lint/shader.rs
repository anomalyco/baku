//! Which UV maps a material reads, and whether its image lookups can be
//! sampled as an atlas. Follows links through reroutes and node groups.
use ba_data_abi::blend::{
    Blend,
    material::{Material, Node, NodeTree},
};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;

const NODE_DO_OUTPUT: i32 = 1 << 6;
const NODE_MUTED: i32 = 1 << 9;
const SOCK_SHADER: i32 = 3;

#[derive(Default)]
pub(super) struct Shader {
    pub required: BTreeSet<String>,
    /// UV map (empty for the render default), the image when its texels can
    /// be compared directly, and whether lookups use the closest texel.
    pub textures: Vec<(String, Option<u64>, bool)>,
    pub uv_procedural: bool,
    pub attributes: Vec<String>,
}

/// A node tree with its nodes by their address and its links by the socket
/// they end at.
struct Tree {
    tree: NodeTree,
    node_at: HashMap<u64, usize>,
    link_to: HashMap<u64, usize>,
}

impl Tree {
    fn new(tree: NodeTree) -> Self {
        // The first of several is the one a search of the lists would find.
        let mut node_at = HashMap::new();
        for (index, node) in tree.nodes.iter().enumerate() {
            node_at.entry(node.old).or_insert(index);
        }
        let mut link_to = HashMap::new();
        for (index, link) in tree.links.iter().enumerate() {
            link_to.entry(link.to_socket).or_insert(index);
        }
        Self {
            tree,
            node_at,
            link_to,
        }
    }
}

impl std::ops::Deref for Tree {
    type Target = NodeTree;

    fn deref(&self) -> &NodeTree {
        &self.tree
    }
}

/// An input or output socket of one node of one tree.
#[derive(Clone)]
struct Socket {
    tree: Rc<Tree>,
    node: usize,
    index: usize,
}

impl Socket {
    fn node(&self) -> &Node {
        &self.tree.nodes[self.node]
    }
}

/// The group node instances entered on the way to a socket.
type Path = Vec<(Rc<Tree>, usize)>;

pub(super) struct Graph<'a> {
    file: &'a Blend<'a>,
    groups: HashMap<u64, Option<Rc<Tree>>>,
}

impl<'a> Graph<'a> {
    pub fn new(file: &'a Blend<'a>) -> Self {
        Self {
            file,
            groups: HashMap::new(),
        }
    }

    fn group(&mut self, old: u64) -> Option<Rc<Tree>> {
        let file = self.file;
        self.groups
            .entry(old)
            .or_insert_with(|| {
                file.get(old)
                    .filter(|tree| tree.ty() == "bNodeTree")
                    .map(|tree| Rc::new(Tree::new(NodeTree::from_value(tree))))
            })
            .clone()
    }

    fn linked(input: &Socket) -> bool {
        let old = input.node().inputs[input.index].old;
        input.tree.link_to.contains_key(&old)
    }

    fn inputs(tree: &Rc<Tree>, node: usize) -> impl Iterator<Item = Socket> + '_ {
        (0..tree.nodes[node].inputs.len()).map(move |index| Socket {
            tree: Rc::clone(tree),
            node,
            index,
        })
    }

    // Carry the group instance path across successive input walks. A Group
    // Input belongs to the instance that led to this socket, not just its tree.
    fn trace_in(&mut self, mut input: Socket, path: &mut Path) -> Option<Socket> {
        // Links that lead back to a socket already followed, inside the same
        // group instances, have no source.
        let mut followed = HashSet::new();
        loop {
            let tree = Rc::clone(&input.tree);
            let to = tree.nodes[input.node].inputs.get(input.index)?.old;
            if !followed.insert((to, Self::instances(path))) {
                return None;
            }
            let link = &tree.links[*tree.link_to.get(&to)?];
            let node = *tree.node_at.get(&link.from_node)?;
            let from = &tree.nodes[node];
            let index = from
                .outputs
                .iter()
                .position(|output| output.old == link.from_socket)?;
            match from.idname.as_str() {
                "NodeReroute" => {
                    input = Socket {
                        tree,
                        node,
                        index: 0,
                    };
                }
                "ShaderNodeGroup" => {
                    let inner = self.group(from.id)?;
                    let output = inner
                        .nodes
                        .iter()
                        .position(|n| n.idname == "NodeGroupOutput" && n.flag & NODE_DO_OUTPUT != 0)
                        .or_else(|| {
                            inner
                                .nodes
                                .iter()
                                .position(|n| n.idname == "NodeGroupOutput")
                        })?;
                    // A group nested in itself has no bottom.
                    if inner.old == tree.old || path.iter().any(|(outer, _)| outer.old == inner.old)
                    {
                        return None;
                    }
                    path.push((tree, node));
                    input = Socket {
                        tree: inner,
                        node: output,
                        index,
                    };
                }
                "NodeGroupInput" => {
                    let (outer, group) = path.pop()?;
                    input = Socket {
                        tree: outer,
                        node: group,
                        index,
                    };
                }
                _ => return Some(Socket { tree, node, index }),
            }
        }
    }

    // The group nodes a path was entered through, outermost first.
    fn instances(path: &Path) -> Vec<u64> {
        path.iter()
            .map(|(tree, node)| tree.nodes[*node].old)
            .collect()
    }

    fn storage(&self, node: &Node) -> Option<ba_data_abi::blend::Value<'a>> {
        self.file.get(node.old)?.follow("storage")
    }

    // Two instances of the same group can bind different vector sources.
    fn key(feed: &Socket, path: &Path) -> (u64, Vec<u64>) {
        (feed.node().outputs[feed.index].old, Self::instances(path))
    }

    // The empty name denotes the default UV. Track sockets, not just nodes:
    // Generated and UV may both come from the same Texture Coordinate node.
    fn vector_sources(&mut self, vector: Socket, path: &Path, required: &mut BTreeSet<String>) {
        if !Self::linked(&vector) {
            required.insert(String::new());
            return;
        }
        let mut pending = vec![(vector, path.clone())];
        let mut seen = HashSet::new();
        while let Some((input, mut path)) = pending.pop() {
            let Some(feed) = self.trace_in(input, &mut path) else {
                continue;
            };
            if !seen.insert(Self::key(&feed, &path)) {
                continue;
            }
            match feed.node().idname.as_str() {
                "ShaderNodeUVMap" => {
                    let name = self
                        .storage(feed.node())
                        .map(|storage| storage.string("uv_map").to_owned())
                        .unwrap_or_default();
                    required.insert(name);
                }
                "ShaderNodeTexCoord" => {
                    if feed.node().outputs[feed.index].name == "UV" {
                        required.insert(String::new());
                    }
                }
                _ => pending.extend(
                    Self::inputs(&feed.tree, feed.node)
                        .filter(|input| {
                            Self::linked(input)
                                && input.node().inputs[input.index].type_code != SOCK_SHADER
                        })
                        .map(|input| (input, path.clone())),
                ),
            }
        }
    }

    // Coordinates are atlas coordinates only for the identity transform. A
    // node without settings of its own samples with the defaults, which
    // are that.
    fn identity_mapping(&self, node: &Node) -> bool {
        let Some(storage) = self.storage(node) else {
            return true;
        };
        let Some(mapping) = storage.field("base.tex_mapping") else {
            return false;
        };
        mapping.int("type") == 0
            && mapping.int("mapping") == 0
            && mapping.floats::<3>("size") == [1.; 3]
            && mapping.floats::<3>("loc") == [0.; 3]
            && mapping.floats::<3>("rot") == [0.; 3]
            && mapping.int("flag") & 3 == 0
            && mapping.int("projx") == 1
            && mapping.int("projy") == 2
            && mapping.int("projz") == 3
    }

    pub fn shader(&mut self, material: u64) -> Shader {
        let mut shader = Shader::default();
        let Some(tree) = self
            .file
            .get(material)
            .and_then(|value| Material::from_value(value).node_tree)
            .map(|tree| Rc::new(Tree::new(tree)))
        else {
            return shader;
        };
        let mut pending: Vec<(Socket, Path)> = (0..tree.nodes.len())
            .filter(|&i| {
                tree.nodes[i].idname == "ShaderNodeOutputMaterial"
                    && tree.nodes[i].flag & NODE_DO_OUTPUT != 0
            })
            .flat_map(|i| Self::inputs(&tree, i).collect::<Vec<_>>())
            .map(|input| (input, Vec::new()))
            .collect();
        let mut seen = HashSet::new();
        while let Some((input, mut path)) = pending.pop() {
            let Some(feed) = self.trace_in(input, &mut path) else {
                continue;
            };
            let node = feed.node().clone();
            if !seen.insert(Self::key(&feed, &path)) || node.flag & NODE_MUTED != 0 {
                continue;
            }
            let kind = node.idname.as_str();
            if kind == "ShaderNodeUVMap"
                || (kind == "ShaderNodeTexCoord" && node.outputs[feed.index].name == "UV")
            {
                shader.uv_procedural = true;
            } else if kind == "ShaderNodeAttribute"
                && let Some(storage) = self.storage(&node)
            {
                shader.attributes.push(storage.string("name").to_owned());
            }
            if kind == "ShaderNodeTexImage"
                && let Some(image) = node.image.as_ref().filter(|image| image.image_old != 0)
                && let Some(index) = node.inputs.iter().position(|s| s.name == "Vector")
            {
                let vector = Socket {
                    tree: Rc::clone(&feed.tree),
                    node: feed.node,
                    index,
                };
                let mut names = BTreeSet::new();
                self.vector_sources(vector.clone(), &path, &mut names);
                let direct = !Self::linked(&vector)
                    || self
                        .trace_in(vector, &mut path.clone())
                        .is_some_and(|source| {
                            matches!(
                                source.node().idname.as_str(),
                                "ShaderNodeUVMap" | "ShaderNodeTexCoord"
                            )
                        });
                // Linear and Closest lookups; cubic and smart filters blend more texels.
                let can_sample = direct
                    && image.projection == 0
                    && self.identity_mapping(&node)
                    && matches!(image.interpolation, 0 | 1);
                for name in names {
                    shader.required.insert(name.clone());
                    shader.textures.push((
                        name,
                        can_sample.then_some(image.image_old),
                        image.interpolation == 1,
                    ));
                }
                if direct {
                    continue;
                }
            }
            pending.extend(Self::inputs(&feed.tree, feed.node).map(|input| (input, path.clone())));
        }
        shader
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_core_ops::testkit::Harness;
    use ba_core::dom::{Handle, Kind};

    /// A material whose base colour reads an image, and the image node's vector input.
    fn textured(h: &mut Harness) -> (Handle, Handle, Handle) {
        let e = &mut h.engine;
        let material = e.create(Kind::Material, "Printed").unwrap();
        e.enable_nodes(material).unwrap();
        let tree = e.node_tree(material).unwrap().unwrap();
        let node = e
            .create_node(tree, "ShaderNodeTexImage", "Image Texture")
            .unwrap();
        let vector = e
            .create_input_socket(node, "NodeSocketVector", "Vector", "Vector")
            .unwrap();
        let color = e
            .create_output_socket(node, "NodeSocketColor", "Color", "Color")
            .unwrap();
        let pixels = ba_core::dom::media::ImagePixels::new(2, 2, vec![1.; 16]).unwrap();
        let png = ba_core::dom::media::encode_image_pixels("PNG", &pixels).unwrap();
        let image = e.create_packed_image("Label", "", &png).unwrap();
        e.set_ptr(node, "image", Some(image)).unwrap();
        let bsdf = e.find_node(tree, "Principled BSDF").unwrap();
        let base = e.find_socket(bsdf, "Base Color").unwrap();
        e.create_link(tree, node, color, bsdf, base).unwrap();
        (material, node, vector)
    }

    /// A reroute in the material's tree, with its input and output.
    fn reroute(h: &mut Harness, material: Handle, name: &str) -> [Handle; 3] {
        let e = &mut h.engine;
        let tree = e.node_tree(material).unwrap().unwrap();
        let node = e.create_node(tree, "NodeReroute", name).unwrap();
        let input = e
            .create_input_socket(node, "NodeSocketVector", "Input", "Input")
            .unwrap();
        let output = e
            .create_output_socket(node, "NodeSocketVector", "Output", "Output")
            .unwrap();
        [node, input, output]
    }

    fn link(h: &mut Harness, material: Handle, from: [Handle; 2], to: [Handle; 2]) {
        let tree = h.engine.node_tree(material).unwrap().unwrap();
        h.engine
            .create_link(tree, from[0], from[1], to[0], to[1])
            .unwrap();
    }

    fn read(h: &Harness, material: Handle) -> Shader {
        Graph::new(h.engine.document()).shader(material.old())
    }

    #[test]
    fn reroutes_lead_to_their_source_or_to_none() {
        let mut h = Harness::empty();
        let (material, image, vector) = textured(&mut h);
        let unlinked = read(&h, material);
        assert_eq!(unlinked.textures.len(), 1);
        assert!(unlinked.required.contains(""));

        // A UV Map node, two reroutes away from the image.
        let tree = h.engine.node_tree(material).unwrap().unwrap();
        let map = h
            .engine
            .create_node(tree, "ShaderNodeUVMap", "UV Map")
            .unwrap();
        let uv = h
            .engine
            .create_output_socket(map, "NodeSocketVector", "UV", "UV")
            .unwrap();
        let [first, first_in, first_out] = reroute(&mut h, material, "First");
        let [second, second_in, second_out] = reroute(&mut h, material, "Second");
        link(&mut h, material, [map, uv], [first, first_in]);
        link(&mut h, material, [first, first_out], [second, second_in]);
        link(&mut h, material, [second, second_out], [image, vector]);
        let shader = read(&h, material);
        assert_eq!(shader.textures.len(), 1);
        assert!(shader.textures[0].1.is_some(), "read straight from a map");

        // Reroutes that feed each other have no source.
        let mut h = Harness::empty();
        let (material, image, vector) = textured(&mut h);
        let [first, first_in, first_out] = reroute(&mut h, material, "First");
        let [second, second_in, second_out] = reroute(&mut h, material, "Second");
        link(&mut h, material, [first, first_out], [second, second_in]);
        link(&mut h, material, [second, second_out], [first, first_in]);
        link(&mut h, material, [second, second_out], [image, vector]);
        let shader = read(&h, material);
        assert!(shader.textures.is_empty());
        assert!(shader.required.is_empty());
    }

    #[test]
    fn a_run_of_reroutes_is_followed_however_long() {
        let mut h = Harness::empty();
        let (material, ..) = textured(&mut h);
        let file = h.engine.document();
        let mut tree = Material::from_value(file.get(material.old()).unwrap())
            .node_tree
            .unwrap();
        // The link from the image to the shader, drawn out through 20000 reroutes.
        let drawn = tree.links.pop().unwrap();
        let image = tree
            .nodes
            .iter()
            .position(|node| node.old == drawn.from_node)
            .unwrap();
        let shader = tree
            .nodes
            .iter()
            .position(|node| node.old == drawn.to_node)
            .unwrap();
        let base = tree.nodes[shader]
            .inputs
            .iter()
            .position(|socket| socket.old == drawn.to_socket)
            .unwrap();
        let (input, output) = (
            tree.nodes[shader].inputs[base].clone(),
            tree.nodes[image].outputs[0].clone(),
        );
        let mut from = (drawn.from_node, drawn.from_socket);
        let mut fresh = (1u64 << 60..).step_by(8);
        let mut next = || fresh.next().unwrap();
        for _ in 0..20_000 {
            let mut node = tree.nodes[image].clone();
            node.old = next();
            node.idname = "NodeReroute".into();
            node.inputs = vec![input.clone()];
            node.outputs = vec![output.clone()];
            node.inputs[0].old = next();
            node.outputs[0].old = next();
            let mut link = drawn.clone();
            link.old = next();
            (link.from_node, link.from_socket) = from;
            (link.to_node, link.to_socket) = (node.old, node.inputs[0].old);
            from = (node.old, node.outputs[0].old);
            tree.links.push(link);
            tree.nodes.push(node);
        }
        let mut last = drawn.clone();
        (last.from_node, last.from_socket) = from;
        tree.links.push(last);
        let end = |tree: NodeTree| Socket {
            tree: Rc::new(Tree::new(tree)),
            node: shader,
            index: base,
        };
        let mut graph = Graph::new(file);
        let started = std::time::Instant::now();
        let source = graph.trace_in(end(tree.clone()), &mut Vec::new()).unwrap();
        assert!(started.elapsed().as_secs() < 30, "{:?}", started.elapsed());
        assert_eq!((source.node, source.index), (image, 0));

        // The same run closed on itself leads nowhere.
        let first = tree.links.len() - 20_001;
        (tree.links[first].from_node, tree.links[first].from_socket) = from;
        assert!(graph.trace_in(end(tree), &mut Vec::new()).is_none());
    }
}
