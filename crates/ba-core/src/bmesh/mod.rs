//! Indexed polygon editing for `mesh.bmesh_ops`. The caller admits operations
//! against ba-spec. Edges retain input order; newly created edges follow
//! first loop use. Seams live on corners, not on shared positions.
use anyhow::{Context, Result, bail, ensure};
use glam::{Vec2, Vec3};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
pub mod attrs;
mod bevel;
mod deform;
mod region;
mod subdivide;
mod topology;
pub use attrs::MeshAttrs;

pub type Edge = [usize; 2];
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Corner {
    pub vertex: usize,
    pub uv: Vec2,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Face {
    pub corners: Vec<Corner>,
    pub material: u32,
    pub smooth: bool,
}
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub positions: Vec<Vec3>,
    /// Includes loose edges. Omitted polygon edges are inferred at entry.
    pub edges: Vec<Edge>,
    pub faces: Vec<Face>,
    /// Preserved & interpolated CustomData/AttributeStorage layers, vertex groups, and shape keys.
    pub attrs: MeshAttrs,
}

fn key(a: usize, b: usize) -> Edge {
    [a.min(b), a.max(b)]
}
impl Face {
    pub fn new(vertices: impl IntoIterator<Item = usize>) -> Self {
        Self {
            corners: vertices
                .into_iter()
                .map(|vertex| Corner {
                    vertex,
                    uv: Vec2::ZERO,
                })
                .collect(),
            material: 0,
            smooth: false,
        }
    }
    fn child(&self, corners: impl Into<Vec<Corner>>) -> Self {
        Self {
            corners: corners.into(),
            material: self.material,
            smooth: self.smooth,
        }
    }
    pub fn pairs(&self) -> impl Iterator<Item = (Corner, Corner)> + '_ {
        self.corners
            .iter()
            .copied()
            .zip(self.corners.iter().copied().cycle().skip(1))
    }
    pub(crate) fn area(&self, p: &[Vec3]) -> Vec3 {
        let origin = p[self.corners[0].vertex];
        self.pairs()
            .map(|(a, b)| (p[a.vertex] - origin).cross(p[b.vertex] - origin))
            .sum()
    }
}

fn number(op: &Value, name: &str, default: f32) -> f32 {
    op[name].as_f64().map_or(default, |x| x as f32)
}
fn vector(op: &Value, name: &str, default: Vec3) -> Result<Vec3> {
    let Some(v) = op.get(name) else {
        return Ok(default);
    };
    if name == "scale"
        && let Some(x) = v.as_f64()
    {
        return Ok(Vec3::splat(x as f32));
    }
    Ok(Vec3::from_array(serde_json::from_value(v.clone())?))
}
// The command validator also accepts integral JS numbers (e.g. 2.0).
fn integer(value: &Value) -> Result<i64> {
    if let Some(n) = value.as_i64() {
        return Ok(n);
    }
    let n = value.as_f64().context("expected integer")?;
    ensure!(
        n.fract() == 0. && ((i64::MIN as f64)..-(i64::MIN as f64)).contains(&n),
        "invalid integer"
    );
    Ok(n as i64)
}
fn seed(op: &Value) -> Result<u32> {
    Ok(op.get("seed").map(integer).transpose()?.unwrap_or_default() as u32)
}
fn count(op: &Value, name: &str, default: usize, max: usize) -> Result<usize> {
    let n = op
        .get(name)
        .map(integer)
        .transpose()?
        .unwrap_or(default as i64);
    ensure!((1..=max as i64).contains(&n), "invalid {name}");
    Ok(n as usize)
}
fn positive_count(op: &Value, name: &str, default: usize) -> Result<usize> {
    let n = op
        .get(name)
        .map(integer)
        .transpose()?
        .unwrap_or(default as i64);
    ensure!(n >= 1, "invalid {name}");
    usize::try_from(n).with_context(|| format!("invalid {name}"))
}
fn flag(op: &Value, name: &str, default: bool) -> bool {
    op[name].as_bool().unwrap_or(default)
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Domain {
    Vert,
    Edge,
    Face,
}
struct Selection {
    domain: Domain,
    ids: BTreeSet<usize>,
}

impl Mesh {
    /// Transactional: a bad step (including a selection invalidated by an
    /// earlier edit) never writes a partial mesh back to the caller.
    pub fn apply(&self, ops: &[Value]) -> Result<Self> {
        ensure!(!ops.is_empty(), "expected at least one mesh operation");
        let mut mesh = self.clone();
        mesh.validate()?;
        mesh.rebuild(&BTreeSet::new());
        for (i, op) in ops.iter().enumerate() {
            mesh.step(op)
                .and_then(|_| mesh.validate())
                .with_context(|| format!("ops[{i}] {}", op["op"]))?;
        }
        Ok(mesh)
    }
    pub fn validate(&self) -> Result<()> {
        let n = self.positions.len();
        let max = i32::MAX as usize;
        let corners = self
            .faces
            .iter()
            .try_fold(0usize, |sum, f| sum.checked_add(f.corners.len()))
            .context("mesh corner count overflow")?;
        ensure!(
            n <= max && self.faces.len() <= max && self.edges.len() <= max && corners <= max,
            "mesh exceeds 32-bit index range"
        );
        ensure!(
            self.positions.iter().all(|p| p.is_finite()),
            "nonfinite position"
        );
        let mut edges = BTreeSet::new();
        for &[a, b] in &self.edges {
            ensure!(
                a < n && b < n && a != b && edges.insert(key(a, b)),
                "invalid or duplicate edge"
            );
        }
        for f in &self.faces {
            let mut used = BTreeSet::new();
            ensure!(
                f.corners.len() >= 3
                    && f.corners
                        .iter()
                        .all(|c| c.vertex < n && used.insert(c.vertex) && c.uv.is_finite()),
                "invalid face"
            );
        }
        Ok(())
    }
    fn face_edges(&self) -> BTreeSet<Edge> {
        self.faces
            .iter()
            .flat_map(|f| f.pairs().map(|(a, b)| key(a.vertex, b.vertex)))
            .collect()
    }
    fn rebuild(&mut self, old: &BTreeSet<Edge>) {
        let now = self.face_edges();
        let mut seen = BTreeSet::new();
        self.edges.retain(|&[a, b]| {
            let k = key(a, b);
            (!old.contains(&k) || now.contains(&k)) && seen.insert(k)
        });
        for f in &self.faces {
            for (a, b) in f.pairs() {
                if seen.insert(key(a.vertex, b.vertex)) {
                    self.edges.push([a.vertex, b.vertex]);
                }
            }
        }
    }

    fn add_copy(&mut self, src: usize, p: Vec3) -> usize {
        self.positions.push(p);
        self.attrs.push_vert_copy(src);
        self.positions.len() - 1
    }
    fn add_lerp(&mut self, a: usize, b: usize, t: f32, p: Vec3) -> usize {
        self.positions.push(p);
        self.attrs.push_vert_lerp(a, b, t);
        self.positions.len() - 1
    }
    fn add_bary(&mut self, sources: &[(usize, f32)], p: Vec3) -> usize {
        self.positions.push(p);
        self.attrs.push_vert_bary(sources);
        self.positions.len() - 1
    }
    fn select(&self, op: &Value, want: Domain) -> Result<Selection> {
        let mut domain = want;
        let selection = op.get("selection");
        let list = match selection {
            None => None,
            Some(s) if s == "all" => None,
            Some(s) => {
                let map = s.as_object().context("invalid selection")?;
                ensure!(map.len() == 1, "one selection domain required");
                let (kind, values) = map.iter().next().unwrap();
                domain = match kind.as_str() {
                    "verts" => Domain::Vert,
                    "edges" => Domain::Edge,
                    "faces" => Domain::Face,
                    "indices" => want,
                    _ => bail!("invalid domain"),
                };
                Some(values.as_array().context("selection indices")?)
            }
        };
        let n = match domain {
            Domain::Vert => self.positions.len(),
            Domain::Edge => self.edges.len(),
            Domain::Face => self.faces.len(),
        };
        let mut ids = BTreeSet::new();
        if let Some(items) = list {
            for id in items {
                let i = usize::try_from(integer(id)?).context("negative selection index")?;
                ensure!(i < n, "index {i} outside 0..{n}");
                ids.insert(i);
            }
        } else {
            ids.extend(0..n);
        }
        if op["op"] == "extrude" {
            return Ok(Selection { domain, ids });
        }
        ensure!(domain >= want, "selection cannot map upward");
        if domain == Domain::Face && want != domain {
            let edges = self.face_edges_for(&ids);
            ids = self
                .edges
                .iter()
                .enumerate()
                .filter_map(|(i, &[a, b])| edges.contains(&key(a, b)).then_some(i))
                .collect();
            domain = Domain::Edge;
        }
        if domain == Domain::Edge && want == Domain::Vert {
            ids = ids.into_iter().flat_map(|i| self.edges[i]).collect();
        }
        Ok(Selection { domain: want, ids })
    }
    fn face_edges_for(&self, ids: &BTreeSet<usize>) -> BTreeSet<Edge> {
        ids.iter()
            .flat_map(|&i| self.faces[i].pairs().map(|(a, b)| key(a.vertex, b.vertex)))
            .collect()
    }
    fn check_growth(&self, name: &str, op: &Value, sel: &Selection) -> Result<()> {
        let mut faces = self.faces.len();
        let mut verts = self.positions.len();
        let max = i32::MAX as usize;
        match name {
            "subdivide" => {
                let cuts = positive_count(op, "cuts", 1)?;
                let n = cuts.checked_add(1).context("subdivision cuts overflow")?;
                let extra = sel
                    .ids
                    .len()
                    .checked_mul(n - 1)
                    .context("subdivision vertex count overflow")?;
                verts = verts
                    .checked_add(extra)
                    .context("subdivision vertex count overflow")?;
                let edges: BTreeSet<_> = sel
                    .ids
                    .iter()
                    .map(|&i| {
                        let [a, b] = self.edges[i];
                        key(a, b)
                    })
                    .collect();
                for f in &self.faces {
                    let len = f.corners.len();
                    let cut_edges = f
                        .pairs()
                        .filter(|(a, b)| edges.contains(&key(a.vertex, b.vertex)))
                        .count();
                    if cut_edges == 0 {
                        continue;
                    }
                    if cut_edges == len && len <= 4 && flag(op, "use_grid_fill", true) {
                        let grid_faces = n
                            .checked_mul(n)
                            .and_then(|x| x.checked_sub(1))
                            .context("subdivision face count overflow")?;
                        faces = faces
                            .checked_add(grid_faces)
                            .context("subdivision face count overflow")?;
                        let added = if len == 4 {
                            n.checked_sub(1)
                                .and_then(|a| a.checked_mul(a))
                                .context("subdivision vertex count overflow")?
                        } else {
                            n.checked_sub(1)
                                .and_then(|a| {
                                    a.checked_mul(n.checked_sub(2)?)
                                })
                                .map(|x| x / 2)
                                .context("subdivision vertex count overflow")?
                        };
                        verts = verts
                            .checked_add(added)
                            .context("subdivision vertex count overflow")?;
                    } else {
                        let added = len
                            .checked_add(
                                cut_edges
                                    .checked_mul(n - 1)
                                    .context("subdivision face count overflow")?,
                            )
                            .and_then(|x| x.checked_sub(1))
                            .context("subdivision face count overflow")?;
                        faces = faces
                            .checked_add(added)
                            .context("subdivision face count overflow")?;
                        verts = verts
                            .checked_add(1)
                            .context("subdivision vertex count overflow")?;
                    }
                }
            }
            "bevel" => {
                let n = count(op, "segments", 2, 32)?;
                let n1 = n.checked_add(1).context("bevel segment count overflow")?;
                let n2 = n.checked_add(2).context("bevel segment count overflow")?;
                if sel.domain == Domain::Edge {
                    let added_faces = sel
                        .ids
                        .len()
                        .checked_mul(n2)
                        .context("bevel face count overflow")?;
                    faces = faces
                        .checked_add(added_faces)
                        .context("bevel face count overflow")?;
                    let added_verts = sel
                        .ids
                        .len()
                        .checked_mul(n1)
                        .and_then(|x| x.checked_mul(2))
                        .context("bevel vertex count overflow")?;
                    verts = verts
                        .checked_add(added_verts)
                        .context("bevel vertex count overflow")?;
                } else {
                    let degree = self
                        .faces
                        .iter()
                        .flat_map(|f| &f.corners)
                        .filter(|c| sel.ids.contains(&c.vertex))
                        .count();
                    let added = degree
                        .checked_mul(n1)
                        .context("bevel vertex count overflow")?;
                    verts = verts
                        .checked_add(added)
                        .context("bevel vertex count overflow")?;
                    faces = faces
                        .checked_add(sel.ids.len())
                        .context("bevel face count overflow")?;
                }
            }
            "triangulate" => {
                let added = sel.ids.iter().try_fold(0usize, |sum, &i| {
                    sum.checked_add(self.faces[i].corners.len() - 3)
                        .context("triangulate face count overflow")
                })?;
                faces = faces
                    .checked_add(added)
                    .context("triangulate face count overflow")?;
            }
            _ if sel.domain == Domain::Face => {
                let loops = sel.ids.iter().try_fold(0usize, |sum, &i| {
                    sum.checked_add(self.faces[i].corners.len())
                        .context("face loop count overflow")
                })?;
                faces = faces
                    .checked_add(loops)
                    .and_then(|x| x.checked_add(sel.ids.len()))
                    .context("face count overflow")?;
                verts = verts
                    .checked_add(loops)
                    .context("vertex count overflow")?;
            }
            _ => {
                faces = faces
                    .checked_add(sel.ids.len())
                    .context("face count overflow")?;
                let added = sel
                    .ids
                    .len()
                    .checked_mul(2)
                    .context("vertex count overflow")?;
                verts = verts
                    .checked_add(added)
                    .context("vertex count overflow")?;
            }
        }
        ensure!(
            faces <= max && verts <= max,
            "{name} exceeds 32-bit index range"
        );
        Ok(())
    }
    fn step(&mut self, op: &Value) -> Result<()> {
        let name = op["op"].as_str().context("missing op")?;
        let domain = match name {
            "extrude" | "inset" | "set_smooth_shading" | "triangulate" | "recalc_normals" => {
                Domain::Face
            }
            "bevel" if op["affect"] == "VERTICES" => Domain::Vert,
            "subdivide" | "bevel" => Domain::Edge,
            "merge_by_distance" | "smooth" | "noise_displace" | "scale_verts" | "transform"
            | "gaussian_deform" => Domain::Vert,
            _ => bail!("unknown bmesh op {name}"),
        };
        let sel = self.select(op, domain)?;
        if sel.ids.is_empty() {
            return Ok(());
        }
        // Bound topology amplification before allocating chains or panels,
        // particularly a second high-cut subdivision in the same pipeline.
        if matches!(
            name,
            "subdivide" | "bevel" | "inset" | "extrude" | "triangulate"
        ) {
            self.check_growth(name, op, &sel)?;
        }
        match name {
            "set_smooth_shading" => {
                for i in sel.ids {
                    self.faces[i].smooth = flag(op, "smooth", true);
                }
            }
            "recalc_normals" => self.orient(&sel.ids)?,
            "merge_by_distance" => self.weld(&sel.ids, number(op, "distance", 0.0001))?,
            "extrude" | "inset" | "subdivide" | "triangulate" | "bevel" => {
                let old = self.face_edges();
                let loose = self.loose();
                match name {
                    "subdivide" => self.subdivide(op, &sel.ids)?,
                    "triangulate" => self.triangulate(op, &sel.ids)?,
                    "bevel" => self.bevel(op, &sel)?,
                    _ => self.region(op, &sel)?,
                }
                self.rebuild(&old);
                self.remove_unused(loose);
            }
            _ => self.deform(name, op, &sel.ids)?,
        }
        Ok(())
    }
    pub(crate) fn normals(&self) -> Vec<Vec3> {
        let mut normals = vec![Vec3::ZERO; self.positions.len()];
        for face in &self.faces {
            let n = face.corners.len();
            if n < 3 {
                continue;
            }
            let fnorm = face.area(&self.positions).normalize_or_zero();
            if fnorm == Vec3::ZERO {
                continue;
            }
            for i in 0..n {
                let prev = self.positions[face.corners[(i + n - 1) % n].vertex];
                let curr = self.positions[face.corners[i].vertex];
                let next = self.positions[face.corners[(i + 1) % n].vertex];
                let e1 = (prev - curr).normalize_or_zero();
                let e2 = (next - curr).normalize_or_zero();
                let angle = e1.dot(e2).clamp(-1.0, 1.0).acos();
                normals[face.corners[i].vertex] += fnorm * angle;
            }
        }
        normals.iter_mut().for_each(|v| *v = v.normalize_or_zero());
        normals
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn plane() -> Mesh {
        Mesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::X + Vec3::Y, Vec3::Y],
            edges: vec![],
            faces: vec![Face::new([0, 1, 2, 3])],
            attrs: MeshAttrs::default(),
        }
    }
    #[test]
    fn selection_tracks_new_indices_and_rolls_back() {
        let input = plane();
        let extrude = json!({"op":"extrude","selection":{"verts":[2]},"offset":[0,0,1]});
        let translate = json!({"op":"transform","selection":{"indices":[4]},"translate":[1,0,0]});
        let out = input.apply(&[extrude.clone(), translate]).unwrap();
        assert_eq!(out.positions[4], Vec3::new(2., 1., 1.));
        assert!(out.edges.contains(&[2, 4]));
        assert!(
            input
                .apply(&[extrude, json!({"op":"inset","selection":{"faces":[1]}})])
                .is_err()
        );
        assert_eq!(input, plane());
        assert!(
            input
                .apply(&[json!({"op":"triangulate","selection":{"edges":[0]}})])
                .is_err()
        );
    }

    #[test]
    fn subdivision_keeps_loop_seams_materials_and_shading() {
        let mut mesh = plane();
        mesh.faces = vec![Face::new([0, 1, 2]), Face::new([0, 2, 3])];
        mesh.faces[1].material = 7;
        mesh.faces[1].smooth = true;
        for f in &mut mesh.faces {
            for c in &mut f.corners {
                c.uv = mesh.positions[c.vertex].truncate() + Vec2::splat(f.material as f32);
            }
        }
        let out = mesh.apply(&[json!({"op":"subdivide","cuts":3})]).unwrap();
        assert_eq!(out.positions.len(), 25);
        assert_eq!(out.faces.len(), 32);
        for f in out.faces {
            assert_eq!(f.smooth, f.material == 7);
            for c in f.corners {
                assert_eq!(
                    c.uv,
                    out.positions[c.vertex].truncate() + Vec2::splat(f.material as f32)
                );
            }
        }
    }

    #[test]
    fn region_has_one_interior_and_four_side_walls() {
        let mut mesh = plane();
        mesh.faces = vec![Face::new([0, 1, 2]), Face::new([0, 2, 3])];
        let inset = mesh
            .apply(&[json!({"op":"inset","thickness":0.25})])
            .unwrap();
        assert_eq!(inset.faces.len(), 6);
        assert_eq!(inset.positions[4], Vec3::new(0.25, 0.25, 0.));
        let raised = mesh
            .apply(&[json!({"op":"extrude","offset":[0,0,1]})])
            .unwrap();
        assert_eq!(raised.faces.len(), 8);
        assert_eq!(raised.edges.len(), 14);
        let strip = mesh
            .apply(&[json!({"op":"extrude","selection":{"edges":[0]}})])
            .unwrap();
        assert_eq!(strip.faces.len(), 3);
    }
    #[test]
    fn inset_interpolates_uv_and_selected_winding_uses_neighbors() {
        let mut mesh = plane();
        for c in &mut mesh.faces[0].corners {
            c.uv = mesh.positions[c.vertex].truncate();
        }
        let inset = mesh
            .apply(&[json!({"op":"inset","thickness":0.125})])
            .unwrap();
        for f in inset.faces {
            for c in f.corners {
                assert_eq!(c.uv, inset.positions[c.vertex].truncate());
            }
        }
        mesh.faces = vec![Face::new([0, 1, 2]), Face::new([3, 2, 0])];
        let fixed = mesh
            .apply(&[json!({"op":"recalc_normals","selection":{"indices":[1]}})])
            .unwrap();
        assert_eq!(fixed.faces[1], Face::new([0, 2, 3]));
    }

    #[test]
    fn pipelines_accept_more_than_128_operations() {
        let ops = vec![json!({"op":"transform","translate":[0.0,0.0,0.0]}); 129];
        let out = plane().apply(&ops).unwrap();
        assert_eq!(out.positions.len(), 4);
        assert_eq!(out.faces.len(), 1);
    }

    #[test]
    fn subdivide_accepts_more_than_64_cuts_on_a_quad() {
        let out = plane()
            .apply(&[json!({"op":"subdivide","cuts":65})])
            .unwrap();
        assert_eq!(out.faces.len(), 66 * 66);
        assert_eq!(out.positions.len(), 4 + 65 * 4 + 65 * 65);
    }

    #[test]
    fn smooth_accepts_high_counts_and_bevel_keeps_contract_cap() {
        assert!(
            plane()
                .apply(&[json!({
                    "op":"bevel","offset":0.05,"segments":33,"selection":{"edges":[0]}
                })])
                .is_err()
        );
        let smoothed = plane()
            .apply(&[json!({"op":"smooth","iterations":65})])
            .unwrap();
        assert_eq!(smoothed.positions.len(), 4);
        assert!(smoothed.positions.iter().all(|p| p.is_finite()));
    }
}
