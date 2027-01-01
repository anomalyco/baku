//! Both preview and production rendering consume the published graph. A
//! renderer subscribes to that same store and survives ordinary edits.
use super::{NativeEngine, Result, ShimError};
use crate::{
    bmesh::{Corner, Face, Mesh},
    cycles_live::{LiveConfig, LiveFrame, LiveRenderer},
    preview_raster::{self, Camera, Projection},
    schema_oracle,
};
use ba_scene_graph::Snapshot;
use glam::{Mat4, Vec2, Vec3, Vec4};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

/// Sendable job-cancellation token. A cancellation affects only calls already
/// in flight on this engine, including the interval between progressive frames.
#[derive(Clone, Default)]
pub struct RenderCancel(Arc<AtomicU64>);
impl RenderCancel {
    pub fn cancel(&self) {
        self.0.fetch_add(1, Ordering::Release);
    }
    fn counter(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }
}

/// One rendered image and its metadata, ready for the native render pipeline
/// and PNG output.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderOutput {
    pub width: u32,
    pub height: u32,
    /// Top-left first, straight sRGB RGBA8.
    pub rgba: Vec<u8>,
    /// Positive axial camera depth, or infinity for background. Empty for
    /// Cycles frames, whose worker output is not a depth raster.
    pub depth: Vec<f32>,
    /// Scene-linear RGBA float pixels when the engine produced them.
    pub linear: Vec<[f32; 4]>,
    pub frame: i32,
    pub revision: u64,
    pub samples: u32,
    pub render_ms: f64,
    pub elapsed_ms: f64,
    pub engine: String,
    /// Actual backend (`Cpu` or `Gpu`) that produced a preview raster frame;
    /// `None` for non-preview engines (e.g. Cycles).
    pub preview_backend: Option<preview_raster::Backend>,
}

impl RenderOutput {
    fn from_preview(
        frame: preview_raster::Frame,
        backend: preview_raster::Backend,
        snapshot: &Snapshot,
        preset: preview_raster::Preset,
        elapsed_ms: f64,
    ) -> Self {
        let rgba = bytemuck::allocation::cast_vec(frame.rgba);
        Self {
            width: frame.width as u32,
            height: frame.height as u32,
            rgba,
            depth: frame.depth,
            linear: Vec::new(),
            frame: snapshot.root_record().frame,
            revision: snapshot.revision(),
            samples: 0,
            render_ms: elapsed_ms,
            elapsed_ms,
            engine: match preset {
                preview_raster::Preset::Workbench => "workbench",
                preview_raster::Preset::Wireframe => "wireframe",
            }
            .to_owned(),
            preview_backend: Some(backend),
        }
    }

    fn from_live(frame: LiveFrame, snapshot: &Snapshot, elapsed_ms: f64) -> Self {
        let render_ms = if frame.elapsed_ms.is_finite() && frame.elapsed_ms >= 0.0 {
            frame.elapsed_ms
        } else {
            elapsed_ms
        };
        Self {
            width: frame.width,
            height: frame.height,
            rgba: frame.rgba8,
            depth: Vec::new(),
            linear: frame.linear,
            frame: snapshot.root_record().frame,
            revision: snapshot.revision(),
            samples: frame.samples_done,
            render_ms,
            elapsed_ms,
            engine: "CYCLES".to_owned(),
            preview_backend: None,
        }
    }

    /// The top-left RGBA8 pixels.
    pub fn rgba8(&self) -> &[u8] {
        &self.rgba
    }

    /// Alias for [`Self::rgba8`].
    pub fn pixels(&self) -> &[u8] {
        &self.rgba
    }

    pub fn pixel_count(&self) -> usize {
        self.width as usize * self.height as usize
    }

    fn check_raster(&self) -> Result<()> {
        let expected = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| ShimError::value("render output dimensions overflow"))?;
        if self.width == 0 || self.height == 0 || self.rgba.len() != expected {
            return Err(ShimError::value(format!(
                "render output is {}x{} with {} RGBA bytes, expected {expected}",
                self.width,
                self.height,
                self.rgba.len()
            )));
        }
        Ok(())
    }

    /// Encode this frame as an 8-bit RGBA PNG.
    pub fn to_png(&self) -> Result<Vec<u8>> {
        use image::codecs::png::{CompressionType, FilterType, PngEncoder};
        use image::{ExtendedColorType, ImageEncoder};
        self.check_raster()?;
        let mut png = Vec::new();
        PngEncoder::new_with_quality(&mut png, CompressionType::Fast, FilterType::Adaptive)
            .write_image(
                &self.rgba,
                self.width,
                self.height,
                ExtendedColorType::Rgba8,
            )
            .map_err(|e| ShimError::value(format!("Could not encode PNG: {e}")))?;
        Ok(png)
    }

    /// Write an RGBA PNG to `path`, returning the number of bytes written.
    pub fn write_png(&self, path: impl AsRef<std::path::Path>) -> Result<u64> {
        let bytes = self.to_png()?;
        let path = path.as_ref();
        std::fs::write(path, &bytes)?;
        Ok(bytes.len() as u64)
    }

    /// Alias for [`Self::write_png`].
    pub fn save_png(&self, path: impl AsRef<std::path::Path>) -> Result<u64> {
        self.write_png(path)
    }
}

struct CachedPreviewMesh {
    mesh: Arc<preview_raster::PreparedMesh>,
    last_gen: u64,
}

struct CachedPolyDigest {
    poly: Arc<crate::blend_bridge::PreviewPolygons>,
    digest: [u8; 32],
    last_gen: u64,
}

#[derive(Clone)]
struct CachedInstanceCloud {
    entity: ba_scene_graph::Id,
    geometry: ba_scene_graph::Id,
    transforms: Arc<[[f32; 12]]>,
    colors: Option<Arc<[[f32; 4]]>>,
    last_gen: u64,
}

#[derive(Clone)]
struct CachedPointCloud {
    entity: ba_scene_graph::Id,
    material: ba_scene_graph::Id,
    flags: u32,
    points: Arc<[[f32; 4]]>,
    colors: Option<Arc<[[f32; 4]]>>,
    last_gen: u64,
}

/// Persistent content-addressed cache of [`preview_raster::PreparedMesh`]
/// keyed by BSG1 `MeshRecord` CAS hashes, volume-only slot mask, and optional
/// `PreviewPolygons` content digest, plus decoded `BAINST01`/`BAPCLD02`
/// cloud payloads keyed by the asset slab's content hash. Prunes entries
/// unused for more than two scene generations so a scene of any size stays
/// 100% cached without leaking stale edits.
#[derive(Default)]
pub(super) struct PreviewMeshCache {
    entries: HashMap<preview_raster::MeshKey, CachedPreviewMesh>,
    poly_digests: HashMap<usize, CachedPolyDigest>,
    instance_clouds: HashMap<preview_raster::MeshKey, CachedInstanceCloud>,
    point_clouds: HashMap<preview_raster::MeshKey, CachedPointCloud>,
    generation: u64,
    hits: u64,
    misses: u64,
}

impl PreviewMeshCache {
    fn begin_frame(&mut self) -> u64 {
        self.generation = self.generation.wrapping_add(1);
        self.generation
    }

    fn poly_digest(
        &mut self,
        poly: &Arc<crate::blend_bridge::PreviewPolygons>,
        frame_gen: u64,
    ) -> [u8; 32] {
        let ptr = Arc::as_ptr(poly) as usize;
        if let Some(entry) = self.poly_digests.get_mut(&ptr)
            && Arc::ptr_eq(&entry.poly, poly)
        {
            entry.last_gen = frame_gen;
            return entry.digest;
        }
        let digest = hash_preview_polygons(poly);
        self.poly_digests.insert(
            ptr,
            CachedPolyDigest {
                poly: Arc::clone(poly),
                digest,
                last_gen: frame_gen,
            },
        );
        digest
    }

    fn get(
        &mut self,
        key: preview_raster::MeshKey,
        frame_gen: u64,
    ) -> Option<Arc<preview_raster::PreparedMesh>> {
        let entry = self.entries.get_mut(&key)?;
        entry.last_gen = frame_gen;
        self.hits += 1;
        Some(Arc::clone(&entry.mesh))
    }

    fn insert(
        &mut self,
        key: preview_raster::MeshKey,
        mesh: Arc<preview_raster::PreparedMesh>,
        frame_gen: u64,
    ) {
        self.misses += 1;
        self.entries.insert(
            key,
            CachedPreviewMesh {
                mesh,
                last_gen: frame_gen,
            },
        );
    }

    fn get_instance_cloud(
        &mut self,
        key: preview_raster::MeshKey,
        frame_gen: u64,
    ) -> Option<CachedInstanceCloud> {
        let entry = self.instance_clouds.get_mut(&key)?;
        entry.last_gen = frame_gen;
        Some(entry.clone())
    }

    fn insert_instance_cloud(
        &mut self,
        key: preview_raster::MeshKey,
        entry: CachedInstanceCloud,
    ) {
        self.instance_clouds.insert(key, entry);
    }

    fn get_point_cloud(
        &mut self,
        key: preview_raster::MeshKey,
        frame_gen: u64,
    ) -> Option<CachedPointCloud> {
        let entry = self.point_clouds.get_mut(&key)?;
        entry.last_gen = frame_gen;
        Some(entry.clone())
    }

    fn insert_point_cloud(&mut self, key: preview_raster::MeshKey, entry: CachedPointCloud) {
        self.point_clouds.insert(key, entry);
    }

    fn end_frame(&mut self, frame_gen: u64) {
        self.entries
            .retain(|_, e| frame_gen.wrapping_sub(e.last_gen) <= 2);
        self.poly_digests
            .retain(|_, e| frame_gen.wrapping_sub(e.last_gen) <= 2);
        self.instance_clouds
            .retain(|_, e| frame_gen.wrapping_sub(e.last_gen) <= 2);
        self.point_clouds
            .retain(|_, e| frame_gen.wrapping_sub(e.last_gen) <= 2);
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.poly_digests.clear();
        self.instance_clouds.clear();
        self.point_clouds.clear();
    }

    fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }
}

fn standalone_preview_cache() -> &'static Mutex<PreviewMeshCache> {
    static CACHE: OnceLock<Mutex<PreviewMeshCache>> = OnceLock::new();
    CACHE.get_or_init(Mutex::default)
}

fn hash_preview_polygons(poly: &crate::blend_bridge::PreviewPolygons) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"BAKU_PPOLY_V1");
    h.update(&(poly.vertex_count as u64).to_le_bytes());
    h.update(&(poly.face_offsets.len() as u64).to_le_bytes());
    h.update(bytemuck::cast_slice(&poly.face_offsets));
    h.update(&(poly.corner_verts.len() as u64).to_le_bytes());
    h.update(bytemuck::cast_slice(&poly.corner_verts));
    h.update(&(poly.material_indices.len() as u64).to_le_bytes());
    h.update(bytemuck::cast_slice(&poly.material_indices));
    h.update(&(poly.sharp_face.len() as u64).to_le_bytes());
    for chunk in poly.sharp_face.chunks(64) {
        let mut bits = 0u64;
        for (i, &sharp) in chunk.iter().enumerate() {
            if sharp {
                bits |= 1u64 << i;
            }
        }
        h.update(&bits.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

fn preview_mesh_key(
    record: &ba_scene_graph::MeshRecord,
    slot_volume: &[bool],
    poly_digest: Option<&[u8; 32]>,
) -> preview_raster::MeshKey {
    let mut h = blake3::Hasher::new();
    h.update(b"BAKU_PMESH_BSG1");
    h.update(&record.positions);
    h.update(&record.indices);
    h.update(&record.tri_material);
    h.update(&record.tri_flags);
    h.update(&record.slots);
    h.update(&record.author_topology);
    h.update(&(slot_volume.len() as u64).to_le_bytes());
    for chunk in slot_volume.chunks(64) {
        let mut bits = 0u64;
        for (i, &vol) in chunk.iter().enumerate() {
            if vol {
                bits |= 1u64 << i;
            }
        }
        h.update(&bits.to_le_bytes());
    }
    match poly_digest {
        Some(d) => {
            h.update(&[1]);
            h.update(d);
        }
        None => {
            h.update(&[0]);
        }
    }
    preview_raster::MeshKey(*h.finalize().as_bytes())
}

fn affine_to_mat4(a: &[f32; 12]) -> Mat4 {
    Mat4::from_cols(
        Vec4::new(a[0], a[4], a[8], 0.0),
        Vec4::new(a[1], a[5], a[9], 0.0),
        Vec4::new(a[2], a[6], a[10], 0.0),
        Vec4::new(a[3], a[7], a[11], 1.0),
    )
}

fn decode_f32_le_rows<const N: usize>(bytes: &[u8]) -> Vec<[f32; N]> {
    let row_bytes = N * 4;
    let count = bytes.len() / row_bytes;
    let src = &bytes[..count * row_bytes];
    let mut out = vec![[0.0f32; N]; count];
    #[cfg(target_endian = "little")]
    {
        if let Ok(rows) = bytemuck::try_cast_slice::<u8, [f32; N]>(src) {
            out.copy_from_slice(rows);
        } else {
            bytemuck::cast_slice_mut::<[f32; N], u8>(&mut out).copy_from_slice(src);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for (dst, row) in out.iter_mut().zip(src.chunks_exact(row_bytes)) {
            *dst = std::array::from_fn(|i| {
                let o = i * 4;
                f32::from_le_bytes([row[o], row[o + 1], row[o + 2], row[o + 3]])
            });
        }
    }
    out
}

fn decode_point_cloud_colors(
    bytes: &[u8],
    components: usize,
    count: usize,
) -> Option<Arc<[[f32; 4]]>> {
    match components {
        4 => {
            let colors = decode_f32_le_rows::<4>(bytes);
            (colors.len() == count).then(|| Arc::from(colors))
        }
        3 => {
            let rgb = decode_f32_le_rows::<3>(bytes);
            if rgb.len() != count {
                return None;
            }
            let colors: Vec<[f32; 4]> = if rgb.len() >= 65_536 {
                use rayon::prelude::*;
                rgb.par_iter()
                    .map(|&[r, g, b]| [r, g, b, 1.0])
                    .collect()
            } else {
                rgb.iter().map(|&[r, g, b]| [r, g, b, 1.0]).collect()
            };
            Some(Arc::from(colors))
        }
        _ => None,
    }
}

fn decode_bsg_positions(raw: &[[u8; 12]]) -> Vec<[f32; 3]> {
    use rayon::prelude::*;
    let decode = |row: &[u8; 12]| -> [f32; 3] {
        [
            f32::from_le_bytes([row[0], row[1], row[2], row[3]]),
            f32::from_le_bytes([row[4], row[5], row[6], row[7]]),
            f32::from_le_bytes([row[8], row[9], row[10], row[11]]),
        ]
    };
    if raw.len() >= 16_384 {
        raw.par_iter().map(decode).collect()
    } else {
        raw.iter().map(decode).collect()
    }
}

fn build_prepared_mesh(
    key: preview_raster::MeshKey,
    view: &ba_scene_graph::MeshView<'_>,
    poly: Option<&crate::blend_bridge::PreviewPolygons>,
    slot_volume: &[bool],
    slot_count: usize,
) -> Result<preview_raster::PreparedMesh> {
    let positions = decode_bsg_positions(view.positions);
    if let Some(poly) = poly {
        return preview_raster::PreparedMesh::from_polygons(
            key,
            positions,
            &poly.face_offsets,
            &poly.corner_verts,
            &poly.sharp_face,
            &poly.material_indices,
            slot_volume,
            slot_count,
        )
        .map_err(|e| ShimError::value(e.to_string()));
    }

    let n_verts = positions.len() as u32;
    let n_tris = view.indices.len();
    let any_vol = slot_volume.iter().any(|&v| v);
    let wire_all =
        preview_raster::TRI_WIRE_0 | preview_raster::TRI_WIRE_1 | preview_raster::TRI_WIRE_2;
    let mut indices = Vec::with_capacity(n_tris);
    let mut tri_flags = Vec::with_capacity(n_tris);
    for (tri, row) in view.indices.iter().enumerate() {
        let a = u32::from_le_bytes([row[0], row[1], row[2], row[3]]);
        let b = u32::from_le_bytes([row[4], row[5], row[6], row[7]]);
        let c = u32::from_le_bytes([row[8], row[9], row[10], row[11]]);
        if a >= n_verts || b >= n_verts || c >= n_verts {
            return Err(ShimError::value("BSG1 mesh index out of range"));
        }
        if a == b || b == c || a == c {
            continue;
        }
        if any_vol {
            let material = view
                .tri_material
                .get(tri)
                .map(|m| u32::from_le_bytes(*m))
                .unwrap_or(0);
            if slot_volume.get(material as usize).copied().unwrap_or(false) {
                continue;
            }
        }
        let smooth = view.tri_flags.get(tri).is_none_or(|flag| flag & 1 != 0);
        indices.push([a, b, c]);
        tri_flags.push(if smooth {
            wire_all | preview_raster::TRI_SMOOTH
        } else {
            wire_all
        });
    }
    preview_raster::PreparedMesh::from_raw_triangles(key, positions, indices, tri_flags)
        .map_err(|e| ShimError::value(e.to_string()))
}

fn cached_preview_mesh(
    snapshot: &Snapshot,
    mesh_entity: &ba_scene_graph::Entity,
    geometry: ba_scene_graph::Id,
    poly_map: Option<&crate::blend_bridge::PreviewPolygonMap>,
    cache: &Mutex<PreviewMeshCache>,
    frame_gen: u64,
    is_vol: &mut impl FnMut(ba_scene_graph::Id) -> bool,
) -> Result<Option<Arc<preview_raster::PreparedMesh>>> {
    let Some(view) = snapshot.mesh_view(geometry) else {
        return Ok(None);
    };
    if view.positions.is_empty() || view.indices.is_empty() {
        return Ok(None);
    }
    let slots = entity_slot_ids(snapshot, mesh_entity, view.slots);
    let slot_volume: Vec<bool> = slots.iter().map(|&id| is_vol(id)).collect();
    if !slot_volume.is_empty() && slot_volume.iter().all(|&v| v) {
        return Ok(None);
    }
    let poly_arc = poly_map
        .and_then(|m| m.get(&geometry))
        .filter(|p| p.vertex_count == view.positions.len() && p.face_offsets.len() >= 2);
    let (key, cached) = {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        let poly_digest = poly_arc.map(|p| guard.poly_digest(p, frame_gen));
        let key = preview_mesh_key(&view.record, &slot_volume, poly_digest.as_ref());
        let hit = guard.get(key, frame_gen);
        (key, hit)
    };
    let mesh = match cached {
        Some(m) => m,
        None => {
            let built = Arc::new(build_prepared_mesh(
                key,
                &view,
                poly_arc.map(Arc::as_ref),
                &slot_volume,
                slots.len(),
            )?);
            cache.lock().unwrap_or_else(|e| e.into_inner()).insert(
                key,
                Arc::clone(&built),
                frame_gen,
            );
            built
        }
    };
    if mesh.indices.is_empty() {
        return Ok(None);
    }
    Ok(Some(mesh))
}

fn preview_scene_with_sidecar(
    snapshot: &Snapshot,
    sidecar: Option<&crate::blend_bridge::BlendSidecar>,
    cache: &Mutex<PreviewMeshCache>,
) -> Result<preview_raster::PreparedScene> {
    let frame_gen = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .begin_frame();
    let poly_map = sidecar.map(crate::blend_bridge::BlendSidecar::polygons_map);
    let mut volume_cache: HashMap<ba_scene_graph::Id, bool> = HashMap::new();
    let mut is_vol = |mat_id: ba_scene_graph::Id| -> bool {
        *volume_cache
            .entry(mat_id)
            .or_insert_with(|| is_volume_only_material(snapshot, mat_id))
    };
    let asset_hashes = snapshot
        .directory_hashes(snapshot.root_record().assets)
        .unwrap_or_default();
    let instance_cloud_entities: std::collections::HashSet<ba_scene_graph::Id> = asset_hashes
        .iter()
        .filter_map(|(_, &asset_hash)| {
            let data = snapshot.bytes(asset_hash)?;
            (data.starts_with(b"BAINST01") && data.len() >= 40)
                .then(|| data[8..24].try_into().unwrap())
        })
        .collect();
    let mut scene = preview_raster::PreparedScene::default();
    for entity in crate::scene::entities(snapshot) {
        if entity.visibility & 1 == 0
            || entity.geometry == [0; 16]
            || instance_cloud_entities.contains(&entity.id)
        {
            continue;
        }
        let Some(mesh) = cached_preview_mesh(
            snapshot,
            &entity,
            entity.geometry,
            poly_map.as_ref(),
            cache,
            frame_gen,
            &mut is_vol,
        )?
        else {
            continue;
        };
        if !entity.transform.iter().all(|v| v.is_finite()) {
            return Err(ShimError::value("non-finite BSG1 mesh position"));
        }
        let columns = affine_columns(&entity.transform);
        let flipped = columns[0].dot(columns[1].cross(columns[2])) < 0.0;
        scene.instances.push(preview_raster::Instance {
            mesh,
            transform: affine_to_mat4(&entity.transform),
            flipped,
        });
    }

    use crate::blend_bridge::pointcloud_instances::{decode_bainst01, decode_bapcld02};
    for (_, asset_hash) in asset_hashes {
        let key = preview_raster::MeshKey(asset_hash);
        let Some(data) = snapshot.bytes(asset_hash) else {
            continue;
        };
        if data.starts_with(b"BAINST01") {
            let cached = cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_instance_cloud(key, frame_gen);
            let (entity_id, geometry, transforms, colors) = match cached {
                Some(entry) => (
                    entry.entity,
                    entry.geometry,
                    entry.transforms,
                    entry.colors,
                ),
                None => {
                    let Some(cloud) = decode_bainst01(data) else {
                        continue;
                    };
                    let transforms: Arc<[[f32; 12]]> =
                        Arc::from(decode_f32_le_rows::<12>(cloud.transforms_le));
                    if transforms.len() != cloud.count || transforms.is_empty() {
                        continue;
                    }
                    let colors: Option<Arc<[[f32; 4]]>> = cloud
                        .colors_le
                        .map(|bytes| Arc::from(decode_f32_le_rows::<4>(bytes)));
                    if colors.as_ref().is_some_and(|c| c.len() != cloud.count) {
                        continue;
                    }
                    cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert_instance_cloud(
                            key,
                            CachedInstanceCloud {
                                entity: cloud.entity,
                                geometry: cloud.geometry,
                                transforms: Arc::clone(&transforms),
                                colors: colors.clone(),
                                last_gen: frame_gen,
                            },
                        );
                    (cloud.entity, cloud.geometry, transforms, colors)
                }
            };
            let Some(entity) = snapshot.entity(entity_id) else {
                continue;
            };
            if entity.visibility & 1 == 0 {
                continue;
            }
            if !entity.transform.iter().all(|v| v.is_finite()) {
                return Err(ShimError::value("non-finite BSG1 mesh position"));
            }
            let Some(mesh) = cached_preview_mesh(
                snapshot,
                &entity,
                geometry,
                poly_map.as_ref(),
                cache,
                frame_gen,
                &mut is_vol,
            )?
            else {
                continue;
            };
            scene.instance_clouds.push(preview_raster::InstanceCloud {
                key,
                mesh,
                parent: affine_to_mat4(&entity.transform),
                transforms,
                colors,
            });
        } else if data.starts_with(b"BAPCLD02") {
            let cached = cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_point_cloud(key, frame_gen);
            let (entity_id, material, flags, points, colors) = match cached {
                Some(entry) => (
                    entry.entity,
                    entry.material,
                    entry.flags,
                    entry.points,
                    entry.colors,
                ),
                None => {
                    let Some(pc) = decode_bapcld02(data) else {
                        continue;
                    };
                    let points: Arc<[[f32; 4]]> =
                        Arc::from(decode_f32_le_rows::<4>(pc.points_le));
                    if points.len() != pc.count {
                        continue;
                    }
                    let color_attr = pc
                        .attrs
                        .iter()
                        .find(|a| a.name == "color" && matches!(a.components, 3 | 4));
                    let colors = color_attr.and_then(|attr| {
                        decode_point_cloud_colors(
                            attr.values_le,
                            attr.components as usize,
                            pc.count,
                        )
                    });
                    cache
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .insert_point_cloud(
                            key,
                            CachedPointCloud {
                                entity: pc.entity,
                                material: pc.material,
                                flags: pc.flags,
                                points: Arc::clone(&points),
                                colors: colors.clone(),
                                last_gen: frame_gen,
                            },
                        );
                    (pc.entity, pc.material, pc.flags, points, colors)
                }
            };
            let Some(entity) = snapshot.entity(entity_id) else {
                continue;
            };
            if entity.visibility & 1 == 0 || is_vol(material) {
                continue;
            }
            if !entity.transform.iter().all(|v| v.is_finite()) {
                return Err(ShimError::value("non-finite BSG1 mesh position"));
            }
            let parent = if flags & 1 != 0 {
                Mat4::IDENTITY
            } else {
                affine_to_mat4(&entity.transform)
            };
            scene.point_clouds.push(preview_raster::PointCloud {
                key,
                parent,
                points,
                colors,
            });
        }
    }

    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .end_frame(frame_gen);
    Ok(scene)
}

fn preview_frame_with_sidecar(
    snapshot: &Snapshot,
    sidecar: Option<&crate::blend_bridge::BlendSidecar>,
    cache: &Mutex<PreviewMeshCache>,
    settings: preview_raster::Settings,
    device: preview_raster::Device,
    need_depth: bool,
) -> Result<(preview_raster::Frame, preview_raster::Backend)> {
    let camera = snapshot_camera(snapshot, settings.width as u32, settings.height as u32)?;
    let scene = preview_scene_with_sidecar(snapshot, sidecar, cache)?;
    let (frame, backend) =
        preview_raster::render_scene_opts(&scene, camera, settings, device, need_depth)?;
    Ok((frame, backend))
}

fn parse_preview_mode(mode: &str) -> Result<preview_raster::Preset> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "workbench" | "solid" => Ok(preview_raster::Preset::Workbench),
        "wireframe" => Ok(preview_raster::Preset::Wireframe),
        other => Err(ShimError::invalid(format!(
            "Unknown preview preset '{other}'"
        ))),
    }
}

/// Render a preview raster directly from a BSG1 snapshot with explicit
/// settings, device selection, and optional depth output.
pub fn render_preview_raster_with_options(
    snapshot: &Snapshot,
    settings: preview_raster::Settings,
    device: preview_raster::Device,
    need_depth: bool,
) -> Result<RenderOutput> {
    let started = Instant::now();
    let preset = settings.preset;
    let (frame, backend) = preview_frame_with_sidecar(
        snapshot,
        None,
        standalone_preview_cache(),
        settings,
        device,
        need_depth,
    )?;
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    Ok(RenderOutput::from_preview(
        frame, backend, snapshot, preset, elapsed_ms,
    ))
}

/// Render a preview raster directly from a BSG1 snapshot (deterministic CPU).
pub fn render_preview_raster(
    snapshot: &Snapshot,
    mode: impl AsRef<str>,
    width: u32,
    height: u32,
) -> Result<RenderOutput> {
    let preset = parse_preview_mode(mode.as_ref())?;
    let settings = preview_raster::Settings {
        width: width as usize,
        height: height as usize,
        preset,
        ..Default::default()
    };
    render_preview_raster_with_options(snapshot, settings, preview_raster::Device::Cpu, true)
}

impl NativeEngine {
    pub fn gpu_enabled(&self) -> bool {
        self.gpu
    }
    /// Lazily toggle GPU capability for this engine (used when a GPU-capable
    /// daemon started with lazy GPU init executes an explicit GPU render).
    pub fn set_gpu_enabled(&mut self, enabled: bool) {
        self.gpu = enabled;
    }
    pub fn gpu_info_json(&self) -> Result<String> {
        let device = self.renderer.as_ref().map(|r| r.config().device.as_str());
        let backend = if !self.gpu {
            "NONE"
        } else {
            device.unwrap_or("lazy")
        };
        Ok(json!({"enabled": self.gpu, "backend": backend, "device": device}).to_string())
    }
    pub fn gpu_release(&mut self) -> Result<()> {
        self.renderer.take();
        self.preview_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        preview_raster::release_idle();
        Ok(())
    }

    /// Return `(hits, misses)` for this engine's persistent preview mesh cache.
    pub fn preview_cache_stats(&self) -> (u64, u64) {
        self.preview_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats()
    }

    pub fn release_gpu(&mut self) -> Result<()> {
        self.gpu_release()
    }
    pub fn renderer_running(&self) -> bool {
        self.renderer
            .as_ref()
            .is_some_and(|renderer| !renderer.is_closed())
    }
    pub fn renderer_pid(&self) -> Option<u32> {
        self.renderer.as_ref().and_then(LiveRenderer::worker_pid)
    }
    pub fn stop_renderer(&mut self) {
        let _ = self.gpu_release();
    }
    pub fn render_cancel(&self) {
        self.cancel.cancel();
    }
    pub fn cancel_render(&self) {
        self.render_cancel();
    }
    pub fn cancel_token(&self) -> RenderCancel {
        self.cancel.clone()
    }
    /// Whether `PreviewPolygons` have been lazily materialized for the current
    /// document sidecar.
    pub fn has_preview_polygons_loaded(&self) -> bool {
        self.doc.file.has_polygons_loaded()
            || self
                .doc
                .evaluated
                .as_ref()
                .is_some_and(|s| s.has_polygons_loaded())
            || self.doc.eval_cache.has_polygons_loaded()
    }
    /// `(retained_graph_meshes, cached_mesh_metadata_entries)` in this engine's
    /// lowering cache. `retained_graph_meshes` is always 0.
    pub fn eval_cache_mesh_counts(&self) -> (usize, usize) {
        self.doc.eval_cache.cached_mesh_counts()
    }
    /// Metadata bytes retained per mesh in this engine's lowering cache
    /// (excluding BSG1 `Snapshot` slabs).
    pub fn eval_cache_mesh_metadata_bytes(&self) -> usize {
        self.doc.eval_cache.cached_mesh_metadata_bytes()
    }
    pub fn schema_describe(
        &self,
        params: &Value,
    ) -> std::result::Result<Value, crate::engine_abi::CommandError> {
        schema_oracle::describe(params)
    }
    pub fn schema_describe_with_poll<F>(
        &self,
        params: &Value,
        poll: F,
    ) -> std::result::Result<Value, crate::engine_abi::CommandError>
    where
        F: FnOnce(&str) -> Option<String>,
    {
        schema_oracle::describe_with_poll(params, poll)
    }
    pub fn schema_search(
        &self,
        params: &Value,
    ) -> std::result::Result<Value, crate::engine_abi::CommandError> {
        schema_oracle::search(params)
    }
    /// Extract the active scene's full Blender 5.3 color-management settings
    /// (display device, view transform, look, exposure, gamma, white balance,
    /// and curve mapping).
    pub fn scene_color_settings(&self) -> crate::blend_bridge::SceneColorSettings {
        crate::blend_bridge::extract_color_settings(self.doc.file.blend())
    }

    fn preview_snapshot_and_sidecar(
        &self,
    ) -> (Arc<Snapshot>, Arc<crate::blend_bridge::BlendSidecar>) {
        if self.doc.dirty
            && let Ok(flushed) = self.doc.flush_document()
        {
            let sidecar = flushed
                .evaluated
                .as_ref()
                .map_or_else(|| Arc::clone(&flushed.file), Arc::clone);
            return (Arc::clone(&flushed.graph), sidecar);
        }
        let sidecar = self
            .doc
            .evaluated
            .as_ref()
            .map_or_else(|| Arc::clone(&self.doc.file), Arc::clone);
        (self.snapshot(), sidecar)
    }

    /// Build the world-space preview mesh preserving authored/evaluated polygon
    /// boundaries (quads and n-gons) so wireframe inking never draws internal
    /// triangulation diagonals.
    pub fn preview_mesh_polygons(&self) -> Result<Mesh> {
        let (snapshot, sidecar) = self.preview_snapshot_and_sidecar();
        preview_mesh_inner(&snapshot, Some(&sidecar))
    }

    /// Fast zero-allocation check for whether the active scene has an enabled
    /// compositor node tree (`compositor_effects`, `compositing_node_group`,
    /// or legacy `nodetree` with `use_nodes`).
    pub fn has_active_compositor(&self) -> bool {
        let Ok(scene) = self.active_scene() else {
            return false;
        };
        let Ok(val) = self.value(scene) else {
            return false;
        };
        crate::compositor::scene_has_active_compositor(val)
    }

    /// Extract the active scene's compositor node graph, or `None` when
    /// compositing is disabled or no compositor tree is bound.
    pub fn scene_compositor(&self) -> Option<crate::compositor::CompositorGraph> {
        let scene = self.active_scene().ok()?;
        let val = self.value(scene).ok()?;
        let fp = self.file_path();
        let path = (!fp.is_empty()).then(|| std::path::Path::new(fp.as_str()));
        crate::compositor::extract_scene_compositor(self.document(), val, path)
    }

    fn default_preview_device(&self) -> preview_raster::Device {
        if self.gpu_enabled() {
            preview_raster::Device::Auto
        } else {
            preview_raster::Device::Cpu
        }
    }

    pub fn render_preview(
        &self,
        settings: preview_raster::Settings,
    ) -> Result<preview_raster::Frame> {
        self.render_preview_with_device(settings, self.default_preview_device())
    }

    pub fn render_preview_with_device(
        &self,
        settings: preview_raster::Settings,
        device: preview_raster::Device,
    ) -> Result<preview_raster::Frame> {
        let (snapshot, sidecar) = self.preview_snapshot_and_sidecar();
        preview_frame_with_sidecar(
            &snapshot,
            Some(&sidecar),
            &self.preview_cache,
            settings,
            device,
            true,
        )
        .map(|(frame, _)| frame)
    }

    /// Preview with the output metadata and helpers needed by render.frame.
    pub fn render_preview_output(
        &self,
        settings: preview_raster::Settings,
    ) -> Result<RenderOutput> {
        self.render_preview_output_opts(settings, self.default_preview_device(), true)
    }

    pub fn render_preview_output_with_device(
        &self,
        settings: preview_raster::Settings,
        device: preview_raster::Device,
    ) -> Result<RenderOutput> {
        self.render_preview_output_opts(settings, device, true)
    }

    pub fn render_preview_output_opts(
        &self,
        settings: preview_raster::Settings,
        device: preview_raster::Device,
        need_depth: bool,
    ) -> Result<RenderOutput> {
        let started = Instant::now();
        let (snapshot, sidecar) = self.preview_snapshot_and_sidecar();
        let preset = settings.preset;
        let (frame, backend) = preview_frame_with_sidecar(
            &snapshot,
            Some(&sidecar),
            &self.preview_cache,
            settings,
            device,
            need_depth,
        )?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(RenderOutput::from_preview(
            frame, backend, &snapshot, preset, elapsed_ms,
        ))
    }
    pub fn render_preview_named(
        &self,
        mode: impl AsRef<str>,
        width: u32,
        height: u32,
    ) -> Result<RenderOutput> {
        let preset = parse_preview_mode(mode.as_ref())?;
        let settings = preview_raster::Settings {
            width: width as usize,
            height: height as usize,
            preset,
            ..Default::default()
        };
        self.render_preview_output(settings)
    }
    pub fn render_workbench(&self, width: u32, height: u32) -> Result<RenderOutput> {
        self.render_preview_named("workbench", width, height)
    }
    pub fn render_wireframe(&self, width: u32, height: u32) -> Result<RenderOutput> {
        self.render_preview_named("wireframe", width, height)
    }
    pub fn live_renderer(&mut self, config: LiveConfig) -> Result<&LiveRenderer> {
        if !self.gpu && !config.device.eq_ignore_ascii_case("CPU") {
            return Err(ShimError::invalid(
                "GPU rendering is disabled for this session",
            ));
        }
        if self
            .renderer
            .as_ref()
            .is_none_or(|live| !live.is_compatible(&config).unwrap_or(false))
        {
            self.renderer = Some(LiveRenderer::start(&self.store, config)?);
        }
        Ok(self.renderer.as_ref().unwrap())
    }
    #[allow(clippy::too_many_arguments)]
    fn render_cycles_inner<F, P, O>(
        &mut self,
        snapshot: Arc<Snapshot>,
        config: LiveConfig,
        timeout: Duration,
        started: Instant,
        mut cancelled: F,
        mut progress: P,
        while_rendering: O,
    ) -> Result<LiveFrame>
    where
        F: FnMut() -> bool,
        P: FnMut(&LiveFrame),
        O: FnOnce(&mut Self) -> Result<()>,
    {
        if !self.gpu && !config.device.eq_ignore_ascii_case("CPU") {
            return Err(ShimError::invalid(
                "GPU rendering is disabled for this session",
            ));
        }
        let target = *config
            .samples
            .last()
            .ok_or_else(|| ShimError::value("missing sample milestone"))?;
        let compatible = self
            .renderer
            .as_ref()
            .is_some_and(|live| live.is_compatible(&config).unwrap_or(false));
        if !compatible {
            self.renderer = Some(LiveRenderer::start_idle(&self.store, config.clone())?);
        }
        let rendered = Arc::clone(&snapshot);
        let request_id = self.renderer.as_ref().unwrap().submit_render_with_linear(
            snapshot,
            config.width,
            config.height,
            config.samples.clone(),
            config.denoise,
            config.need_linear,
        )?;
        while_rendering(self)?;
        let cancel = self.cancel_token();
        let start = cancel.counter();
        let result: Result<LiveFrame> = {
            let live = self.renderer.as_ref().unwrap();
            loop {
                if start != cancel.counter() || cancelled() {
                    break Err(ShimError::invalid("The render was cancelled"));
                }
                let left = timeout.saturating_sub(started.elapsed());
                if left.is_zero() {
                    break Err(ShimError::invalid("live frame timed out"));
                }
                match live.recv_request_timeout(request_id, left.min(Duration::from_millis(50))) {
                    Ok(frame) => {
                        progress(&frame);
                        if frame.samples_done >= target {
                            break Ok(frame);
                        }
                    }
                    Err(error) if error.to_string() == "timed out waiting for live frame" => {
                        continue;
                    }
                    Err(error) => break Err(error.into()),
                }
            }
        };
        match result {
            Ok(frame) => {
                if let Some(live) = &self.renderer {
                    self.shader_limits().observe(live, &rendered);
                }
                Ok(frame)
            }
            Err(error) => {
                let cancelled_error = error.message == "The render was cancelled";
                if self.renderer.as_ref().is_some_and(LiveRenderer::is_closed) || !cancelled_error {
                    self.renderer.take();
                }
                Err(error)
            }
        }
    }
    /// Wait for the final milestone of a render of the current snapshot.
    pub fn render_cycles(
        &mut self,
        config: LiveConfig,
        timeout: Duration,
        progress: impl FnMut(&LiveFrame),
    ) -> Result<LiveFrame> {
        let started = Instant::now();
        let snapshot = self.snapshot();
        self.render_cycles_inner(snapshot, config, timeout, started, || false, progress, |_| Ok(()))
    }
    /// Convenience wrapper around [`NativeEngine::render_cycles`] returning
    /// encoded output metadata and pixels.
    pub fn render_cycles_output(
        &mut self,
        config: LiveConfig,
        timeout: Duration,
        progress: impl FnMut(&LiveFrame),
    ) -> Result<RenderOutput> {
        self.render_cycles_output_cancellable(config, timeout, || false, progress)
    }
    /// Like [`Self::render_cycles_output`], also polling `cancelled` on each wait slice.
    /// Render one-shot Cycles AOV passes via `ba-cycles-worker --aovs` and
    /// return the raw OpenEXR bytes containing all requested pass channels.
    #[allow(clippy::too_many_arguments)]
    pub fn render_cycles_aov_exr(
        &self,
        worker: &std::path::Path,
        width: u32,
        height: u32,
        samples: u32,
        device: &str,
        denoise: bool,
        aovs: &[&str],
    ) -> Result<Vec<u8>> {
        if aovs.is_empty() {
            return Err(ShimError::invalid("at least one AOV pass is required"));
        }
        if !self.gpu && !device.eq_ignore_ascii_case("CPU") {
            return Err(ShimError::invalid(
                "GPU rendering is disabled for this session",
            ));
        }
        let snapshot = self.snapshot();
        let mut scene = crate::scene::rebuild(&snapshot)?;
        scene.render.width = width;
        scene.render.height = height;
        scene.render.samples = samples.max(1);
        let built = scene
            .build()
            .map_err(|e| ShimError::value(format!("AOV snapshot build failed: {e}")))?;
        let staged = crate::cycles_live::StagedInput::create(&built)?;
        let dir = tempfile::tempdir()?;
        let out_exr = dir.path().join("aovs.exr");
        let mut cmd = std::process::Command::new(worker);
        cmd.arg("--scene")
            .arg(&staged.bsg)
            .arg("--arena")
            .arg(&staged.arena)
            .args(["--device", device, "--aovs", &aovs.join(",")])
            .arg("--out-exr")
            .arg(&out_exr);
        if denoise {
            cmd.arg("--oidn");
        }
        let output = cmd.output()?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(ShimError::value(format!(
                "ba-cycles-worker --aovs failed: {}",
                stderr.trim()
            )));
        }
        self.shader_limits()
            .observe_stderr(&output.stderr, &snapshot, worker);
        Ok(std::fs::read(&out_exr)?)
    }

    fn shader_limits(&self) -> std::sync::MutexGuard<'_, crate::shader_limits::Ledger> {
        self.shader_limits.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Warnings for materials over a fixed Cycles shader limit in the renders since the last
    /// call (see [`crate::shader_limits`]).
    pub fn take_shader_limit_warnings(&self) -> Vec<String> {
        self.shader_limits().take_warnings(|| self.material_names())
    }

    /// The same for the current scene when another machine renders it.
    pub fn remote_shader_limit_warnings(&self, worker: &std::path::Path) -> Vec<String> {
        self.shader_limits().check(&self.snapshot(), worker);
        self.take_shader_limit_warnings()
    }

    /// Material names by their ID in [`Self::snapshot`].
    pub fn material_names(&self) -> HashMap<ba_scene_graph::Id, String> {
        let evaluated = self.doc.evaluated.iter().flat_map(|s| s.material_names());
        self.doc.file.material_names().chain(evaluated).collect()
    }

    pub fn render_cycles_output_cancellable(
        &mut self,
        config: LiveConfig,
        timeout: Duration,
        cancelled: impl FnMut() -> bool,
        progress: impl FnMut(&LiveFrame),
    ) -> Result<RenderOutput> {
        let started = Instant::now();
        let snapshot = self.snapshot();
        let frame = self.render_cycles_inner(
            Arc::clone(&snapshot),
            config,
            timeout,
            started,
            cancelled,
            progress,
            |_| Ok(()),
        )?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(RenderOutput::from_live(frame, &snapshot, elapsed_ms))
    }

    /// Submit `snapshot` to the persistent Cycles worker, immediately invoke
    /// `while_rendering(self)` on the CPU (for example to evaluate frame N+1
    /// while the GPU path-traces frame N), then wait for `snapshot` to finish.
    pub fn render_cycles_snapshot_overlapping(
        &mut self,
        snapshot: Arc<Snapshot>,
        config: LiveConfig,
        timeout: Duration,
        cancelled: impl FnMut() -> bool,
        progress: impl FnMut(&LiveFrame),
        while_rendering: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<RenderOutput> {
        let started = Instant::now();
        let frame = self.render_cycles_inner(
            Arc::clone(&snapshot),
            config,
            timeout,
            started,
            cancelled,
            progress,
            while_rendering,
        )?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        Ok(RenderOutput::from_live(frame, &snapshot, elapsed_ms))
    }
}

/// Transform a BSG1 affine (rows `[a b c x; d e f y; g h i z]`) point.
fn transform_point(affine: &[f32; 12], point: [f32; 3]) -> Vec3 {
    let [x, y, z] = point;
    Vec3::new(
        affine[0] * x + affine[1] * y + affine[2] * z + affine[3],
        affine[4] * x + affine[5] * y + affine[6] * z + affine[7],
        affine[8] * x + affine[9] * y + affine[10] * z + affine[11],
    )
}

fn affine_columns(affine: &[f32; 12]) -> [Vec3; 3] {
    [
        Vec3::new(affine[0], affine[4], affine[8]),
        Vec3::new(affine[1], affine[5], affine[9]),
        Vec3::new(affine[2], affine[6], affine[10]),
    ]
}

/// True when a BSG1 material graph contains only Cycles volume closures
/// (`BACL0001` / `BACL0002` with kind 1..=3: absorption, scatter, principled
/// volume) and no surface shader, such as a fog/haze domain box.
fn is_volume_only_material(snapshot: &Snapshot, material_id: ba_scene_graph::Id) -> bool {
    if material_id == [0; 16] {
        return false;
    }
    let Some(graph) = snapshot.material(material_id) else {
        return false;
    };
    let Some(root_link) = graph
        .links
        .iter()
        .find(|link| link.dst == 0 && link.inlet == "surface")
    else {
        return false;
    };
    let mut stack = vec![root_link.src];
    let mut seen = std::collections::HashSet::new();
    let mut saw_volume = false;
    while let Some(node_id) = stack.pop() {
        if !seen.insert(node_id) {
            continue;
        }
        let Some(node) = graph.nodes.get(&node_id) else {
            return false;
        };
        match node.ty {
            "add_closure" | "mix_closure" => {
                let mut pushed = false;
                for link in &graph.links {
                    if link.dst == node_id && matches!(link.inlet, "closure1" | "closure2") {
                        stack.push(link.src);
                        pushed = true;
                    }
                }
                if !pushed {
                    return false;
                }
            }
            "emission" => {
                let is_volume_marker = graph
                    .links
                    .iter()
                    .find(|l| l.dst == node_id && l.inlet == "color")
                    .and_then(|l| graph.nodes.get(&l.src))
                    .and_then(|tex| tex.params.get("filename").or_else(|| tex.params.get("image")))
                    .and_then(|val| match val {
                        ba_scene_graph::shader::Value::Asset(h) => snapshot
                            .bytes(*h)
                            .or_else(|| snapshot.asset(h[..16].try_into().ok()?)),
                        _ => None,
                    })
                    .is_some_and(|bytes| {
                        bytes.len() >= 12
                            && (bytes.starts_with(b"BACL0001") || bytes.starts_with(b"BACL0002"))
                            && matches!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 1..=3)
                    });
                if is_volume_marker {
                    saw_volume = true;
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
    saw_volume
}

fn entity_slot_ids(
    snapshot: &Snapshot,
    entity: &ba_scene_graph::Entity,
    mesh_slots: &[ba_scene_graph::Id],
) -> Vec<ba_scene_graph::Id> {
    if entity.override_slots != ba_scene_graph::NULL
        && let Some(bytes) = snapshot.bytes(entity.override_slots)
    {
        return bytes
            .as_chunks::<16>()
            .0
            .iter()
            .enumerate()
            .map(|(i, slot)| {
                if *slot != [0; 16] {
                    *slot
                } else {
                    mesh_slots.get(i).copied().unwrap_or([0; 16])
                }
            })
            .collect();
    }
    mesh_slots.to_vec()
}

fn preview_mesh_inner(
    snapshot: &Snapshot,
    sidecar: Option<&crate::blend_bridge::BlendSidecar>,
) -> Result<Mesh> {
    let mut mesh = Mesh::default();
    let mut volume_cache: std::collections::HashMap<ba_scene_graph::Id, bool> =
        std::collections::HashMap::new();
    let mut is_vol = |mat_id: ba_scene_graph::Id| -> bool {
        *volume_cache
            .entry(mat_id)
            .or_insert_with(|| is_volume_only_material(snapshot, mat_id))
    };
    for entity in crate::scene::entities(snapshot) {
        // Bit 0 is camera ray visibility. Camera-hidden and indirect_only
        // objects have bit 0 clear even when diffuse/glossy/shadow bits are set.
        if entity.visibility & 1 == 0 || entity.geometry == [0; 16] {
            continue;
        }
        let Some(view) = snapshot.mesh_view(entity.geometry) else {
            continue;
        };
        if view.positions.is_empty() || view.indices.is_empty() {
            continue;
        }
        let slots = entity_slot_ids(snapshot, &entity, view.slots);
        let slot_volume: Vec<bool> = slots.iter().map(|&id| is_vol(id)).collect();
        if !slot_volume.is_empty() && slot_volume.iter().all(|&v| v) {
            continue;
        }
        let base = mesh.positions.len();
        for index in 0..view.positions.len() {
            let Some(position) = view.position(index) else {
                return Err(ShimError::value("invalid BSG1 mesh position stream"));
            };
            let world = transform_point(&entity.transform, position);
            if !world.is_finite() {
                return Err(ShimError::value("non-finite BSG1 mesh position"));
            }
            mesh.positions.push(world);
        }
        let columns = affine_columns(&entity.transform);
        let reflected = columns[0].dot(columns[1].cross(columns[2])) < 0.0;
        let corner = |vertex: usize| Corner {
            vertex,
            uv: Vec2::ZERO,
        };
        if let Some(poly) = sidecar
            .and_then(|sc| sc.polygons(entity.geometry))
            .filter(|p| p.vertex_count == view.positions.len() && p.face_offsets.len() >= 2)
        {
            let last_slot = slots.len().saturating_sub(1);
            let face_count = poly.face_offsets.len() - 1;
            for face_idx in 0..face_count {
                let Ok(start) = usize::try_from(poly.face_offsets[face_idx]) else {
                    continue;
                };
                let Ok(end) = usize::try_from(poly.face_offsets[face_idx + 1]) else {
                    continue;
                };
                if end < start + 3 || end > poly.corner_verts.len() {
                    continue;
                }
                let material = (poly
                    .material_indices
                    .get(face_idx)
                    .copied()
                    .unwrap_or(0)
                    .max(0) as usize)
                    .min(last_slot) as u32;
                if slot_volume.get(material as usize).copied().unwrap_or(false) {
                    continue;
                }
                let mut corners: Vec<Corner> = Vec::with_capacity(end - start);
                let mut valid = true;
                for &v in &poly.corner_verts[start..end] {
                    let Ok(v_idx) = usize::try_from(v) else {
                        valid = false;
                        break;
                    };
                    if v_idx >= view.positions.len() {
                        valid = false;
                        break;
                    }
                    corners.push(corner(base + v_idx));
                }
                if !valid || corners.len() < 3 {
                    continue;
                }
                if reflected {
                    corners.reverse();
                }
                let smooth = poly.sharp_face.get(face_idx).is_none_or(|&sharp| !sharp);
                mesh.faces.push(Face {
                    corners,
                    material,
                    smooth,
                });
            }
            continue;
        }
        for tri in 0..view.indices.len() {
            let Some([a, b, c]) = view.triangle(tri) else {
                return Err(ShimError::value("invalid BSG1 mesh triangle stream"));
            };
            let mut indices = [a, b, c];
            if reflected {
                indices.swap(1, 2);
            }
            if indices.iter().any(|&i| i as usize >= view.positions.len()) {
                return Err(ShimError::value("BSG1 mesh index out of range"));
            }
            let ia = base + indices[0] as usize;
            let ib = base + indices[1] as usize;
            let ic = base + indices[2] as usize;
            if ia == ib || ib == ic || ia == ic {
                continue;
            }
            let material = view
                .tri_material
                .get(tri)
                .map(|row| u32::from_le_bytes(*row))
                .unwrap_or(0);
            if slot_volume.get(material as usize).copied().unwrap_or(false) {
                continue;
            }
            let smooth = view.tri_flags.get(tri).is_none_or(|flag| flag & 1 != 0);
            mesh.faces.push(Face {
                corners: vec![corner(ia), corner(ib), corner(ic)],
                material,
                smooth,
            });
        }
    }
    Ok(mesh)
}

/// Convert the visible BSG1 mesh instances of `snapshot` into a bmesh for
/// deterministic preview rasterization. Instances are already world-space.
pub fn preview_mesh(snapshot: &Snapshot) -> Result<Mesh> {
    preview_mesh_inner(snapshot, None)
}

fn snapshot_camera(snapshot: &Snapshot, width: u32, height: u32) -> Result<Camera> {
    let settings = snapshot.render_settings();
    let root = snapshot.root_record();
    let camera_id = if snapshot.camera(settings.camera).is_some() {
        settings.camera
    } else {
        crate::scene::ids(snapshot, root.cameras)
            .next()
            .ok_or_else(|| ShimError::value("The scene has no active camera"))?
    };
    let camera = snapshot
        .camera(camera_id)
        .ok_or_else(|| ShimError::value("The scene has no active camera"))?;
    let entity = snapshot
        .entity(camera.entity)
        .or_else(|| snapshot.entity(camera_id))
        .ok_or_else(|| ShimError::value("The scene camera object is missing"))?;
    let affine = entity.transform;
    if !affine.iter().all(|v| v.is_finite()) {
        return Err(ShimError::value(
            "The scene camera has a non-finite transform",
        ));
    }
    let columns = affine_columns(&affine);
    let eye = Vec3::new(affine[3], affine[7], affine[11]);
    let forward = (-columns[2]).normalize_or_zero();
    let up = columns[1].normalize_or_zero();
    if forward.length_squared() <= 1e-12
        || up.length_squared() <= 1e-12
        || forward.cross(up).length_squared() <= 1e-12
    {
        return Err(ShimError::value("The scene camera has an invalid basis"));
    }
    let target = eye + forward;
    let near = if camera.near.is_finite() && camera.near > 0.0 {
        camera.near
    } else {
        0.01
    };
    let far = if camera.far.is_finite() && camera.far > near {
        camera.far
    } else {
        near + 1000.0
    };
    let aspect_x = if settings.aspect[0].is_finite() && settings.aspect[0] > 0.0 {
        settings.aspect[0]
    } else {
        1.0
    };
    let aspect_y = if settings.aspect[1].is_finite() && settings.aspect[1] > 0.0 {
        settings.aspect[1]
    } else {
        1.0
    };
    let pixel_w = width as f32 * aspect_x;
    let pixel_h = height as f32 * aspect_y;
    let aspect = pixel_w / pixel_h;
    if !aspect.is_finite() || aspect <= 0.0 {
        return Err(ShimError::value("invalid render aspect"));
    }
    if camera.fit > 2 {
        return Err(ShimError::value("invalid camera sensor_fit"));
    }
    let horizontal = camera.fit == 1 || (camera.fit == 0 && pixel_w >= pixel_h);
    let viewfac = if horizontal { pixel_w } else { pixel_h };
    let projection = match camera.projection {
        1 => {
            if !camera.lens_mm.is_finite()
                || camera.lens_mm <= 0.0
                || !camera.sensor_x_mm.is_finite()
                || camera.sensor_x_mm <= 0.0
                || !camera.sensor_y_mm.is_finite()
                || camera.sensor_y_mm <= 0.0
            {
                return Err(ShimError::value("invalid perspective camera optics"));
            }
            let sensor = if camera.fit == 2 {
                camera.sensor_y_mm
            } else {
                camera.sensor_x_mm
            };
            let tangent = sensor / (2.0 * camera.lens_mm);
            let vertical_tangent = if horizontal {
                tangent / aspect
            } else {
                tangent
            };
            let fov = 2.0 * vertical_tangent.atan();
            if !fov.is_finite() || fov <= 0.0 || fov >= std::f32::consts::PI {
                return Err(ShimError::value("invalid perspective camera field of view"));
            }
            Projection::Perspective { vertical_fov: fov }
        }
        2 => {
            if !camera.ortho_scale.is_finite() || camera.ortho_scale <= 0.0 {
                return Err(ShimError::value("invalid orthographic camera scale"));
            }
            // Blender BKE_camera_params_compute_viewplane:
            // pixsize = ortho_scale / viewfac; full height = pixel_h * pixsize.
            let extent = camera.ortho_scale * (pixel_h / viewfac);
            Projection::Orthographic { height: extent }
        }
        other => {
            return Err(ShimError::value(format!(
                "Unsupported BSG1 camera projection {other}"
            )));
        }
    };
    let shift_x = if camera.shift_x.is_finite() {
        camera.shift_x * (viewfac / pixel_w)
    } else {
        0.0
    };
    let shift_y = if camera.shift_y.is_finite() {
        camera.shift_y * (viewfac / pixel_h)
    } else {
        0.0
    };
    Ok(Camera {
        eye,
        target,
        up,
        projection,
        near,
        far,
        shift: Vec2::new(shift_x, shift_y),
        pixel_aspect: aspect_x / aspect_y,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::ResetSpec;

    #[test]
    fn preview_uses_the_published_world_space_mesh() -> Result<()> {
        let bytes = ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()?;
        let engine = NativeEngine::from_bytes(&bytes)?;
        let mesh = preview_mesh(&engine.snapshot())?;
        assert_eq!(mesh.faces.len(), 12);
        let settings = preview_raster::Settings {
            width: 96,
            height: 64,
            ..Default::default()
        };
        let clay = engine.render_preview(settings)?;
        let wire = engine.render_preview(preview_raster::Settings {
            preset: preview_raster::Preset::Wireframe,
            ..settings
        })?;
        assert!(clay.depth.iter().any(|z| z.is_finite()));
        assert_ne!(clay.rgba, wire.rgba);
        let named = engine.render_workbench(48, 32)?;
        assert_eq!((named.width, named.height), (48, 32));
        assert_eq!(named.rgba.len(), 48 * 32 * 4);
        assert_eq!(named.engine, "workbench");
        assert_eq!(named.revision, engine.snapshot().revision());
        Ok(())
    }

    #[test]
    fn render_output_encodes_and_writes_png() -> Result<()> {
        let output = RenderOutput {
            width: 2,
            height: 2,
            rgba: vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 10, 20, 30, 128,
            ],
            depth: vec![1.0; 4],
            linear: Vec::new(),
            frame: 3,
            revision: 7,
            samples: 4,
            render_ms: 1.5,
            elapsed_ms: 2.5,
            engine: "CYCLES".to_owned(),
            preview_backend: None,
        };
        let png = output.to_png()?;
        assert_eq!(&png[..8], &[137u8, 80, 78, 71, 13, 10, 26, 10][..]);
        let decoded = image::load_from_memory(&png)
            .map_err(|e| ShimError::value(e.to_string()))?
            .to_rgba8();
        assert_eq!((decoded.width(), decoded.height()), (2, 2));
        assert_eq!(decoded.into_raw(), output.rgba);
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("still.png");
        assert_eq!(output.write_png(&path)?, png.len() as u64);
        assert_eq!(std::fs::read(&path)?, png);
        Ok(())
    }

    #[test]
    fn quad_wireframe_draws_zero_internal_diagonal_edges() -> Result<()> {
        use crate::dom::Kind;
        // Author a single 2x2 quad facing an orthographic camera at (0, 0, 5).
        let bytes = ResetSpec {
            factory: false,
            ..Default::default()
        }
        .encode()?;
        let mut engine = NativeEngine::from_bytes(&bytes)?;
        let scene = engine.active_scene()?;
        let cam_data = engine.create(Kind::Camera, "Camera")?;
        let cam = engine.create_object("Camera", Some(cam_data))?;
        engine.set_ptr(scene, "camera", Some(cam))?;
        let mesh = engine.create(Kind::Mesh, "Quad")?;
        let quad = Mesh {
            positions: vec![
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(1.0, 1.0, 0.0),
                Vec3::new(-1.0, 1.0, 0.0),
            ],
            faces: vec![Face::new([0, 1, 2, 3])],
            ..Default::default()
        };
        engine.bmesh_write(mesh, &quad)?;
        let _obj = engine.create_object("Quad", Some(mesh))?;
        engine.set_vec(cam, "location", &[0.0, 0.0, 5.0])?;
        engine.set_vec(cam, "rotation_euler", &[0.0, 0.0, 0.0])?;
        engine.set_str(cam_data, "type", "ORTHO")?;
        engine.set_f64(cam_data, "ortho_scale", 4.0)?;

        // Evaluated preview polygon mesh must preserve the single 4-corner quad!
        let poly = engine.preview_mesh_polygons()?;
        assert_eq!(poly.faces.len(), 1);
        assert_eq!(poly.faces[0].corners.len(), 4);

        let settings = preview_raster::Settings {
            width: 64,
            height: 64,
            preset: preview_raster::Preset::Wireframe,
            ..Default::default()
        };
        let frame = engine.render_preview(settings)?;
        // Outer boundary at x=16, y=32 is inked; center (32, 32) on the diagonal is clay, NOT ink!
        assert_eq!(frame.rgba[32 * 64 + 16][..3], settings.ink);
        assert_ne!(
            frame.rgba[32 * 64 + 32][..3],
            settings.ink,
            "quad interior diagonal must not be inked"
        );
        Ok(())
    }

    #[test]
    fn camera_shift_and_ortho_sensor_fit_match_blender_viewplane() -> Result<()> {
        use crate::dom::Kind;
        let bytes = ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()?;
        let mut engine = NativeEngine::from_bytes(&bytes)?;
        let cam = engine.find(Kind::Object, "Camera")?;
        engine.set_vec(cam, "location", &[0.0, 0.0, 5.0])?;
        engine.set_vec(cam, "rotation_euler", &[0.0, 0.0, 0.0])?;
        let cam_data = engine.find(Kind::Camera, "Camera")?;
        engine.set_str(cam_data, "type", "ORTHO")?;
        engine.set_f64(cam_data, "ortho_scale", 4.0)?;

        // In 128x64 (2:1 landscape), HORIZONTAL gives vertical height = 2.0,
        // while VERTICAL gives vertical height = 4.0 (cube covers 4x less area!).
        engine.set_str(cam_data, "sensor_fit", "HORIZONTAL")?;
        let horiz = engine.render_preview(preview_raster::Settings {
            width: 128,
            height: 64,
            ..Default::default()
        })?;
        let horiz_hit = horiz.depth.iter().filter(|z| z.is_finite()).count();

        engine.set_str(cam_data, "sensor_fit", "VERTICAL")?;
        let vert = engine.render_preview(preview_raster::Settings {
            width: 128,
            height: 64,
            ..Default::default()
        })?;
        let vert_hit = vert.depth.iter().filter(|z| z.is_finite()).count();
        assert!(
            horiz_hit > vert_hit * 2,
            "HORIZONTAL ortho_fit ({horiz_hit} px) should zoom closer than VERTICAL ({vert_hit} px)"
        );

        // Positive shift_x shifts camera window right, so projected cube centroid moves left.
        let centroid_x = |frame: &preview_raster::Frame| -> f64 {
            let (mut sum, mut cnt) = (0usize, 0usize);
            for y in 0..frame.height {
                for x in 0..frame.width {
                    if frame.depth[y * frame.width + x].is_finite() {
                        sum += x;
                        cnt += 1;
                    }
                }
            }
            sum as f64 / cnt.max(1) as f64
        };
        let cx0 = centroid_x(&vert);
        engine.set_f64(cam_data, "shift_x", 0.25)?;
        let shifted = engine.render_preview(preview_raster::Settings {
            width: 128,
            height: 64,
            ..Default::default()
        })?;
        let cx1 = centroid_x(&shifted);
        assert!(
            cx1 < cx0 - 10.0,
            "positive shift_x should shift projected subject left: {cx0} -> {cx1}"
        );
        Ok(())
    }

    #[test]
    fn camera_hidden_and_volume_only_objects_are_not_drawn_in_preview() -> Result<()> {
        use crate::dom::Kind;
        let bytes = ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()?;
        let mut engine = NativeEngine::from_bytes(&bytes)?;
        let cube = engine.find(Kind::Object, "Cube")?;
        // Hide only camera rays (indirect_only / visible_camera = false); diffuse/shadow rays remain set!
        engine.set_bool(cube, "visible_camera", false)?;
        let hidden_snap = engine.snapshot();
        let ent = crate::scene::entities(&hidden_snap)
            .find(|e| e.geometry != [0; 16])
            .expect("cube entity present");
        assert_ne!(ent.visibility, 0, "indirect rays should still be active");
        assert_eq!(ent.visibility & 1, 0, "camera ray bit 0 must be clear");
        let frame = engine.render_preview(preview_raster::Settings {
            width: 64,
            height: 64,
            ..Default::default()
        })?;
        assert!(
            frame.depth.iter().all(|z| z.is_infinite()),
            "camera-hidden / indirect_only object must not render in preview"
        );

        // Restore camera visibility and assign a volume-only shader (fog/haze box).
        engine.set_bool(cube, "visible_camera", true)?;
        let mat = engine.create(Kind::Material, "Fog")?;
        let tree = match engine.node_tree(mat)? {
            Some(tree) => tree,
            None => engine.create_node_tree(mat, "Shader Nodetree")?,
        };
        engine.set_bool(mat, "use_nodes", true)?;
        for n in engine.nodes(tree)? {
            engine.remove_node(tree, n)?;
        }
        let vol = engine.create_node(tree, "ShaderNodeVolumeScatter", "Volume Scatter")?;
        let out = engine.create_node(tree, "ShaderNodeOutputMaterial", "Material Output")?;
        let vol_out = engine.create_output_socket(vol, "NodeSocketShader", "Volume", "Volume")?;
        let out_vol = engine.create_input_socket(out, "NodeSocketShader", "Volume", "Volume")?;
        engine.create_link(tree, vol, vol_out, out, out_vol)?;
        let cube_data = engine.find(Kind::Mesh, "Cube")?;
        engine.append_material(cube_data, mat)?;

        let vol_frame = engine.render_preview(preview_raster::Settings {
            width: 64,
            height: 64,
            ..Default::default()
        })?;
        assert!(
            vol_frame.depth.iter().all(|z| z.is_infinite()),
            "volume-only haze box must not render as solid opaque clay in preview"
        );
        Ok(())
    }

    #[test]
    fn simplify_subdivision_render_caps_subsurf_evaluation() -> Result<()> {
        use crate::dom::Kind;
        let bytes = ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()?;
        let mut engine = NativeEngine::from_bytes(&bytes)?;
        let scene = engine.active_scene()?;
        let cube = engine.find(Kind::Object, "Cube")?;
        let subsurf = engine.create_modifier(cube, "SUBSURF", "Subsurf")?;
        engine.set_i32(subsurf, "render_levels", 2)?;
        engine.set_i32(subsurf, "levels", 2)?;

        let full_poly = engine.preview_mesh_polygons()?;
        assert_eq!(full_poly.faces.len(), 6 * 16, "level 2 subsurf = 96 quads");

        engine.set_bool(scene, "render.use_simplify", true)?;
        engine.set_i32(scene, "render.simplify_subdivision_render", 1)?;
        let cap1_poly = engine.preview_mesh_polygons()?;
        assert_eq!(cap1_poly.faces.len(), 6 * 4, "simplify=1 = 24 quads");

        engine.set_i32(scene, "render.simplify_subdivision_render", 0)?;
        let cap0_poly = engine.preview_mesh_polygons()?;
        assert_eq!(cap0_poly.faces.len(), 6, "simplify=0 = 6 coarse quads");

        engine.set_bool(scene, "render.use_simplify", false)?;
        let restored_poly = engine.preview_mesh_polygons()?;
        assert_eq!(restored_poly.faces.len(), 96, "simplify off restores level 2");
        Ok(())
    }

    #[test]
    fn cached_lower_retains_no_graph_meshes_and_preserves_bsg1_parity() -> Result<()> {
        use crate::dom::Kind;
        let bytes = ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()?;
        let mut engine = NativeEngine::from_bytes(&bytes)?;
        // Upload a second distinct mesh so one stays reused while the other edits.
        let mut xyz = Vec::new();
        let mut fv = Vec::new();
        let mut fs = Vec::new();
        let n = 32usize;
        for y in 0..=n {
            for x in 0..=n {
                xyz.extend_from_slice(&[x as f32 * 0.1, y as f32 * 0.1, 0.0]);
            }
        }
        let row = (n + 1) as i32;
        for y in 0..n as i32 {
            for x in 0..n as i32 {
                let a = y * row + x;
                fv.extend_from_slice(&[a, a + 1, a + row + 1, a + row]);
                fs.push(4);
            }
        }
        engine.mesh_upload("Grid", &xyz, &fv, &fs, true)?;
        let snap1 = engine.snapshot();
        let (retained, meta_count) = engine.eval_cache_mesh_counts();
        assert_eq!(retained, 0, "CachedLower must not retain graph::Mesh");
        assert!(meta_count >= 2, "expected metadata for Cube and Grid");
        assert!(
            engine.eval_cache_mesh_metadata_bytes() < 1024,
            "metadata must stay tiny regardless of mesh vertex/triangle count"
        );
        // Standard BSG1 lowering must NOT materialize PreviewPolygons.
        assert!(!engine.has_preview_polygons_loaded());

        let geom1 = snap1
            .directory_hashes(snap1.root_record().geometry)
            .unwrap();

        // Edit an unrelated object transform and seek frame; Grid's slab hash
        // must be reused identically and match a fresh uncached lower.
        let cube = engine.find(Kind::Object, "Cube")?;
        engine.set_json(cube, "location", serde_json::json!([3.0, 1.0, -2.0]))?;
        engine.frame_set(5)?;
        let snap2 = engine.snapshot();
        assert_eq!(engine.eval_cache_mesh_counts().0, 0);
        assert!(!engine.has_preview_polygons_loaded());
        let geom2 = snap2
            .directory_hashes(snap2.root_record().geometry)
            .unwrap();
        assert_eq!(geom1, geom2, "unchanged mesh slab hashes must match exactly");

        // Save via streaming write_to and verify materialized_bytes stays cold.
        let tmp = tempfile::tempdir()?;
        let saved = tmp.path().join("scene.blend");
        let written = engine.file_save_exact(&saved)?;
        assert_eq!(written as usize, engine.document().serialized_len());
        assert!(
            !engine.document().has_materialized_bytes(),
            "file_save_exact must stream without populating materialized_bytes"
        );

        // Completely uncached lower with the same (namespace, document_id) must
        // produce the exact same BSG1 root hash and geometry directory hashes.
        let (uncached_snap, _) = crate::blend_bridge::lower_existing_blend_cached(
            engine.document(),
            std::path::Path::new("."),
            engine.doc.file.namespace(),
            engine.doc.file.document_id(),
            None,
        )
        .map_err(|e| ShimError::value(e.to_string()))?;
        assert_eq!(
            snap2.directory_hashes(snap2.root_record().geometry).unwrap(),
            uncached_snap
                .directory_hashes(uncached_snap.root_record().geometry)
                .unwrap(),
            "cached reuse geometry directory must match uncached lower"
        );
        assert_eq!(
            snap2.root(),
            uncached_snap.root(),
            "cached reuse BSG1 root must match uncached lower"
        );

        // Single-parse file_open_copy_with_home on a fresh engine sharing the
        // same factory identity must also match exact BSG1 root hash.
        let mut fresh = NativeEngine::from_bytes(&bytes)?;
        let count = fresh.file_open_copy_with_home(&saved, None)?;
        assert!(count >= 2);
        assert!(!fresh.has_preview_polygons_loaded());
        assert_eq!(fresh.eval_cache_mesh_counts().0, 0);
        assert_eq!(fresh.snapshot().root(), snap2.root());

        // Requesting preview polygons builds them lazily on demand (quads kept).
        let poly = engine.preview_mesh_polygons()?;
        assert!(engine.has_preview_polygons_loaded());
        assert_eq!(poly.faces.len(), 6 + n * n);
        assert!(poly.faces.iter().all(|f| f.corners.len() == 4));
        Ok(())
    }

    #[test]
    fn preview_output_records_actual_backend() -> Result<()> {
        let bytes = crate::dom::ResetSpec {
            factory: true,
            ..Default::default()
        }
        .encode()?;
        let engine = NativeEngine::from_bytes(&bytes)?;
        let settings = preview_raster::Settings {
            width: 64,
            height: 48,
            ..Default::default()
        };
        let cpu = engine.render_preview_output_opts(settings, preview_raster::Device::Cpu, false)?;
        assert_eq!(cpu.preview_backend, Some(preview_raster::Backend::Cpu));
        assert!(cpu.depth.is_empty(), "need_depth=false must skip depth buffer");
        if preview_raster::gpu_available() {
            let gpu =
                engine.render_preview_output_opts(settings, preview_raster::Device::Gpu, false)?;
            assert_eq!(gpu.preview_backend, Some(preview_raster::Backend::Gpu));
            assert!(gpu.depth.is_empty(), "need_depth=false must skip GPU depth readback");
        }
        Ok(())
    }
}
