//! Scene-owned pixels. Only bound images are interned into the worker snapshot.
use super::*;
use ba_imaging::texture::{self as cpu, Lighting, Photo, Region};
use ba_data_abi::scene_graph::shader::Value;
use glam::{Vec2, Vec3};
use image::RgbaImage;

#[derive(Clone)]
pub(super) struct Image {
    pub(super) name: String,
    pub(super) space: String,
    pub(super) alpha: String,
    pub(super) pixels: Pixels,
}
#[derive(Clone)]
pub(super) enum Pixels {
    Byte(RgbaImage),
    Float(u32, u32, Vec<f32>),
    Tiles(Vec<(u32, u32)>),
}

fn image(d: &Document, id: u32) -> Result<&Image> {
    d.textures
        .images
        .get(id as usize)
        .ok_or_else(|| invalid("unknown image"))
}

fn store(d: &mut Document, im: Image, out: NonNull<u32>) -> Result {
    if !matches!(im.alpha.as_str(), "straight" | "premul" | "none" | "auto") {
        return Err(invalid("expected straight, premul, none or auto"));
    }
    let id = u32::try_from(d.textures.images.len()).map_err(engine)?;
    d.textures.images.push(im);
    // SAFETY: checked output borrowed for this call.
    unsafe { out.write(id) };
    Ok(())
}

fn count(w: u32, h: u32) -> Result<usize> {
    if w == 0 || h == 0 {
        return Err(invalid("empty image"));
    }
    (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| invalid("image size overflow"))
}
macro_rules! upload {
    ($func:ident,$engine_fn:path,$t:ty,$make:expr) => {
        /// # Safety
        /// rgba contains width * height * 4 components; strings and output as in baku.h.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $func(
            scene: u64,
            name: *const c_char,
            w: u32,
            h: u32,
            rgba: *const $t,
            space: *const c_char,
            alpha: *const c_char,
            out: *mut u32,
        ) -> BaStatus {
            if crate::engine::is_engine_scene(scene) {
                return boundary(|| {
                    let out = pointer(out)?;
                    let data = unsafe { slice(rgba, count(w, h)?)? };
                    let name = unsafe { text(name)? };
                    let space = unsafe { text(space)? };
                    let alpha = unsafe { text(alpha)? };
                    let id = crate::engine::with_engine(scene, |ctx| {
                        let existing = ctx.engine.items(ba_core::dom::Kind::Image);
                        for image in existing {
                            ctx.intern_image(image);
                        }
                        $engine_fn(ctx, &name, w, h, data, &space, &alpha)
                    })?;
                    unsafe { out.write(id) };
                    Ok(())
                });
            }
            film::edit(scene, |d| unsafe {
                let out = pointer(out)?;
                let data = slice(rgba, count(w, h)?)?;
                let pixels: Result<Pixels> = ($make)(w, h, data);
                store(
                    d,
                    Image {
                        name: text(name)?,
                        space: text(space)?,
                        alpha: text(alpha)?,
                        pixels: pixels?,
                    },
                    out,
                )
            })
        }
    };
}
upload!(
    ba_image_from_rgba8,
    crate::engine::shader_ops::image_from_rgba8,
    u8,
    |w, h, data: &[u8]| Ok(Pixels::Byte(
        RgbaImage::from_raw(w, h, data.to_vec()).unwrap()
    ))
);
upload!(
    ba_image_from_rgba32f,
    crate::engine::shader_ops::image_from_rgba32f,
    f32,
    |w, h, data: &[f32]| {
        if !data.iter().all(|v| v.is_finite()) {
            return Err(invalid("nonfinite pixel"));
        }
        Ok(Pixels::Float(w, h, data.to_vec()))
    }
);

/// # Safety
/// See baku.h for string and output lifetimes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_image_load(
    scene: u64,
    path: *const c_char,
    space: *const c_char,
    alpha: *const c_char,
    out: *mut u32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let out = pointer(out)?;
            let path = unsafe { text(path)? };
            let space = unsafe { text(space)? };
            let alpha = unsafe { text(alpha)? };
            let id = crate::engine::with_engine(scene, |ctx| {
                let existing = ctx.engine.items(ba_core::dom::Kind::Image);
                for image in existing {
                    ctx.intern_image(image);
                }
                crate::engine::shader_ops::image_load(ctx, &path, &space, &alpha)
            })?;
            unsafe { out.write(id) };
            Ok(())
        });
    }
    film::edit(scene, |d| unsafe {
        let name = path_text(path)?;
        let mut img = image::ImageReader::open(&name)
            .map_err(io)?
            .with_guessed_format()
            .map_err(io)?
            .into_decoder()
            .map_err(engine)?;
        use image::ImageDecoder;
        let orientation = img.orientation().map_err(engine)?;
        let mut img = image::DynamicImage::from_decoder(img).map_err(engine)?;
        img.apply_orientation(orientation);
        let pixels = if img.color().bits_per_pixel() > u16::from(img.color().channel_count()) * 8 {
            Pixels::Float(img.width(), img.height(), img.into_rgba32f().into_raw())
        } else {
            Pixels::Byte(img.into_rgba8())
        };
        store(
            d,
            Image {
                name,
                space: text(space)?,
                alpha: text(alpha)?,
                pixels,
            },
            pointer(out)?,
        )
    })
}

/// # Safety
/// tiles points to n (tile number, image ID) pairs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_image_udim(
    scene: u64,
    name: *const c_char,
    tiles: *const [u32; 2],
    n: usize,
    space: *const c_char,
    alpha: *const c_char,
    out: *mut u32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            Err(engine(
                "UDIM images are not supported on direct engine scenes",
            ))
        });
    }
    film::edit(scene, |d| unsafe {
        let mut tiles: Vec<_> = slice(tiles, n)?.iter().map(|&[t, id]| (t, id)).collect();
        tiles.sort_unstable();
        if u32::try_from(n).is_err() || n == 0 || tiles.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(invalid("expected distinct UDIM tiles"));
        }
        for &(tile, id) in &tiles {
            if !(1001..=i32::MAX as u32).contains(&tile)
                || matches!(image(d, id)?.pixels, Pixels::Tiles(_))
            {
                return Err(invalid("invalid or nested UDIM tile"));
            }
        }
        store(
            d,
            Image {
                name: text(name)?,
                space: text(space)?,
                alpha: text(alpha)?,
                pixels: Pixels::Tiles(tiles),
            },
            pointer(out)?,
        )
    })
}

fn bind(
    d: &mut Document,
    mat: u32,
    id: u32,
    node: Option<u32>,
    channel: u32,
    strength: f32,
) -> Result {
    use std::borrow::Cow;
    let mut g = shader::graph(d, mat)?.clone();
    let im = image(d, id)?;
    let default = [(0, id)];
    let tiles = match &im.pixels {
        Pixels::Tiles(ts) => ts.as_slice(),
        _ => &default,
    };
    let mut header = Vec::new();
    if im.alpha == "none" {
        header.extend(b"BAALPH01");
        header.extend(3u32.to_le_bytes());
    }
    header.extend(b"BARGBA01");
    header.extend((tiles.len() as u32).to_le_bytes());
    let mut parts = vec![Cow::Owned(header)];
    for &(tile, index) in tiles {
        let (w, h, size, bytes) = match &d.textures.images[index as usize].pixels {
            Pixels::Byte(img) => (
                img.width(),
                img.height(),
                1u32,
                Cow::Borrowed(img.as_raw().as_slice()),
            ),
            Pixels::Float(w, h, data) => {
                #[cfg(target_endian = "little")]
                // SAFETY: all f32 bits are initialized, bytes require no alignment.
                let bytes = Cow::Borrowed(unsafe {
                    std::slice::from_raw_parts(
                        data.as_ptr().cast::<u8>(),
                        std::mem::size_of_val(data.as_slice()),
                    )
                });
                #[cfg(target_endian = "big")]
                let bytes = Cow::Owned(data.iter().flat_map(|f| f.to_le_bytes()).collect());
                (*w, *h, 4, bytes)
            }
            Pixels::Tiles(_) => return Err(invalid("nested tile")),
        };
        parts.push(Cow::Owned(
            [tile, w, h, size]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
        ));
        parts.push(bytes);
    }
    let space = im.space.clone();
    let alpha = if im.alpha == "none" {
        "auto".to_owned()
    } else {
        im.alpha.clone()
    };
    if let Some(key) = node
        && !g.nodes.get(&key).is_some_and(|n| {
            n.ty == "image_texture" || (n.ty == "environment_texture" && tiles[0].0 == 0)
        })
    {
        return Err(invalid(
            "expected image texture or single environment image",
        ));
    }
    let hash = d.textures.assets.intern_encoded(parts).map_err(engine)?;
    let key = if let Some(key) = node {
        shader::set(&mut g, key, "filename", Value::Asset(hash))?;
        key
    } else {
        let key = physical::map_node(&mut g, hash, channel, strength).map_err(engine)?;
        if channel != 1 && strength != 1. {
            let target = g.links.last().unwrap().clone();
            let scale = shader::add(&mut g, "vector_math")?;
            shader::set(&mut g, scale, "math_type", Value::Enum("scale".into()))?;
            shader::set(&mut g, scale, "scale", Value::F32(strength))?;
            shader::link(&mut g, key, "color", scale, "vector1")?;
            shader::link(&mut g, scale, "vector", target.dst, target.inlet)?;
        }
        key
    };
    shader::set(&mut g, key, "colorspace", Value::Str(space))?;
    shader::set(&mut g, key, "alpha_type", Value::Enum(alpha))?;
    d.textures.graphs.insert(mat as usize, g);
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "C" fn ba_shader_set_image_id(scene: u64, mat: u32, node: u32, id: u32) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::shader_ops::shader_set_image_id(ctx, mat, node, id)
            })
        });
    }
    film::edit(scene, |d| bind(d, mat, id, Some(node), 0, 1.))
}
#[unsafe(no_mangle)]
pub extern "C" fn ba_scene_map_image(
    scene: u64,
    mat: u32,
    channel: u32,
    id: u32,
    strength: f32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::shader_ops::scene_map_image(ctx, mat, channel, id, strength)
            })
        });
    }
    film::edit(scene, |d| {
        if channel > 4 || !strength.is_finite() || strength < 0. {
            return Err(invalid("map channel or strength"));
        }
        bind(d, mat, id, None, channel, strength)
    })
}

fn triangulate(g: &Geometry) -> impl Iterator<Item = [usize; 3]> + '_ {
    g.face_offsets.windows(2).flat_map(|f| {
        let start = f[0] as usize;
        (start + 1..f[1] as usize - 1).map(move |i| [start, i, i + 1])
    })
}
fn set_uv(d: &mut Document, id: u32, name: String, uv: Vec<[f32; 2]>) -> Result {
    let geo = &mut film::mesh(d, id)?.geometry;
    if geo.corner_verts.len() != uv.len() || !uv.iter().flatten().all(|x| x.is_finite()) {
        return Err(invalid("expected one finite UV per corner"));
    }
    if name == "UVMap" {
        geo.uvs = uv;
    } else {
        let values = triangulate(geo)
            .flatten()
            .map(|i| [uv[i][0], uv[i][1], 0., 1.])
            .collect();
        if geo.uvs.is_empty() {
            geo.uvs = uv;
        }
        d.film
            .objects
            .attrs
            .insert((id, format!(".cycles.uv.{name}")), (true, values));
    }
    Ok(())
}
/// # Safety
/// uv points to corners pairs, name is a UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_set_uv_named(
    scene: u64,
    id: u32,
    name: *const c_char,
    uv: *const f32,
    corners: usize,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let name = unsafe { text(name)? };
            let uv = unsafe { slice(uv.cast::<[f32; 2]>(), corners)? };
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::set_uv_named(ctx, id, &name, uv)
            })
        });
    }
    film::edit(scene, |d| unsafe {
        if film::mesh(d, id)?.geometry.corner_verts.len() != corners {
            return Err(invalid("UV count"));
        }
        set_uv(d, id, text(name)?, slice(uv.cast(), corners)?.to_vec())
    })
}

// Box projection shares coordinates across coplanar faces. Smart packs the six
// signed dominant axes; angle packs face-local isometric charts for baking.
fn unwrap(g: &Geometry, method: &str, margin: f32) -> Result<Vec<[f32; 2]>> {
    if !(0.0..0.5).contains(&margin) || !matches!(method, "smart" | "angle" | "box") {
        return Err(invalid(
            "expected smart, angle or box and margin in [0,0.5)",
        ));
    }
    let mut projected = Vec::new();
    let mut bounds = std::collections::BTreeMap::new();
    for (i, f) in g.face_offsets.windows(2).enumerate() {
        let face = &g.corner_verts[f[0] as usize..f[1] as usize];
        let pt = |j: usize| Vec3::from(g.positions[face[j] as usize]);
        let n = (1..face.len() - 1)
            .map(|j| (pt(j) - pt(0)).cross(pt(j + 1) - pt(0)))
            .sum::<Vec3>()
            .try_normalize()
            .ok_or_else(|| invalid("degenerate UV face"))?;
        let axis = n.abs().max_position();
        let sign = n[axis].signum();
        let (chart, u, v) = if method == "angle" {
            let u = (pt(1) - pt(0)).normalize();
            (i, u, n.cross(u))
        } else {
            let (u, v) = [(Vec3::Y, Vec3::Z), (Vec3::X, Vec3::Z), (Vec3::X, Vec3::Y)][axis];
            (
                2 * axis + usize::from(sign < 0.),
                u * sign * if axis == 1 { -1. } else { 1. },
                v,
            )
        };
        for j in 0..face.len() {
            let p = Vec2::new(u.dot(pt(j)), v.dot(pt(j)));
            let (lo, hi) = bounds.entry(chart).or_insert((p, p));
            *lo = lo.min(p);
            *hi = hi.max(p);
            projected.push((chart, p));
        }
    }
    let n = if method == "box" { 1 } else { bounds.len() };
    let cols = (n as f32).sqrt().ceil() as usize;
    let grid = Vec2::new(cols as f32, n.div_ceil(cols) as f32);
    let mut charts = HashMap::new();
    for (i, (id, (lo, hi))) in bounds.into_iter().enumerate() {
        let i = if method == "box" { 0 } else { i };
        let center = (Vec2::new((i % cols) as f32, (i / cols) as f32) + Vec2::splat(0.5)) / grid;
        let scale = (1. - 2. * margin) / ((hi - lo) * grid).max_element();
        charts.insert(id, (center, (lo + hi) * 0.5, scale));
    }
    Ok(projected
        .into_iter()
        .map(|(id, p)| {
            let (center, mid, scale) = charts[&id];
            (center + (p - mid) * scale).into()
        })
        .collect())
}
/// # Safety
/// Strings as in baku.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_mesh_uv_unwrap(
    scene: u64,
    id: u32,
    name: *const c_char,
    method: *const c_char,
    margin: f32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let name = unsafe { text(name)? };
            let method = unsafe { text(method)? };
            crate::engine::with_engine(scene, |ctx| {
                crate::engine::mesh_ops::uv_unwrap(ctx, id, &name, &method, margin)
            })
        });
    }
    film::edit(scene, |d| unsafe {
        let uv = unwrap(&film::mesh(d, id)?.geometry, &text(method)?, margin)?;
        set_uv(d, id, text(name)?, uv)
    })
}

fn photo(im: &Image) -> Result<RgbaImage> {
    match &im.pixels {
        Pixels::Byte(p) => Ok(p.clone()),
        _ => Err(invalid(&format!("{}: expected an RGBA8 photo", im.name))),
    }
}
fn albedo(d: &mut Document, img: RgbaImage, out: NonNull<u32>) -> Result {
    store(
        d,
        Image {
            name: format!("Albedo.{}", d.textures.images.len()),
            space: "sRGB".into(),
            alpha: "straight".into(),
            pixels: Pixels::Byte(img),
        },
        out,
    )
}
/// # Safety
/// path is a writable PNG destination named by a UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_image_save_png(scene: u64, id: u32, path: *const c_char) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            let out_path = unsafe { path_text(path)? };
            crate::engine::with_engine(scene, |ctx| {
                crate::game_ops::save_engine_image(ctx, id, &out_path)
            })
        });
    }
    boundary(|| {
        with(&SCENES, scene, |d| {
            let out_path = unsafe { path_text(path)? };
            let out = std::path::Path::new(&out_path);
            if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
                std::fs::create_dir_all(parent).map_err(engine)?;
            }
            photo(image(d, id)?)?
                .save_with_format(out, image::ImageFormat::Png)
                .map_err(engine)
        })
    })
}
/// # Safety
/// out is writable for one image id.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_texture_delight(
    scene: u64,
    id: u32,
    strength: f32,
    specular: f32,
    out: *mut u32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            Err(engine(
                "texture delight is not supported on direct engine scenes",
            ))
        });
    }
    film::edit(scene, |d| {
        let mut p = photo(image(d, id)?)?;
        if !(0.0..=1.).contains(&strength) || !(0.0..=1.).contains(&specular) {
            return Err(invalid("delight settings outside [0,1]"));
        }
        cpu::delight(
            &mut p,
            Lighting {
                strength,
                specular_suppress: specular,
            },
        );
        albedo(d, p, pointer(out)?)
    })
}
/// # Safety
/// quad points to eight doubles, out to one image ID.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_texture_extract(
    scene: u64,
    id: u32,
    quad: *const f64,
    w: u32,
    h: u32,
    out: *mut u32,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            Err(engine(
                "texture extraction is not supported on direct engine scenes",
            ))
        });
    }
    film::edit(scene, |d| {
        let region = Region::Quad(unsafe { pointer(quad.cast_mut().cast())?.read() });
        let (p, _) = cpu::extract_pixels(&photo(image(d, id)?)?, region, (w, h)).map_err(engine)?;
        albedo(d, p, pointer(out)?)
    })
}

#[repr(C)]
pub struct BaPhoto {
    pub image: u32,
    pub eye: [f32; 3],
    pub target: [f32; 3],
    pub up: [f32; 3],
    pub focal: [f32; 2],
    pub center: [f32; 2],
    pub ortho_width: f32,
    pub custom_center: u32,
}
/// # Safety
/// views contains n calibrated photos. Both outputs are writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_texture_project(
    scene: u64,
    id: u32,
    name: *const c_char,
    views: *const BaPhoto,
    n: usize,
    size: u32,
    gutter: u32,
    out: *mut u32,
    coverage: *mut f64,
) -> BaStatus {
    if crate::engine::is_engine_scene(scene) {
        return boundary(|| {
            Err(engine(
                "texture projection is not supported on direct engine scenes",
            ))
        });
    }
    film::edit(scene, |d| unsafe {
        let coverage = pointer(coverage)?;
        let name = text(name)?;
        let (g, transform) = model::world(d, id)?;
        let geo = &d.scene.meshes[id as usize].geometry;
        let mut uv: Vec<[f32; 2]> = if name == "UVMap" && !geo.uvs.is_empty() {
            triangulate(geo).flatten().map(|i| geo.uvs[i]).collect()
        } else {
            d.film
                .objects
                .attrs
                .get(&(id, format!(".cycles.uv.{name}")))
                .ok_or_else(|| invalid("missing UV layer"))?
                .1
                .iter()
                .map(|p| [p[0], p[1]])
                .collect()
        };
        if uv.len() != 3 * g.indices.len() {
            return Err(invalid("UV topology changed"));
        }
        if transform.determinant() < 0. {
            for tri in uv.as_chunks_mut::<3>().0 {
                tri.swap(0, 1)
            }
        }
        let mut keys = HashMap::new();
        let (mut positions, mut uvs) = (vec![], vec![]);
        let triangles = g
            .indices
            .iter()
            .zip(uv.as_chunks::<3>().0)
            .map(|(vertices, corners)| {
                std::array::from_fn(|i| {
                    let v = vertices[i];
                    let p = corners[i];
                    *keys.entry((v, p.map(f32::to_bits))).or_insert_with(|| {
                        positions.push(g.positions[v as usize]);
                        uvs.push(p);
                        uvs.len() - 1
                    })
                })
            })
            .collect();
        let mesh = cpu::Mesh::from_buffers(positions, uvs, triangles).map_err(engine)?;
        let views = slice(views, n)?
            .iter()
            .map(|p| {
                Ok(Photo {
                    image: photo(image(d, p.image)?)?,
                    eye: p.eye,
                    target: p.target,
                    up: p.up,
                    center: (p.custom_center != 0).then_some(p.center),
                    focal: (p.ortho_width == 0.).then_some(p.focal),
                    ortho_width: (p.ortho_width != 0.).then_some(p.ortho_width),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let bake = cpu::project_pixels(&mesh, views, size, gutter).map_err(engine)?;
        albedo(d, bake.albedo, pointer(out)?)?;
        coverage.write(bake.coverage_pct);
        Ok(())
    })
}
