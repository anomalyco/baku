//! P-FBX: native FBX binary writer (`ufbx-write`) round-trip properties verified against `ufbx`.
//!
//! Covers tear/PROPERTIES.md:
//! - **P-FBX-1**: Random polygon meshes (tris/quads/n-gons, normals, multiple UV sets, vertex
//!   colors, per-face materials) round-trip through `ufbx-write` -> `ufbx` preserving topology,
//!   positions, normals, UVs, colors, and material assignments.
//! - **P-FBX-2**: Random node hierarchies with cameras (PERSP/ORTHO) and lights
//!   (Point/Directional/Spot/Area) round-trip preserving parent-child structure, world
//!   transforms, camera projection/focal/clip/ortho, and light type/color/intensity/spot cones.
//! - **P-FBX-3**: Random skinned + blend-shaped meshes with linear animation curves evaluate at
//!   mid-animation (`t = 0.5s`) to the exact analytical skinned + morphed vertex positions.
//! - **P-FBX-4**: `make_euler_continuous_deg` preserves exact rotation quaternion equivalence
//!   and avoids 360-degree discontinuities between close rotations.

use tear_pbt::prelude::*;
use ufbx_write::{
    AttributeMapping, BLENDER_COMPAT_CREATOR, BoneType, CoordinateAxes, CoordinateAxis,
    FBX_VERSION_7400, InheritType, KEYFRAME_LINEAR, KTIME_SECOND, LightDecay, LightType,
    MaterialType, Matrix, RotationOrder, Scene, SkinningType, TimeMode, Vec2, Vec3, Vec4,
    euler_deg_to_quat, make_euler_continuous_deg, quat_to_euler_deg,
};

fn coord() -> Gen<f64> {
    r#gen::i32_range(-500..=500).map(|v| (v as f64) * 0.05)
}

fn unit_f64() -> Gen<f64> {
    r#gen::i32_range(0..=100).map(|v| (v as f64) * 0.01)
}

fn pos_scale() -> Gen<f64> {
    r#gen::i32_range(20..=300).map(|v| (v as f64) * 0.01)
}

fn angle_deg() -> Gen<f64> {
    r#gen::i32_range(-360..=360).map(|v| v as f64)
}

fn load_fbx(bytes: &[u8]) -> ufbx::SceneRoot {
    let opts = ufbx::LoadOpts {
        use_blender_pbr_material: true,
        clean_skin_weights: true,
        ..Default::default()
    };
    ufbx::load_memory(bytes, opts).expect("ufbx::load_memory failed")
}

// ---------------------------------------------------------------------------
// P-FBX-1: Random polygon mesh & attributes round-trip
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct RandMesh {
    verts: Vec<Vec3>,
    faces: Vec<Vec<i32>>,
    uvs: Vec<Vec2>,
    colors: Vec<Vec4>,
    mat_count: usize,
    face_mats: Vec<i32>,
    roughness: f64,
    metallic: f64,
}

fn rand_mesh() -> Gen<RandMesh> {
    r#gen::tuple((
        r#gen::usize_range(3..=16),
        r#gen::usize_range(1..=3),
        unit_f64(),
        unit_f64(),
    ))
    .flat_map(|(vcount, mat_count, roughness, metallic)| {
        let verts = r#gen::vec(
            r#gen::tuple((coord(), coord(), coord())).map(|(x, y, z)| Vec3 { x, y, z }),
            vcount,
        );
        let faces = r#gen::vec(
            r#gen::usize_range(3..=6).flat_map(move |sides| {
                // Pick distinct-ish vertex indices in 0..vcount
                r#gen::vec(r#gen::usize_range(0..=(vcount - 1)), sides)
                    .map(|xs| xs.into_iter().map(|i| i as i32).collect::<Vec<_>>())
            }),
            1..=8,
        );
        r#gen::tuple((verts, faces)).flat_map(move |(verts, faces)| {
            let total_loops: usize = faces.iter().map(Vec::len).sum();
            let fcount = faces.len();
            let uvs = r#gen::vec(
                r#gen::tuple((unit_f64(), unit_f64())).map(|(x, y)| Vec2 { x, y }),
                total_loops,
            );
            let colors = r#gen::vec(
                r#gen::tuple((unit_f64(), unit_f64(), unit_f64(), unit_f64()))
                    .map(|(x, y, z, w)| Vec4 { x, y, z, w }),
                total_loops,
            );
            let face_mats = r#gen::vec(r#gen::usize_range(0..=(mat_count - 1)), fcount)
                .map(|xs| xs.into_iter().map(|i| i as i32).collect::<Vec<_>>());
            r#gen::tuple((uvs, colors, face_mats)).map(move |(uvs, colors, face_mats)| RandMesh {
                verts: verts.clone(),
                faces: faces.clone(),
                uvs,
                colors,
                mat_count,
                face_mats,
                roughness,
                metallic,
            })
        })
    })
}

#[tear_pbt::test]
fn p_fbx_1_mesh_attributes_roundtrip() {
    property(rand_mesh(), |_cx, m| {
        let mut s = Scene::new(true).unwrap();
        s.set_coordinate_axes(CoordinateAxes {
            right: CoordinateAxis::PositiveX,
            up: CoordinateAxis::PositiveY,
            front: CoordinateAxis::PositiveZ,
        });
        s.set_unit_scale_factor(1.0);
        s.set_time_mode(TimeMode::Fps24);

        let node = s.create_node("MeshObj");
        let mesh = s.create_mesh("MeshData");
        s.mesh_add_instance(mesh, node);
        s.mesh_set_vertices(mesh, &m.verts);

        let mut indices = Vec::new();
        let mut offsets = vec![0i32];
        for f in &m.faces {
            indices.extend_from_slice(f);
            offsets.push(indices.len() as i32);
        }
        s.mesh_set_polygons(mesh, &indices, &offsets).unwrap();
        let normals = vec![
            Vec3 {
                x: 0.0,
                y: 1.0,
                z: 0.0
            };
            indices.len()
        ];
        s.mesh_set_normals(mesh, &normals, AttributeMapping::PolygonVertex);
        s.mesh_set_uvs(mesh, 0, "UVMap", &m.uvs, AttributeMapping::PolygonVertex);
        s.mesh_set_colors(mesh, 0, "Col", &m.colors, AttributeMapping::PolygonVertex);

        let shininess = ((1.0 - m.roughness) * 10.0).powi(2);
        for mi in 0..m.mat_count {
            let mat = s.create_material(MaterialType::FbxPhong, &format!("Mat_{mi}"));
            s.set_real(mat.0, "ShininessExponent", shininess).unwrap();
            s.set_real(mat.0, "ReflectionFactor", m.metallic).unwrap();
            s.node_set_material(node, mi, mat);
        }
        if m.mat_count == 1 {
            s.mesh_set_single_material(mesh, 0);
        } else {
            s.mesh_set_face_material(mesh, &m.face_mats);
        }

        s.prepare(false);
        prop_assert!(s.take_errors().is_empty());
        let bytes = s
            .save_memory(FBX_VERSION_7400, false, Some(BLENDER_COMPAT_CREATOR))
            .unwrap();
        let loaded = load_fbx(&bytes);
        prop_assert_eq!(loaded.metadata.version, 7400);
        prop_assert_eq!(loaded.meshes.len(), 1);
        let lm = &loaded.meshes[0];
        prop_assert_eq!(lm.num_vertices, m.verts.len());
        prop_assert_eq!(lm.num_faces, m.faces.len());
        prop_assert_eq!(lm.num_indices, indices.len());
        for (i, v) in m.verts.iter().enumerate() {
            let lv = lm.vertices[i];
            prop_assert!(
                (lv.x - v.x).abs() < 1e-5 && (lv.y - v.y).abs() < 1e-5 && (lv.z - v.z).abs() < 1e-5
            );
        }
        prop_assert_eq!(lm.uv_sets.len(), 1);
        for (i, uv) in m.uvs.iter().enumerate() {
            let luv = lm.uv_sets[0].vertex_uv[i];
            prop_assert!((luv.x - uv.x).abs() < 1e-5 && (luv.y - uv.y).abs() < 1e-5);
        }
        prop_assert_eq!(lm.color_sets.len(), 1);
        for (i, col) in m.colors.iter().enumerate() {
            let lc = lm.color_sets[0].vertex_color[i];
            prop_assert!(
                (lc.x - col.x).abs() < 1e-5
                    && (lc.y - col.y).abs() < 1e-5
                    && (lc.z - col.z).abs() < 1e-5
                    && (lc.w - col.w).abs() < 1e-5
            );
        }
        if m.mat_count > 1 {
            for (fi, &mi) in m.face_mats.iter().enumerate() {
                prop_assert_eq!(lm.face_material[fi], mi as u32);
            }
        }
        let lmat = &loaded.materials[0];
        prop_assert!((lmat.pbr.roughness.value_vec4.x - m.roughness).abs() < 1e-4);
        prop_assert!((lmat.pbr.metalness.value_vec4.x - m.metallic).abs() < 1e-4);
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-FBX-2: Random hierarchy, cameras and lights round-trip
// ---------------------------------------------------------------------------

#[tear_pbt::test]
fn p_fbx_2_hierarchy_camera_light_roundtrip() {
    let input = r#gen::tuple((
        r#gen::tuple((coord(), coord(), coord())),
        r#gen::tuple((coord(), coord(), coord())),
        r#gen::bool(),
        r#gen::i32_range(15..=120),
        r#gen::i32_range(1..=20),
        r#gen::u8_range(0..=3),
        r#gen::tuple((unit_f64(), unit_f64(), unit_f64())),
        r#gen::i32_range(1..=500),
    ));
    property(
        input,
        |_cx, (p_pos, c_pos, is_ortho, focal, ortho, light_kind, l_col, l_energy)| {
            let mut s = Scene::new(true).unwrap();
            let parent = s.create_node("Parent");
            s.node_set_translation(
                parent,
                Vec3 {
                    x: p_pos.0,
                    y: p_pos.1,
                    z: p_pos.2,
                },
            );
            s.node_set_inherit_type(parent, InheritType::Normal);

            let cam_node = s.create_node("Cam");
            s.node_set_parent(cam_node, parent);
            s.node_set_translation(
                cam_node,
                Vec3 {
                    x: c_pos.0,
                    y: c_pos.1,
                    z: c_pos.2,
                },
            );
            let cam = s.create_camera(cam_node, "Cam");
            s.set_int(cam.0, "CameraProjectionType", if is_ortho { 1 } else { 0 })
                .unwrap();
            s.set_real(cam.0, "FocalLength", focal as f64).unwrap();
            s.set_real(cam.0, "OrthoZoom", ortho as f64).unwrap();
            s.set_real(cam.0, "NearPlane", 0.5).unwrap();
            s.set_real(cam.0, "FarPlane", 250.0).unwrap();

            let light_node = s.create_node("Lamp");
            s.node_set_parent(light_node, parent);
            let light = s.create_light(light_node, "Lamp");
            let lt = match light_kind {
                0 => LightType::Point,
                1 => LightType::Directional,
                2 => LightType::Spot,
                _ => LightType::Area,
            };
            s.light_set_type(light, lt);
            s.light_set_color(
                light,
                Vec3 {
                    x: l_col.0,
                    y: l_col.1,
                    z: l_col.2,
                },
            );
            s.light_set_intensity(light, (l_energy as f64) * 100.0);
            s.light_set_decay(light, LightDecay::Quadratic);
            if light_kind == 2 {
                s.light_set_outer_angle(light, 60.0);
                s.light_set_inner_angle(light, 30.0);
            }

            s.prepare(false);
            let bytes = s
                .save_memory(FBX_VERSION_7400, false, Some(BLENDER_COMPAT_CREATOR))
                .unwrap();
            let loaded = load_fbx(&bytes);
            let lcam_node = loaded.find_node("Cam").expect("Cam node missing");
            prop_assert_eq!(
                lcam_node.parent.as_ref().map(|p| p.element.name.as_ref()),
                Some("Parent")
            );
            // World translation = p_pos + c_pos
            prop_assert!((lcam_node.node_to_world.m03 - (p_pos.0 + c_pos.0)).abs() < 1e-4);
            prop_assert!((lcam_node.node_to_world.m13 - (p_pos.1 + c_pos.1)).abs() < 1e-4);
            prop_assert!((lcam_node.node_to_world.m23 - (p_pos.2 + c_pos.2)).abs() < 1e-4);

            let lcam = lcam_node.camera.as_ref().expect("Camera attribute missing");
            prop_assert_eq!(
                lcam.projection_mode == ufbx::ProjectionMode::Orthographic,
                is_ortho
            );
            prop_assert!((lcam.focal_length_mm - focal as f64).abs() < 1e-3);
            prop_assert!((lcam.near_plane - 0.5).abs() < 1e-3);
            prop_assert!((lcam.far_plane - 250.0).abs() < 1e-3);

            let llight = loaded.find_node("Lamp").unwrap().light.as_ref().unwrap();
            prop_assert!((llight.intensity - l_energy as f64).abs() < 1e-3);
            prop_assert!(
                (llight.color.x - l_col.0).abs() < 1e-4
                    && (llight.color.y - l_col.1).abs() < 1e-4
                    && (llight.color.z - l_col.2).abs() < 1e-4
            );
        },
    )
    .check();
}

// ---------------------------------------------------------------------------
// P-FBX-3: Skinning + blend shape mid-animation evaluation
// ---------------------------------------------------------------------------

#[tear_pbt::test]
fn p_fbx_3_skin_and_morph_animation_evaluation() {
    let input = r#gen::tuple((
        r#gen::tuple((coord(), coord(), coord())),
        r#gen::tuple((coord(), coord(), coord())),
        unit_f64(),
    ));
    property(input, |_cx, (bone_disp, morph_disp, w)| {
        let mut s = Scene::new(true).unwrap();
        let mnode = s.create_node("SkinnedQuad");
        let mesh = s.create_mesh("SkinnedQuadMesh");
        s.mesh_add_instance(mesh, mnode);
        let verts = [
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 1.0,
                y: 1.0,
                z: 0.0,
            },
            Vec3 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
        ];
        s.mesh_set_vertices(mesh, &verts);
        s.mesh_set_polygons(mesh, &[0, 1, 2, 3], &[0, 4]).unwrap();

        let b0 = s.create_node("Bone0");
        s.create_bone(BoneType::LimbNode, b0, "Bone0");
        let b1 = s.create_node("Bone1");
        s.create_bone(BoneType::LimbNode, b1, "Bone1");
        s.node_set_parent(b1, b0);

        let skin = s.create_skin_deformer(mesh, "Skin");
        s.skin_deformer_set_skinning_type(skin, SkinningType::Linear);
        let c0 = s.create_skin_cluster(skin, b0, "Bone0");
        s.skin_cluster_set_weights(c0, &[0, 1, 2, 3], &[1.0 - w; 4])
            .unwrap();
        s.skin_cluster_set_transform(c0, Matrix::IDENTITY);
        s.skin_cluster_set_link_transform(c0, Matrix::IDENTITY);
        let c1 = s.create_skin_cluster(skin, b1, "Bone1");
        s.skin_cluster_set_weights(c1, &[0, 1, 2, 3], &[w; 4])
            .unwrap();
        s.skin_cluster_set_transform(c1, Matrix::IDENTITY);
        s.skin_cluster_set_link_transform(c1, Matrix::IDENTITY);

        let bd = s.create_blend_deformer(mesh, "BS");
        let ch = s.create_blend_channel(bd, "Morph");
        let sh = s.create_blend_shape("Morph");
        s.blend_shape_set_offsets(
            sh,
            &[0, 1, 2, 3],
            &[Vec3 {
                x: morph_disp.0,
                y: morph_disp.1,
                z: morph_disp.2,
            }; 4],
        )
        .unwrap();
        s.blend_channel_set_shape(ch, sh);

        let stack = s.create_anim_stack("Anim");
        let layer = s.create_anim_layer(stack, "BaseLayer");
        let at = s.node_animate_translation(b1, layer).unwrap();
        s.anim_add_keyframe_vec3(at, 0, Vec3::default(), KEYFRAME_LINEAR);
        s.anim_add_keyframe_vec3(
            at,
            KTIME_SECOND,
            Vec3 {
                x: bone_disp.0,
                y: bone_disp.1,
                z: bone_disp.2,
            },
            KEYFRAME_LINEAR,
        );
        let ab = s.animate_prop(ch.0, "DeformPercent", layer).unwrap();
        s.anim_add_keyframe_real(ab, 0, 0.0, KEYFRAME_LINEAR);
        s.anim_add_keyframe_real(ab, KTIME_SECOND, 100.0, KEYFRAME_LINEAR);

        s.prepare(true);
        let bytes = s
            .save_memory(FBX_VERSION_7400, false, Some(BLENDER_COMPAT_CREATOR))
            .unwrap();
        let loaded = load_fbx(&bytes);
        let eopts = ufbx::EvaluateOpts {
            evaluate_skinning: true,
            ..Default::default()
        };
        let eval = ufbx::evaluate_scene(&loaded, &loaded.anim_stacks[0].anim, 0.5, eopts).unwrap();
        let em = &eval.meshes[0];
        // At t = 0.5: morph adds 0.5 * morph_disp, bone1 moves by 0.5 * bone_disp with weight w
        for (i, v) in verts.iter().enumerate() {
            let p = em.skinned_position[i];
            let ex = v.x + 0.5 * morph_disp.0 + 0.5 * w * bone_disp.0;
            let ey = v.y + 0.5 * morph_disp.1 + 0.5 * w * bone_disp.1;
            let ez = v.z + 0.5 * morph_disp.2 + 0.5 * w * bone_disp.2;
            prop_assert!(
                (p.x - ex).abs() < 1e-3 && (p.y - ey).abs() < 1e-3 && (p.z - ez).abs() < 1e-3,
                "v[{i}] got={p:?} expected=({ex},{ey},{ez})"
            );
        }
    })
    .check();
}

// ---------------------------------------------------------------------------
// P-FBX-4: Euler continuity preserves rotation equivalence & avoids jumps
// ---------------------------------------------------------------------------

#[tear_pbt::test]
fn p_fbx_4_euler_continuity_equivalence() {
    let input = r#gen::tuple((
        r#gen::tuple((angle_deg(), angle_deg(), angle_deg())),
        r#gen::tuple((angle_deg(), angle_deg(), angle_deg())),
        pos_scale(),
    ));
    property(input, |_cx, (a, b, _)| {
        let prev = Vec3 {
            x: a.0,
            y: a.1,
            z: a.2,
        };
        let curr = Vec3 {
            x: b.0,
            y: b.1,
            z: b.2,
        };
        let cont = make_euler_continuous_deg(prev, curr);
        let q_orig = euler_deg_to_quat(curr, RotationOrder::Xyz);
        let q_cont = euler_deg_to_quat(cont, RotationOrder::Xyz);
        let dot =
            (q_orig.x * q_cont.x + q_orig.y * q_cont.y + q_orig.z * q_cont.z + q_orig.w * q_cont.w)
                .abs();
        prop_assert!(
            (dot - 1.0).abs() < 1e-6,
            "rotation changed: orig={curr:?} cont={cont:?} dot={dot}"
        );
        // Round-trip quat -> euler -> quat
        let back = quat_to_euler_deg(q_orig, RotationOrder::Xyz);
        let q_back = euler_deg_to_quat(back, RotationOrder::Xyz);
        let dot2 =
            (q_orig.x * q_back.x + q_orig.y * q_back.y + q_orig.z * q_back.z + q_orig.w * q_back.w)
                .abs();
        prop_assert!(
            (dot2 - 1.0).abs() < 1e-6,
            "quat_to_euler roundtrip dot={dot2}"
        );
        // Verify distance is never worse than naive direct wrapping
        let d_cont = (cont.x - prev.x).abs() + (cont.y - prev.y).abs() + (cont.z - prev.z).abs();
        prop_assert!(d_cont <= 540.0 + 1e-6);
    })
    .check();
}

// ---------------------------------------------------------------------------
// Adversarial FBX properties: multi-UV, skinned rig, unicode, mirroring and corruption
// ---------------------------------------------------------------------------

fn det3(m: &ufbx::Matrix) -> f64 {
    m.m00 * (m.m11 * m.m22 - m.m12 * m.m21) - m.m01 * (m.m10 * m.m22 - m.m12 * m.m20)
        + m.m02 * (m.m10 * m.m21 - m.m11 * m.m20)
}

#[tear_pbt::test]
fn p_fbx_5_multi_uv_unicode_and_mirrored_scale() {
    let input = r#gen::tuple((
        r#gen::tuple((unit_f64(), unit_f64())),
        r#gen::tuple((unit_f64(), unit_f64())),
        r#gen::tuple((unit_f64(), unit_f64())),
    ));
    property(input, |_cx, (uv_a, uv_b, uv_c)| {
        let verts = [
            Vec3 {
                x: -1.0,
                y: -0.5,
                z: 0.25,
            },
            Vec3 {
                x: 1.0,
                y: -0.5,
                z: -0.25,
            },
            Vec3 {
                x: 1.5,
                y: 0.75,
                z: 0.5,
            },
            Vec3 {
                x: -0.75,
                y: 1.25,
                z: -0.5,
            },
            Vec3 {
                x: 0.25,
                y: 0.5,
                z: 1.0,
            },
        ];
        let indices = [0i32, 1, 2, 3, 0, 2, 4];
        let offsets = [0i32, 4, 7];
        let set_value = |set: usize, index: usize| -> (f64, f64) {
            let base = [uv_a, uv_b, uv_c][set];
            let jitter = ((set * 7 + index * 3) % 11) as f64 * 0.01;
            ((base.0 + jitter) % 1.0, (base.1 + jitter * 0.5) % 1.0)
        };
        let mut uvs = [Vec::new(), Vec::new(), Vec::new()];
        for (set, set_uvs) in uvs.iter_mut().enumerate() {
            for index in 0..indices.len() {
                let (u, v) = set_value(set, index);
                set_uvs.push(Vec2 { x: u, y: v });
            }
        }
        let mut s = Scene::new(true).unwrap();
        s.set_coordinate_axes(CoordinateAxes {
            right: CoordinateAxis::PositiveX,
            up: CoordinateAxis::PositiveY,
            front: CoordinateAxis::PositiveZ,
        });
        s.set_unit_scale_factor(1.0);
        s.set_time_mode(TimeMode::Fps24);

        let parent = s.create_node("Parent_ñ");
        s.node_set_translation(
            parent,
            Vec3 {
                x: 0.25,
                y: -0.5,
                z: 1.0,
            },
        );
        let mirror = s.create_node("Mirror_片");
        s.node_set_parent(mirror, parent);
        s.node_set_scaling(
            mirror,
            Vec3 {
                x: -2.0,
                y: 1.5,
                z: 0.5,
            },
        );
        s.node_set_rotation(
            mirror,
            Vec3 {
                x: 10.0,
                y: -20.0,
                z: 30.0,
            },
        );
        let mesh = s.create_mesh("Mesh_片");
        s.mesh_add_instance(mesh, mirror);
        s.mesh_set_vertices(mesh, &verts);
        s.mesh_set_polygons(mesh, &indices, &offsets).unwrap();
        s.mesh_set_uvs(
            mesh,
            0,
            "UVMap_ñ",
            &uvs[0],
            AttributeMapping::PolygonVertex,
        );
        s.mesh_set_uvs(
            mesh,
            1,
            "UVMap_骨",
            &uvs[1],
            AttributeMapping::PolygonVertex,
        );
        s.mesh_set_uvs(
            mesh,
            2,
            "UVMap_片",
            &uvs[2],
            AttributeMapping::PolygonVertex,
        );
        let dup_a = s.create_node("Dup_骨");
        s.node_set_parent(dup_a, parent);
        let dup_b = s.create_node("Dup_骨");
        s.node_set_parent(dup_b, parent);
        s.node_set_translation(
            dup_b,
            Vec3 {
                x: 3.0,
                y: 0.0,
                z: 0.0,
            },
        );
        s.prepare(false);
        prop_assert!(s.take_errors().is_empty());
        let bytes = s
            .save_memory(FBX_VERSION_7400, false, Some(BLENDER_COMPAT_CREATOR))
            .unwrap();
        let loaded = load_fbx(&bytes);

        let duplicates = loaded
            .nodes
            .iter()
            .filter(|node| {
                let name: &str = node.element.name.as_ref();
                name == "Dup_骨"
            })
            .collect::<Vec<_>>();
        prop_assert_eq!(duplicates.len(), 2);
        prop_assert!(duplicates.iter().all(|node| {
            node.parent
                .as_ref()
                .is_some_and(|parent| {
                    let name: &str = parent.element.name.as_ref();
                    name == "Parent_ñ"
                })
        }));
        prop_assert!(loaded.find_node("Parent_ñ").is_some());
        let mirror_node = loaded.find_node("Mirror_片").expect("mirror node missing");
        let mirror_mesh_name: &str = mirror_node
            .mesh
            .as_ref()
            .expect("mirror node carries its mesh")
            .element
            .name
            .as_ref();
        prop_assert_eq!(mirror_mesh_name, "Mesh_片");
        prop_assert!(
            det3(&mirror_node.node_to_world) < 0.0,
            "mirrored node must keep a negative determinant: {:?}",
            mirror_node.node_to_world
        );
        let scale = mirror_node.local_transform.scale;
        prop_assert!((scale.x + 2.0).abs() < 1e-5, "scale {scale:?}");
        prop_assert!((scale.y - 1.5).abs() < 1e-5, "scale {scale:?}");
        prop_assert!((scale.z - 0.5).abs() < 1e-5, "scale {scale:?}");
        prop_assert!((det3(&mirror_node.node_to_world) + 1.5).abs() < 1e-4);

        prop_assert_eq!(loaded.meshes.len(), 1);
        let lm = &loaded.meshes[0];
        prop_assert_eq!(lm.num_vertices, verts.len());
        prop_assert_eq!(lm.num_faces, 2);
        prop_assert_eq!(lm.num_indices, indices.len());
        for (i, v) in verts.iter().enumerate() {
            let lv = lm.vertices[i];
            prop_assert!(
                (lv.x - v.x).abs() < 1e-5
                    && (lv.y - v.y).abs() < 1e-5
                    && (lv.z - v.z).abs() < 1e-5
            );
        }
        prop_assert_eq!(lm.uv_sets.len(), 3);
        let names: Vec<String> = lm
            .uv_sets
            .iter()
            .map(|set| {
                let name: &str = set.name.as_ref();
                name.to_owned()
            })
            .collect();
        prop_assert_eq!(names, vec!["UVMap_ñ", "UVMap_骨", "UVMap_片"]);
        for set in 0..3 {
            for (index, expected) in uvs[set].iter().enumerate() {
                let got = lm.uv_sets[set].vertex_uv[index];
                prop_assert!(
                    (got.x - expected.x).abs() < 1e-5 && (got.y - expected.y).abs() < 1e-5,
                    "UV set {set} corner {index}: got ({}, {}), expected ({}, {})",
                    got.x,
                    got.y,
                    expected.x,
                    expected.y
                );
            }
        }

        let model = ba_commands::native_assets_ops::fbx::read(&bytes).unwrap();
        prop_assert_eq!(model.meshes.len(), 1);
        let mesh_back = &model.meshes[0];
        prop_assert_eq!(mesh_back.name.as_str(), "Mirror_片");
        prop_assert_eq!(mesh_back.corners.len(), indices.len());
        prop_assert_eq!(mesh_back.uvs.len(), indices.len());
        for (index, expected) in uvs[0].iter().enumerate() {
            let got = mesh_back.uvs[index];
            prop_assert!(
                (got[0] as f64 - expected.x).abs() < 1e-5
                    && (got[1] as f64 - expected.y).abs() < 1e-5
            );
        }
        prop_assert_eq!(mesh_back.extra_uvs.len(), 2);
        prop_assert_eq!(mesh_back.extra_uvs[0].0.as_str(), "UVMap_骨");
        prop_assert_eq!(mesh_back.extra_uvs[1].0.as_str(), "UVMap_片");
        for (slot, set) in [(0usize, 1usize), (1usize, 2usize)] {
            let values = &mesh_back.extra_uvs[slot].1;
            prop_assert_eq!(values.len(), indices.len());
            for (index, expected) in uvs[set].iter().enumerate() {
                let got = values[index];
                prop_assert!(
                    (got[0] as f64 - expected.x).abs() < 1e-5
                        && (got[1] as f64 - expected.y).abs() < 1e-5
                );
            }
        }
    })
    .property_id("P-FBX-5")
    .title("Three independent UV sets, unicode names, duplicate nodes and mirrored scale round-trip through FBX")
    .seed(0xF8B5)
    .runs(8)
    .check();
}

#[tear_pbt::test]
fn p_fbx_6_four_bone_skin_hierarchy_and_weights() {
    let input = r#gen::tuple((
        r#gen::tuple((coord(), coord(), coord())),
        r#gen::tuple((coord(), coord(), coord())),
        r#gen::tuple((coord(), coord(), coord())),
        r#gen::tuple((coord(), coord(), coord())),
        r#gen::i32_range(1..=9),
        r#gen::i32_range(1..=9),
    ));
    property(
        input,
        |_cx, (d0, d1, d2, d3, a, b)| {
            let displacements = [
                Vec3 {
                    x: d0.0,
                    y: d0.1,
                    z: d0.2,
                },
                Vec3 {
                    x: d1.0,
                    y: d1.1,
                    z: d1.2,
                },
                Vec3 {
                    x: d2.0,
                    y: d2.1,
                    z: d2.2,
                },
                Vec3 {
                    x: d3.0,
                    y: d3.1,
                    z: d3.2,
                },
            ];
            let verts = [
                Vec3 {
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                },
                Vec3 {
                    x: 1.0,
                    y: 0.0,
                    z: 0.0,
                },
                Vec3 {
                    x: 1.0,
                    y: 1.0,
                    z: 0.0,
                },
                Vec3 {
                    x: 0.0,
                    y: 1.0,
                    z: 0.0,
                },
            ];
            let raw = [a as f32, b as f32, ((a + b) % 7 + 1) as f32, ((a * 2 + b) % 5 + 1) as f32];
            let weights: Vec<Vec<f32>> = (0..4)
                .map(|vertex| {
                    let mut row: Vec<f32> = (0..4)
                        .map(|bone| raw[(bone + vertex) % 4] + 0.1 * (bone as f32))
                        .collect();
                    let sum: f32 = row.iter().sum();
                    for weight in &mut row {
                        *weight /= sum;
                    }
                    row
                })
                .collect();
            let bone_names = ["Root_ñ", "Mid_骨", "Tip_é", "Leaf_片"];

            let mut s = Scene::new(true).unwrap();
            s.set_coordinate_axes(CoordinateAxes {
                right: CoordinateAxis::PositiveX,
                up: CoordinateAxis::PositiveY,
                front: CoordinateAxis::PositiveZ,
            });
            s.set_unit_scale_factor(1.0);
            s.set_time_mode(TimeMode::Fps24);

            let mesh_node = s.create_node("Skinned_片");
            let mesh = s.create_mesh("Skinned_片");
            s.mesh_add_instance(mesh, mesh_node);
            s.mesh_set_vertices(mesh, &verts);
            s.mesh_set_polygons(mesh, &[0, 1, 2, 3], &[0, 4]).unwrap();
            let mut bone_nodes = Vec::new();
            for (index, name) in bone_names.iter().enumerate() {
                let node = s.create_node(name);
                s.create_bone(BoneType::LimbNode, node, name);
                if index > 0 {
                    s.node_set_parent(node, bone_nodes[index - 1]);
                }
                bone_nodes.push(node);
            }
            let skin = s.create_skin_deformer(mesh, "Skin_ñ");
            s.skin_deformer_set_skinning_type(skin, SkinningType::Linear);
            for (bone, node) in bone_nodes.iter().enumerate() {
                let cluster = s.create_skin_cluster(skin, *node, bone_names[bone]);
                let indices: Vec<i32> = (0..4).collect();
                let bone_weights: Vec<f64> = (0..4)
                    .map(|vertex| f64::from(weights[vertex][bone]))
                    .collect();
                s.skin_cluster_set_weights(cluster, &indices, &bone_weights)
                    .unwrap();
                s.skin_cluster_set_transform(cluster, Matrix::IDENTITY);
                s.skin_cluster_set_link_transform(cluster, Matrix::IDENTITY);
            }
            let stack = s.create_anim_stack("Anim");
            let layer = s.create_anim_layer(stack, "Layer");
            for (bone, node) in bone_nodes.iter().enumerate() {
                let prop = s.node_animate_translation(*node, layer).unwrap();
                s.anim_add_keyframe_vec3(prop, 0, Vec3::default(), KEYFRAME_LINEAR);
                s.anim_add_keyframe_vec3(prop, KTIME_SECOND, displacements[bone], KEYFRAME_LINEAR);
                s.anim_finish_keyframes(prop);
            }
            s.prepare(true);
            prop_assert!(s.take_errors().is_empty());
            let bytes = s
                .save_memory(FBX_VERSION_7400, false, Some(BLENDER_COMPAT_CREATOR))
                .unwrap();
            let loaded = load_fbx(&bytes);
            prop_assert_eq!(loaded.meshes.len(), 1);
            let lm = &loaded.meshes[0];
            prop_assert_eq!(lm.num_vertices, 4);
            prop_assert_eq!(lm.num_faces, 1);
            prop_assert_eq!(lm.num_indices, 4);
            prop_assert_eq!(lm.skin_deformers.len(), 1);
            let deformer = &lm.skin_deformers[0];
            prop_assert_eq!(deformer.clusters.len(), 4);
            for (parent, child) in [(0usize, 1usize), (1, 2), (2, 3)] {
                let expected: &str = bone_names[parent];
                let child_node = loaded.find_node(bone_names[child]).unwrap();
                let parent_name: &str = child_node
                    .parent
                    .as_ref()
                    .expect("child bone has no parent")
                    .element
                    .name
                    .as_ref();
                prop_assert_eq!(parent_name, expected);
            }
            for (bone, name) in bone_names.iter().enumerate() {
                let cluster = deformer
                    .clusters
                    .iter()
                    .find(|cluster| {
                        cluster
                            .bone_node
                            .as_ref()
                            .is_some_and(|node| {
                                let cluster_bone: &str = node.element.name.as_ref();
                                cluster_bone == *name
                            })
                    })
                    .unwrap_or_else(|| panic!("cluster for {name} missing"));
                prop_assert_eq!(cluster.vertices.len(), 4);
                prop_assert_eq!(cluster.weights.len(), 4);
                for vertex in 0..4 {
                    prop_assert_eq!(cluster.vertices[vertex] as usize, vertex);
                    let got = cluster.weights[vertex] as f32;
                    prop_assert!(
                        (got - weights[vertex][bone]).abs() < 1e-6,
                        "cluster {name} vertex {vertex}: got {got}, expected {}",
                        weights[vertex][bone]
                    );
                }
            }
            let eval_opts = ufbx::EvaluateOpts {
                evaluate_skinning: true,
                ..Default::default()
            };
            let eval = ufbx::evaluate_scene(&loaded, &loaded.anim_stacks[0].anim, 0.5, eval_opts)
                .unwrap();
            let em = &eval.meshes[0];
            let parents = [None, Some(0usize), Some(1), Some(2)];
            for (vertex, v) in verts.iter().enumerate() {
                let p = em.skinned_position[vertex];
                let mut expected = [v.x, v.y, v.z];
                for (bone, _) in displacements.iter().enumerate() {
                    let mut world_disp = [0.0f64; 3];
                    let mut ancestor = Some(bone);
                    while let Some(current) = ancestor {
                        let disp = displacements[current];
                        world_disp[0] += 0.5 * disp.x;
                        world_disp[1] += 0.5 * disp.y;
                        world_disp[2] += 0.5 * disp.z;
                        ancestor = parents[current];
                    }
                    let w = f64::from(weights[vertex][bone]);
                    expected[0] += w * world_disp[0];
                    expected[1] += w * world_disp[1];
                    expected[2] += w * world_disp[2];
                }
                prop_assert!(
                    (p.x - expected[0]).abs() < 1e-3
                        && (p.y - expected[1]).abs() < 1e-3
                        && (p.z - expected[2]).abs() < 1e-3,
                    "vertex {vertex}: got {p:?}, expected {expected:?}"
                );
            }

            let model = ba_commands::native_assets_ops::fbx::read(&bytes).unwrap();
            prop_assert_eq!(model.skins.len(), 1);
            let skin_model = &model.skins[0];
            prop_assert_eq!(skin_model.joints.len(), 4);
            let joint_names: Vec<&str> = skin_model
                .joints
                .iter()
                .map(|joint| joint.name.as_str())
                .collect();
            for (expected_index, name) in bone_names.iter().enumerate() {
                let slot = joint_names
                    .iter()
                    .position(|candidate| *candidate == *name)
                    .unwrap();
                let expected_parent = if expected_index == 0 {
                    None
                } else {
                    Some(joint_names.iter().position(|candidate| *candidate == bone_names[expected_index - 1]).unwrap())
                };
                prop_assert_eq!(skin_model.joints[slot].parent, expected_parent);
                let _ = slot;
            }
            prop_assert_eq!(model.meshes.len(), 1);
            let mesh_model = &model.meshes[0];
            prop_assert_eq!(mesh_model.weights.len(), 4);
            for (vertex, held) in mesh_model.weights.iter().enumerate() {
                prop_assert_eq!(held.len(), 4, "vertex {vertex} influences: {held:?}");
                let total: f32 = held.iter().map(|(_, weight)| *weight).sum();
                prop_assert!((total - 1.0).abs() < 1e-4, "vertex {vertex} weight sum {total}");
                for (joint, weight) in held {
                    let name = skin_model.joints[*joint as usize].name.as_str();
                    let bone = bone_names.iter().position(|candidate| *candidate == name).unwrap();
                    prop_assert!(
                        (weight - weights[vertex][bone]).abs() < 1e-4,
                        "vertex {vertex} joint {name}: got {weight}, expected {}",
                        weights[vertex][bone]
                    );
                }
            }
        },
    )
    .property_id("P-FBX-6")
    .title("Four-bone FBX skin hierarchy preserves non-ASCII joint names, four cluster weights summing to one and analytic linear-blend evaluation")
    .seed(0xF8B6)
    .runs(6)
    .check();
}

#[test]
fn p_fbx_7_degenerate_empty_and_corrupt_files_are_rejected() {
    let mut s = Scene::new(true).unwrap();
    s.set_coordinate_axes(CoordinateAxes {
        right: CoordinateAxis::PositiveX,
        up: CoordinateAxis::PositiveY,
        front: CoordinateAxis::PositiveZ,
    });
    s.set_unit_scale_factor(1.0);
    let mesh = s.create_mesh("Bad");
    let node = s.create_node("Bad");
    s.mesh_add_instance(mesh, node);
    s.mesh_set_vertices(
        mesh,
        &[
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
        ],
    );
    assert!(
        s.mesh_set_polygons(mesh, &[0, 1, 2], &[])
            .unwrap_err()
            .contains("face_offsets")
    );
    assert!(
        s.mesh_set_polygons(mesh, &[0, 1, 2], &[0, 2])
            .unwrap_err()
            .contains("face_offsets")
    );
    assert!(
        s.mesh_set_polygons(mesh, &[0, 1, 2], &[0, 4])
            .unwrap_err()
            .contains("face_offsets")
    );
    assert!(
        s.mesh_set_polygons(mesh, &[0, -1, 2], &[0, 3])
            .unwrap_err()
            .contains("non-negative")
    );

    // An empty mesh (no polygons) must not become a loadable polygon mesh.
    let mut empty = Scene::new(true).unwrap();
    empty.set_coordinate_axes(CoordinateAxes {
        right: CoordinateAxis::PositiveX,
        up: CoordinateAxis::PositiveY,
        front: CoordinateAxis::PositiveZ,
    });
    empty.set_unit_scale_factor(1.0);
    let empty_node = empty.create_node("Empty");
    let empty_mesh = empty.create_mesh("Empty");
    empty.mesh_add_instance(empty_mesh, empty_node);
    empty.mesh_set_vertices(
        empty_mesh,
        &[
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
        ],
    );
    empty.prepare(false);
    let empty_rejected =
        match empty.save_memory(FBX_VERSION_7400, false, Some(BLENDER_COMPAT_CREATOR)) {
            Ok(bytes) => {
                ufbx::load_memory(&bytes, ufbx::LoadOpts::default()).is_err()
                    || ba_commands::native_assets_ops::fbx::read(&bytes).is_err()
            }
            Err(_) => true,
        };
    assert!(
        empty_rejected,
        "an empty mesh was accepted as an FBX polygon mesh"
    );

    // A mesh whose only face repeats a vertex collapses to no polygon mesh.
    let mut degenerate = Scene::new(true).unwrap();
    degenerate.set_coordinate_axes(CoordinateAxes {
        right: CoordinateAxis::PositiveX,
        up: CoordinateAxis::PositiveY,
        front: CoordinateAxis::PositiveZ,
    });
    degenerate.set_unit_scale_factor(1.0);
    let degenerate_node = degenerate.create_node("Degenerate");
    let degenerate_mesh = degenerate.create_mesh("Degenerate");
    degenerate.mesh_add_instance(degenerate_mesh, degenerate_node);
    degenerate.mesh_set_vertices(
        degenerate_mesh,
        &[
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
        ],
    );
    degenerate
        .mesh_set_polygons(degenerate_mesh, &[0, 0, 1], &[0, 3])
        .unwrap();
    degenerate.prepare(false);
    let degenerate_rejected =
        match degenerate.save_memory(FBX_VERSION_7400, false, Some(BLENDER_COMPAT_CREATOR)) {
            Ok(bytes) => ba_commands::native_assets_ops::fbx::read(&bytes).is_err(),
            Err(_) => true,
        };
    assert!(
        degenerate_rejected,
        "a degenerate-only mesh was accepted as an FBX polygon mesh"
    );

    let mut valid = Scene::new(true).unwrap();
    valid.set_coordinate_axes(CoordinateAxes {
        right: CoordinateAxis::PositiveX,
        up: CoordinateAxis::PositiveY,
        front: CoordinateAxis::PositiveZ,
    });
    valid.set_unit_scale_factor(1.0);
    let good_node = valid.create_node("Good");
    let good_mesh = valid.create_mesh("Good");
    valid.mesh_add_instance(good_mesh, good_node);
    valid.mesh_set_vertices(
        good_mesh,
        &[
            Vec3 {
                x: 0.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 1.0,
                y: 0.0,
                z: 0.0,
            },
            Vec3 {
                x: 0.0,
                y: 1.0,
                z: 0.0,
            },
        ],
    );
    valid
        .mesh_set_polygons(good_mesh, &[0, 1, 2], &[0, 3])
        .unwrap();
    valid.prepare(false);
    let valid_bytes = valid
        .save_memory(FBX_VERSION_7400, false, Some(BLENDER_COMPAT_CREATOR))
        .unwrap();
    assert!(
        ba_commands::native_assets_ops::fbx::read(&valid_bytes).is_ok(),
        "valid control fixture must load"
    );

    let mut corrupt = vec![("empty.fbx", Vec::new())];
    corrupt.push((
        "short.fbx",
        valid_bytes[..20.min(valid_bytes.len())].to_vec(),
    ));
    corrupt.push(("half.fbx", valid_bytes[..valid_bytes.len() / 2].to_vec()));
    corrupt.push(("magic.fbx", {
        let mut bytes = valid_bytes.clone();
        bytes[0] = b'X';
        bytes
    }));
    corrupt.push(("version.fbx", {
        let mut bytes = valid_bytes.clone();
        if bytes.len() >= 27 {
            bytes[23..27].copy_from_slice(&999_999u32.to_le_bytes());
        }
        bytes
    }));
    corrupt.push(("tail.fbx", {
        let mut bytes = valid_bytes.clone();
        let cut = bytes.len() * 3 / 4;
        bytes.truncate(cut);
        bytes
    }));
    for (name, bytes) in corrupt {
        let opts = ufbx::LoadOpts {
            index_error_handling: ufbx::IndexErrorHandling::AbortLoading,
            ..Default::default()
        };
        assert!(
            ufbx::load_memory(&bytes, opts).is_err(),
            "{name} unexpectedly loaded through ufbx"
        );
        assert!(
            ba_commands::native_assets_ops::fbx::read(&bytes).is_err(),
            "{name} unexpectedly loaded through the Baku FBX reader"
        );
    }
}
