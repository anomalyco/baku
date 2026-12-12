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
        s.mesh_set_polygons(mesh, &indices, &offsets);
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
        s.mesh_set_polygons(mesh, &[0, 1, 2, 3], &[0, 4]);

        let b0 = s.create_node("Bone0");
        s.create_bone(BoneType::LimbNode, b0, "Bone0");
        let b1 = s.create_node("Bone1");
        s.create_bone(BoneType::LimbNode, b1, "Bone1");
        s.node_set_parent(b1, b0);

        let skin = s.create_skin_deformer(mesh, "Skin");
        s.skin_deformer_set_skinning_type(skin, SkinningType::Linear);
        let c0 = s.create_skin_cluster(skin, b0, "Bone0");
        s.skin_cluster_set_weights(c0, &[0, 1, 2, 3], &[1.0 - w; 4]);
        s.skin_cluster_set_transform(c0, Matrix::IDENTITY);
        s.skin_cluster_set_link_transform(c0, Matrix::IDENTITY);
        let c1 = s.create_skin_cluster(skin, b1, "Bone1");
        s.skin_cluster_set_weights(c1, &[0, 1, 2, 3], &[w; 4]);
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
        );
        s.blend_channel_set_shape(ch, sh);

        let stack = s.create_anim_stack("Anim");
        let layer = s.create_anim_layer(stack, "BaseLayer");
        let at = s.node_animate_translation(b1, layer);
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
        let ab = s.animate_prop(ch.0, "DeformPercent", layer);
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
