//! Exercise the complete registry → native RNA → GPU → RNA path on real objects.
use ba_commands::{HandlerRegistry, SessionState};
use ba_protocol::{BaConfig, GpuMode};
use ba_spec::SpecRegistry;
use blender_sys::BlenderEngine;
use serde_json::{Value, json};

#[test]
#[ignore = "requires Blender and a hardware compute adapter"]
fn world_space_mesh_edits() {
    if !crate::support::in_fresh_process() {
        return;
    }
    let engine = BlenderEngine::init_default(true).unwrap();
    let registry = HandlerRegistry::new();
    let specs = SpecRegistry::load_all();
    let mut state = SessionState::new("mesh-remesh");
    let slots = tempfile::tempdir().unwrap();
    let mut cfg = BaConfig {
        gpu: GpuMode::On,
        gpu_slot_prefix: Some(slots.path().join("test-gpu-slot")),
        gpu_min_free_mib: 0,
        ..Default::default()
    };
    let mut call = |name: &str, p: Value| {
        let result = registry
            .dispatch(name, &p, &engine, &mut state, &mut cfg, &specs)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        if name.starts_with("mesh.") {
            assert!(
                ba_spec::validate_params(&result, &specs.get(name).unwrap().result_schema)
                    .is_empty(),
                "{result}"
            );
        }
        result
    };
    call("session.reset", json!({}));
    call(
        "script.run",
        json!({"code":r#"
for(const [name,x] of [["Left",0],["Right",0.05]]) {
  bpy.ops.mesh.primitive_cube_add({size:0.1,location:[x,0,0]});
  const ob=C.object;
  ob.name=name;
  ob.data.materials.append(D.materials.new(name));
  if(name=="Right"){
    ob.material_slots[0].link="OBJECT";
    ob.material_slots[0].material=D.materials.new("Override");
  }
}
C.view_layer.update();
return true;
"#}),
    );
    let result = call(
        "mesh.boolean",
        json!({"a":"Left","b":"Right","op":"union","voxel_size_mm":5.0}),
    );
    assert!(result["triangles"].as_u64().unwrap() > 1000);
    let probe = call(
        "script.run",
        json!({"code":r#"
C.view_layer.update();
const ob=D.objects.get("Left");
const mesh=ob.data;
return [ob.dimensions[0],mesh.materials.length,mesh.uv_layers.length,D.objects.get("Right").data.polygons.length,mesh.materials[1].name];
"#}),
    );
    let info = &probe["result"];
    assert!((info[0].as_f64().unwrap() - 0.15).abs() < 0.003, "{probe}");
    assert_eq!(info[1], 2);
    assert_eq!(info[2], 1);
    assert_eq!(info[3], 6);
    assert_eq!(info[4], "Override");
    let remeshed = call(
        "mesh.remesh",
        json!({"object":"Left","voxel_size_mm":5.0,"mode":"surface_nets","transfer_attributes":false,"adaptivity":0.1}),
    );
    assert_eq!(remeshed["triangles"], 5760);
    let target = (remeshed["triangles"].as_u64().unwrap() / 4) * 2;
    let result = call(
        "mesh.decimate",
        json!({"object":"Left","target_tris":target}),
    );
    assert_eq!(result["triangles"], target);
    let lint = call(
        "scene.lint",
        json!({"objects":["Left"],"profile":"geometry_only","frames":[1],"fail_on":"warning"}),
    );
    assert_eq!(lint["ok"], true, "{lint}");
    let lod = call(
        "script.run",
        json!({"code":r#"
bpy.ops.mesh.primitive_uv_sphere_add({segments:64,ring_count:32,radius:0.05});
C.object.name="UVSphere";
C.view_layer.update();
const remeshed=await ba.mesh.remesh({object:"UVSphere",voxel_size_mm:5});
const lod=await ba.mesh.decimate({object:"UVSphere",ratio:0.75});
return [remeshed.triangles,lod.triangles];
"#}),
    );
    let counts = &lod["result"];
    assert!(counts[1].as_u64().unwrap() < counts[0].as_u64().unwrap());
    let locked = call("mesh.decimate", json!({"object":"Right","ratio":0.01}));
    assert_eq!(locked["triangles"], 12);
    let identity = call(
        "script.run",
        json!({"code":r#"
const empty=D.objects.new("EmptyMesh",D.meshes.new("Empty"));
C.scene.collection.objects.link(empty);
const original=D.objects.get("Right");
original.data.uv_layers.new({name:"Extra"});
await ba.mesh.boolean({a:"Right",b:"EmptyMesh",op:"difference"});
return [original.data.polygons.length,original.data.uv_layers.length];
"#}),
    );
    assert_eq!(identity["result"], json!([6, 2]));
}
