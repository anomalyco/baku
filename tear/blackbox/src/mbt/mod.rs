//! Registry of black-box Tear model-based tests (`ba-tear-bb`).
//!
//! GPU-free models are served when `BA_TEAR_GPU != 1`; GPU models are served
//! when `BA_TEAR_GPU == 1`. Cloud-mock models are served when
//! `BA_TEAR_CLOUD_MOCK == 1`.

use tear_host::ErasedTest;

#[cfg(unix)]
mod t01_cli_frontdoor;
#[cfg(unix)]
mod t02_daemon_lifecycle;
#[cfg(unix)]
mod t03_session_checkpoint;
#[cfg(unix)]
mod t04_snapshots_mvcc;
#[cfg(unix)]
mod t05_blood_run;
#[cfg(unix)]
mod t06_scene_graph;
#[cfg(unix)]
mod t06_transforms_deep;
#[cfg(unix)]
mod t07_mesh_geometry;
#[cfg(unix)]
mod t07_modifiers_deep;
#[cfg(unix)]
mod t08_animation_rigs;
#[cfg(unix)]
mod t08_rig_ik_deep;
#[cfg(unix)]
mod t09_materials_shaders;
#[cfg(unix)]
mod t09_shader_graph_deep;
#[cfg(unix)]
mod t10_linked_libraries;
#[cfg(unix)]
mod t10_masters_deep;
#[cfg(unix)]
mod t11_lookdev_cameras;
#[cfg(unix)]
mod t12_rendering;
#[cfg(unix)]
mod t13_import_export;
#[cfg(unix)]
mod t13_roundtrip_deep;
#[cfg(unix)]
mod t14_video_audio_edit;
#[cfg(unix)]
mod t15_physics_rigid;
#[cfg(unix)]
mod t16_physics_fluid;
#[cfg(unix)]
mod t17_physics_snow_weather;
#[cfg(unix)]
mod t18_physics_cloth_hair;
#[cfg(unix)]
mod t19_extensions;
#[cfg(unix)]
mod t20_jobs_gpu_queue;
#[cfg(unix)]
mod t21_mcp_rpc_watch;
#[cfg(unix)]
mod t22_farm_topology;
#[cfg(unix)]
mod t23_farm_scheduling;
#[cfg(unix)]
mod t24_farm_cas_sync;
#[cfg(unix)]
mod t25_farm_cloud_broker;
#[cfg(unix)]
mod t26_cloud_chaos_monkey;
#[cfg(unix)]
mod t26_farm_chaos_monkey;

pub fn tests() -> Vec<Box<dyn ErasedTest>> {
    #[allow(unused_mut)]
    let mut out: Vec<Box<dyn ErasedTest>> = Vec::new();
    #[cfg(unix)]
    {
        out.extend(t01_cli_frontdoor::tests());
        out.extend(t02_daemon_lifecycle::tests());
        out.extend(t03_session_checkpoint::tests());
        out.extend(t04_snapshots_mvcc::tests());
        out.extend(t05_blood_run::tests());
        out.extend(t06_scene_graph::tests());
        out.extend(t06_transforms_deep::tests());
        out.extend(t07_mesh_geometry::tests());
        out.extend(t07_modifiers_deep::tests());
        out.extend(t08_animation_rigs::tests());
        out.extend(t08_rig_ik_deep::tests());
        out.extend(t09_materials_shaders::tests());
        out.extend(t09_shader_graph_deep::tests());
        out.extend(t10_linked_libraries::tests());
        out.extend(t10_masters_deep::tests());
        out.extend(t11_lookdev_cameras::tests());
        out.extend(t12_rendering::tests());
        out.extend(t13_import_export::tests());
        out.extend(t13_roundtrip_deep::tests());
        out.extend(t14_video_audio_edit::tests());
        out.extend(t15_physics_rigid::tests());
        out.extend(t16_physics_fluid::tests());
        out.extend(t17_physics_snow_weather::tests());
        out.extend(t18_physics_cloth_hair::tests());
        out.extend(t19_extensions::tests());
        out.extend(t20_jobs_gpu_queue::tests());
        out.extend(t21_mcp_rpc_watch::tests());
        out.extend(t22_farm_topology::tests());
        out.extend(t23_farm_scheduling::tests());
        out.extend(t24_farm_cas_sync::tests());
        out.extend(t25_farm_cloud_broker::tests());
        out.extend(t26_farm_chaos_monkey::tests());
        out.extend(t26_cloud_chaos_monkey::tests());
    }
    out
}
