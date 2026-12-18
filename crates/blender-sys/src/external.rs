//! Version one of the offline Cycles external-buffer ABI. Registration and
//! release must bracket a single synchronous Blender render on its main thread.
use std::ffi::c_char;

#[repr(C)]
pub struct External {
    pub version: u32,
    pub backend: u32,
    pub count: u32,
    pub triangles: u32,
    pub handle: i64,
    pub bytes: u64,
    pub device_id: [u8; 16],
    pub bounds: [f32; 6],
    pub object: *const c_char,
    pub wait: Option<unsafe extern "C" fn(i32) -> i32>,
    pub fence: i32,
}

unsafe extern "C" {
    pub fn ba_ccl_import_mesh_gpu(input: *const External) -> i32;
    pub fn ba_ccl_import_pointcloud_gpu(input: *const External) -> i32;
    pub fn ba_ccl_import_image_gpu(input: *const External) -> i32;
    pub fn ba_ccl_release_external() -> i32;
}
