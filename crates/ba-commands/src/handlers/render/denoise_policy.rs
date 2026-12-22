//! This policy must not enumerate devices. The render actor already resolved the backend.
pub(super) fn supported(backend: &str, scene_device: &str, enabled: i64) -> bool {
    scene_device == "GPU" && enabled > 0 && matches!(backend, "OPTIX" | "CUDA" | "HIP" | "METAL")
}

pub(super) fn prefer_gpu(denoising: bool, denoiser: &str, explicitly_set: bool) -> bool {
    denoising && denoiser == "OPENIMAGEDENOISE" && !explicitly_set
}
