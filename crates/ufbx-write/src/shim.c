#include "ufbx_write.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>

ufbxw_scene *ufbxw_shim_create_scene(bool no_default_anim) {
    ufbxw_scene_opts opts;
    memset(&opts, 0, sizeof(opts));
    opts.no_default_anim_stack = no_default_anim;
    opts.no_default_anim_layer = no_default_anim;
    return ufbxw_create_scene(&opts);
}

typedef void (*ufbxw_shim_error_cb)(
    void *user,
    int32_t error_type,
    const char *fn_name,
    size_t fn_len,
    const char *desc,
    size_t desc_len
);

typedef struct {
    ufbxw_shim_error_cb cb;
    void *user;
} ufbxw_shim_error_trampoline;

static void ufbxw_shim_error_adapter(void *user, const ufbxw_error *error) {
    ufbxw_shim_error_trampoline *tr = (ufbxw_shim_error_trampoline *)user;
    if (!tr || !tr->cb || !error) return;
    tr->cb(
        tr->user,
        (int32_t)error->type,
        error->function.data,
        error->function.length,
        error->description,
        error->description_length
    );
}

void ufbxw_shim_set_error_callback(
    ufbxw_scene *scene,
    ufbxw_shim_error_trampoline *trampoline
) {
    if (trampoline) {
        ufbxw_set_error_callback(scene, ufbxw_shim_error_adapter, trampoline);
    } else {
        ufbxw_set_error_callback(scene, NULL, NULL);
    }
}

void ufbxw_shim_set_save_info(
    ufbxw_scene *scene,
    const char *document_url,
    const char *vendor,
    const char *app_name,
    const char *app_version
) {
    ufbxw_save_info info;
    memset(&info, 0, sizeof(info));
    if (document_url) info.document_url = ufbxw_str(document_url);
    if (vendor) info.application_vendor = ufbxw_str(vendor);
    if (app_name) info.application_name = ufbxw_str(app_name);
    if (app_version) info.application_version = ufbxw_str(app_version);
    ufbxw_set_save_info(scene, &info);
}

void ufbxw_shim_prepare_scene(ufbxw_scene *scene, bool add_missing_bind_poses) {
    ufbxw_prepare_opts opts = ufbxw_default_prepare_opts;
    opts.add_missing_bind_poses = add_missing_bind_poses;
    ufbxw_prepare_scene(scene, &opts);
}

static void copy_err(const ufbxw_error *err, char *err_buf, size_t err_cap) {
    if (!err_buf || err_cap == 0) return;
    size_t len = err->description_length;
    if (len >= err_cap) len = err_cap - 1;
    memcpy(err_buf, err->description, len);
    err_buf[len] = '\0';
}

bool ufbxw_shim_save_file(
    ufbxw_scene *scene,
    const char *path,
    uint32_t version,
    bool disable_compression,
    const char *override_creator,
    char *err_buf,
    size_t err_cap
) {
    ufbxw_save_opts opts;
    memset(&opts, 0, sizeof(opts));
    opts.format = UFBXW_SAVE_FORMAT_BINARY;
    opts.version = version;
    opts.disable_compression = disable_compression;
    if (override_creator && override_creator[0] != '\0') {
        opts.enable_override_creator = true;
        opts.override_creator = ufbxw_str(override_creator);
    }
    ufbxw_error err;
    memset(&err, 0, sizeof(err));
    bool ok = ufbxw_save_file(scene, path, &opts, &err);
    if (!ok) copy_err(&err, err_buf, err_cap);
    return ok;
}

bool ufbxw_shim_save_memory(
    ufbxw_scene *scene,
    uint32_t version,
    bool disable_compression,
    const char *override_creator,
    void **out_data,
    size_t *out_size,
    char *err_buf,
    size_t err_cap
) {
    ufbxw_save_opts opts;
    memset(&opts, 0, sizeof(opts));
    opts.format = UFBXW_SAVE_FORMAT_BINARY;
    opts.version = version;
    opts.disable_compression = disable_compression;
    if (override_creator && override_creator[0] != '\0') {
        opts.enable_override_creator = true;
        opts.override_creator = ufbxw_str(override_creator);
    }
    ufbxw_write_buffer buf;
    memset(&buf, 0, sizeof(buf));
    ufbxw_error err;
    memset(&err, 0, sizeof(err));
    bool ok = ufbxw_save_memory(scene, &buf, &opts, &err);
    if (ok) {
        *out_data = buf.data;
        *out_size = buf.size;
    } else {
        copy_err(&err, err_buf, err_cap);
    }
    return ok;
}

void ufbxw_shim_free_write_buffer(void *data, size_t size) {
    ufbxw_write_buffer buf;
    buf.data = data;
    buf.size = size;
    ufbxw_free_write_buffer(buf);
}

bool ufbxw_shim_get_fatal_error(ufbxw_scene *scene, char *err_buf, size_t err_cap) {
    ufbxw_error err;
    memset(&err, 0, sizeof(err));
    if (!ufbxw_get_error(scene, &err)) return false;
    copy_err(&err, err_buf, err_cap);
    return true;
}

void ufbxw_shim_layout_sizes(size_t out[7]) {
    out[0] = sizeof(ufbxw_vec2);
    out[1] = sizeof(ufbxw_vec3);
    out[2] = sizeof(ufbxw_vec4);
    out[3] = sizeof(ufbxw_quat);
    out[4] = sizeof(ufbxw_matrix);
    out[5] = sizeof(ufbxw_coordinate_axes);
    out[6] = sizeof(ufbxw_node);
}
