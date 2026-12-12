//! Exact port of `intern/cycles/blender/addon/version_update.py` (`do_versions` and
//! `custom_bake_remap`) for saved `.blend` compatibility through Blender 5.2.8.

use std::ffi::{CStr, c_char, c_void};

use super::ffi::{self, BaRnaPtr};

pub(super) fn register() {
    unsafe {
        ffi::ba_callback_add_version_update(Some(do_versions));
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Ver(i32, i32, i32);

fn split_ver(versionfile: i32, subversionfile: i32) -> Ver {
    Ver(versionfile / 100, versionfile % 100, subversionfile)
}

fn custom_bake_remap(scene_ptr: &mut BaRnaPtr, cscene: &mut BaRnaPtr) {
    // Matches bake_lookup in version_update.py:16-31
    // 0..6: COMBINED, AO, SHADOW, NORMAL, UV, EMIT, ENVIRONMENT
    // 7..15: DIFFUSE_{DIRECT,INDIRECT,COLOR}, GLOSSY_..., TRANSMISSION_...
    let mut found = 0i32;
    let idx = unsafe { ffi::ba_rnaptr_idprop_int(cscene, c"bake_type".as_ptr(), -1, &mut found) };
    if found == 0 {
        // COMBINED = 0
        unsafe { ffi::ba_rnaptr_set_enum(cscene, c"bake_type".as_ptr(), 0) };
        return;
    }
    if !(7..=15).contains(&idx) {
        return;
    }
    // CyclesRenderSettings.bake_type: DIFFUSE=8, GLOSSY=9, TRANSMISSION=10
    let new_type = match idx {
        7..=9 => 8,   // DIFFUSE
        10..=12 => 9, // GLOSSY
        _ => 10,      // TRANSMISSION
    };
    let end = (idx - 7) % 3; // 0=DIRECT, 1=INDIRECT, 2=COLOR
    unsafe {
        ffi::ba_rnaptr_set_enum(cscene, c"bake_type".as_ptr(), new_type);
        let mut srender = BaRnaPtr::default();
        let mut sbake = BaRnaPtr::default();
        if ffi::ba_rnaptr_get_ptr(scene_ptr, c"render".as_ptr(), &mut srender) != 0
            && ffi::ba_rnaptr_get_ptr(&srender, c"bake".as_ptr(), &mut sbake) != 0
        {
            match end {
                0 => {
                    ffi::ba_rnaptr_set_bool(&mut sbake, c"use_pass_indirect".as_ptr(), 0);
                    ffi::ba_rnaptr_set_bool(&mut sbake, c"use_pass_color".as_ptr(), 0);
                }
                1 => {
                    ffi::ba_rnaptr_set_bool(&mut sbake, c"use_pass_direct".as_ptr(), 0);
                    ffi::ba_rnaptr_set_bool(&mut sbake, c"use_pass_color".as_ptr(), 0);
                }
                _ => {
                    ffi::ba_rnaptr_set_bool(&mut sbake, c"use_pass_direct".as_ptr(), 0);
                    ffi::ba_rnaptr_set_bool(&mut sbake, c"use_pass_indirect".as_ptr(), 0);
                }
            }
        }
    }
}

fn find_cycles_prefs() -> Option<BaRnaPtr> {
    struct FindCtx {
        found: Option<BaRnaPtr>,
    }
    extern "C" fn cb(item: *const BaRnaPtr, ud: *mut c_void) {
        unsafe {
            let ctx = &mut *(ud as *mut FindCtx);
            if ctx.found.is_some() {
                return;
            }
            let mut buf = [0 as c_char; 64];
            ffi::ba_rnaptr_get_str(item, c"module".as_ptr(), buf.as_mut_ptr(), 64);
            if CStr::from_ptr(buf.as_ptr()) == c"cycles" {
                let mut prefs = BaRnaPtr::default();
                if ffi::ba_rnaptr_get_ptr(item, c"preferences".as_ptr(), &mut prefs) != 0 {
                    ctx.found = Some(prefs);
                }
            }
        }
    }
    unsafe {
        let up_srna = ffi::ba_rna_find_struct(c"Preferences".as_ptr());
        let mut uptr = BaRnaPtr::default();
        ffi::ba_rnaptr_discrete(up_srna, ffi::ba_userpref_ptr(), &mut uptr);
        let mut ctx = FindCtx { found: None };
        ffi::ba_rnaptr_coll_foreach(
            &uptr,
            c"addons".as_ptr(),
            cb,
            &mut ctx as *mut FindCtx as *mut c_void,
        );
        ctx.found
    }
}

extern "C" fn do_versions(bmain: *mut c_void) {
    let (mut up_v, mut up_sv) = (0i32, 0i32);
    unsafe { ffi::ba_userpref_version(&mut up_v, &mut up_sv) };
    let up_ver = split_ver(up_v, up_sv);

    if up_ver <= Ver(2, 78, 1)
        && let Some(mut prefs) = find_cycles_prefs()
    {
        unsafe {
            if ffi::ba_rnaptr_is_set(&prefs, c"compute_device_type".as_ptr()) == 0 {
                let up_srna = ffi::ba_rna_find_struct(c"Preferences".as_ptr());
                let mut uptr = BaRnaPtr::default();
                let mut sys = BaRnaPtr::default();
                ffi::ba_rnaptr_discrete(up_srna, ffi::ba_userpref_ptr(), &mut uptr);
                if ffi::ba_rnaptr_get_ptr(&uptr, c"system".as_ptr(), &mut sys) != 0 {
                    let legacy =
                        ffi::ba_rnaptr_get_int(&sys, c"legacy_compute_device_type".as_ptr());
                    // 2 == CUDA (enum 1), else NONE (enum 0)
                    ffi::ba_rnaptr_set_enum(
                        &mut prefs,
                        c"compute_device_type".as_ptr(),
                        if legacy == 2 { 1 } else { 0 },
                    );
                }
            }
        }
    }

    if up_ver <= Ver(3, 0, 40)
        && let Some(mut prefs) = find_cycles_prefs()
    {
        unsafe {
            if ffi::ba_rnaptr_is_set(&prefs, c"compute_device_type".as_ptr()) != 0 {
                let mut found = 0i32;
                let raw = ffi::ba_rnaptr_idprop_int(
                    &prefs,
                    c"compute_device_type".as_ptr(),
                    -1,
                    &mut found,
                );
                if found != 0 && raw == 4 {
                    ffi::ba_rnaptr_set_enum(&mut prefs, c"compute_device_type".as_ptr(), 0);
                }
            }
        }
    }

    let (mut is_saved, mut mv, mut msv) = (0i32, 0i32, 0i32);
    unsafe { ffi::ba_main_info(bmain, &mut is_saved, &mut mv, &mut msv) };
    if is_saved == 0 {
        return;
    }

    unsafe {
        ffi::ba_main_foreach_id(bmain, ffi::ID_SCE, migrate_scene, bmain);
        ffi::ba_main_foreach_id(bmain, ffi::ID_LA, migrate_light, bmain);
        ffi::ba_main_foreach_id(bmain, ffi::ID_WO, migrate_world, bmain);
        ffi::ba_main_foreach_id(bmain, ffi::ID_MA, migrate_material, bmain);
    }
}

fn id_version(bmain: *mut c_void, id: *mut c_void) -> Ver {
    let (mut v, mut sv) = (0i32, 0i32);
    unsafe { ffi::ba_id_version(bmain, id, &mut v, &mut sv) };
    split_ver(v, sv)
}

extern "C" fn migrate_scene(id: *mut c_void, bmain: *mut c_void) {
    let version = id_version(bmain, id);
    if version > Ver(5, 2, 8) {
        return;
    }
    let mut sptr = BaRnaPtr::default();
    let mut cscene = BaRnaPtr::default();
    unsafe {
        ffi::ba_rnaptr_id(id, &mut sptr);
        if ffi::ba_rnaptr_get_ptr(&sptr, c"cycles".as_ptr(), &mut cscene) == 0 {
            return;
        }
    }

    unsafe {
        if version <= Ver(5, 0, 77)
            && ffi::ba_rnaptr_get_bool(&cscene, c"use_auto_tile".as_ptr()) == 0
        {
            ffi::ba_rnaptr_set_bool(&mut cscene, c"use_auto_tile".as_ptr(), 1);
            ffi::ba_rnaptr_set_int(&mut cscene, c"tile_size".as_ptr(), 8192);
        }

        if version <= Ver(2, 70, 0) {
            let mut found = 0i32;
            let clamp =
                ffi::ba_rnaptr_idprop_float(&cscene, c"sample_clamp".as_ptr(), 0.0, &mut found);
            if found != 0
                && clamp != 0.0
                && ffi::ba_rnaptr_is_set(&cscene, c"sample_clamp_direct".as_ptr()) == 0
                && ffi::ba_rnaptr_is_set(&cscene, c"sample_clamp_indirect".as_ptr()) == 0
            {
                ffi::ba_rnaptr_set_float(&mut cscene, c"sample_clamp_direct".as_ptr(), clamp);
                ffi::ba_rnaptr_set_float(&mut cscene, c"sample_clamp_indirect".as_ptr(), clamp);
            }
        }

        if version <= Ver(2, 71, 0)
            && ffi::ba_rnaptr_is_set(&cscene, c"volume_bounces".as_ptr()) == 0
        {
            ffi::ba_rnaptr_set_int(&mut cscene, c"volume_bounces".as_ptr(), 1);
        }

        if version <= Ver(2, 72, 0) {
            let mut found = 0i32;
            let no_c = ffi::ba_rnaptr_idprop_int(&cscene, c"no_caustics".as_ptr(), 0, &mut found);
            if found != 0
                && no_c != 0
                && ffi::ba_rnaptr_is_set(&cscene, c"caustics_reflective".as_ptr()) == 0
                && ffi::ba_rnaptr_is_set(&cscene, c"caustics_refractive".as_ptr()) == 0
            {
                ffi::ba_rnaptr_set_bool(&mut cscene, c"caustics_reflective".as_ptr(), 0);
                ffi::ba_rnaptr_set_bool(&mut cscene, c"caustics_refractive".as_ptr(), 0);
            }
        }

        if version <= Ver(2, 76, 6) {
            custom_bake_remap(&mut sptr, &mut cscene);
        }

        if version <= Ver(2, 76, 8) {
            if ffi::ba_rnaptr_is_set(&cscene, c"samples".as_ptr()) == 0 {
                ffi::ba_rnaptr_set_int(&mut cscene, c"samples".as_ptr(), 10);
            }
            if ffi::ba_rnaptr_is_set(&cscene, c"preview_samples".as_ptr()) == 0 {
                ffi::ba_rnaptr_set_int(&mut cscene, c"preview_samples".as_ptr(), 10);
            }
            let mut found = 0i32;
            let ft = ffi::ba_rnaptr_idprop_int(&cscene, c"filter_type".as_ptr(), -1, &mut found);
            if ft == -1 {
                // GAUSSIAN = 1
                ffi::ba_rnaptr_set_enum(&mut cscene, c"pixel_filter_type".as_ptr(), 1);
            }
        }

        if version <= Ver(2, 76, 10)
            && ffi::ba_rnaptr_is_set(&cscene, c"pixel_filter_type".as_ptr()) == 0
        {
            let mut found = 0i32;
            let ft = ffi::ba_rnaptr_idprop_int(&cscene, c"filter_type".as_ptr(), -1, &mut found);
            if ft == 0 || ft == 1 {
                ffi::ba_rnaptr_set_enum(&mut cscene, c"pixel_filter_type".as_ptr(), ft);
            }
        }

        if version <= Ver(2, 78, 2)
            && ffi::ba_rnaptr_is_set(&cscene, c"light_sampling_threshold".as_ptr()) == 0
        {
            ffi::ba_rnaptr_set_float(&mut cscene, c"light_sampling_threshold".as_ptr(), 0.0);
        }

        if version <= Ver(2, 79, 0) {
            if ffi::ba_rnaptr_is_set(&cscene, c"blur_glossy".as_ptr()) == 0 {
                ffi::ba_rnaptr_set_float(&mut cscene, c"blur_glossy".as_ptr(), 0.0);
            }
            if ffi::ba_rnaptr_is_set(&cscene, c"sample_clamp_indirect".as_ptr()) == 0 {
                ffi::ba_rnaptr_set_float(&mut cscene, c"sample_clamp_indirect".as_ptr(), 0.0);
            }
        }

        let mut srender = BaRnaPtr::default();
        let mut engine_buf = [0 as c_char; 64];
        let is_cycles = ffi::ba_rnaptr_get_ptr(&sptr, c"render".as_ptr(), &mut srender) != 0 && {
            ffi::ba_rnaptr_get_str(&srender, c"engine".as_ptr(), engine_buf.as_mut_ptr(), 64);
            CStr::from_ptr(engine_buf.as_ptr()) == c"CYCLES"
        };

        if version <= Ver(2, 92, 4) && is_cycles {
            extern "C" fn mig_crypto(vl: *const BaRnaPtr, _ud: *mut c_void) {
                unsafe {
                    let mut vl_mut = *vl;
                    let mut cvl = BaRnaPtr::default();
                    if ffi::ba_rnaptr_get_ptr(vl, c"cycles".as_ptr(), &mut cvl) == 0 {
                        return;
                    }
                    let mut f = 0;
                    let co = ffi::ba_rnaptr_idprop_int(
                        &cvl,
                        c"use_pass_crypto_object".as_ptr(),
                        0,
                        &mut f,
                    );
                    let cm = ffi::ba_rnaptr_idprop_int(
                        &cvl,
                        c"use_pass_crypto_material".as_ptr(),
                        0,
                        &mut f,
                    );
                    let ca = ffi::ba_rnaptr_idprop_int(
                        &cvl,
                        c"use_pass_crypto_asset".as_ptr(),
                        0,
                        &mut f,
                    );
                    let cd =
                        ffi::ba_rnaptr_idprop_int(&cvl, c"pass_crypto_depth".as_ptr(), 6, &mut f);
                    ffi::ba_rnaptr_set_bool(
                        &mut vl_mut,
                        c"use_pass_cryptomatte_object".as_ptr(),
                        co,
                    );
                    ffi::ba_rnaptr_set_bool(
                        &mut vl_mut,
                        c"use_pass_cryptomatte_material".as_ptr(),
                        cm,
                    );
                    ffi::ba_rnaptr_set_bool(
                        &mut vl_mut,
                        c"use_pass_cryptomatte_asset".as_ptr(),
                        ca,
                    );
                    ffi::ba_rnaptr_set_int(&mut vl_mut, c"pass_cryptomatte_depth".as_ptr(), cd);
                }
            }
            ffi::ba_rnaptr_coll_foreach(
                &sptr,
                c"view_layers".as_ptr(),
                mig_crypto,
                std::ptr::null_mut(),
            );
        }

        if version <= Ver(2, 93, 7) && is_cycles {
            extern "C" fn mig_aovs(vl: *const BaRnaPtr, _ud: *mut c_void) {
                unsafe {
                    let mut vl_mut = *vl;
                    let mut cvl = BaRnaPtr::default();
                    if ffi::ba_rnaptr_get_ptr(vl, c"cycles".as_ptr(), &mut cvl) == 0 {
                        return;
                    }
                    extern "C" fn add_aov(name: *const c_char, aov_type: i32, ud: *mut c_void) {
                        unsafe {
                            let vl_mut = &mut *(ud as *mut BaRnaPtr);
                            let mut existing = false;
                            struct Chk<'a> {
                                target: &'a CStr,
                                found: &'a mut bool,
                            }
                            extern "C" fn chk(item: *const BaRnaPtr, ud: *mut c_void) {
                                unsafe {
                                    let c = &mut *(ud as *mut Chk);
                                    let mut buf = [0 as c_char; 256];
                                    ffi::ba_rnaptr_get_str(
                                        item,
                                        c"name".as_ptr(),
                                        buf.as_mut_ptr(),
                                        256,
                                    );
                                    if CStr::from_ptr(buf.as_ptr()) == c.target {
                                        *c.found = true;
                                    }
                                }
                            }
                            let mut c = Chk {
                                target: CStr::from_ptr(name),
                                found: &mut existing,
                            };
                            ffi::ba_rnaptr_coll_foreach(
                                vl_mut,
                                c"aovs".as_ptr(),
                                chk,
                                &mut c as *mut Chk as *mut c_void,
                            );
                            if existing {
                                return;
                            }
                            let mut baov = BaRnaPtr::default();
                            if ffi::ba_rnaptr_coll_add(vl_mut, c"aovs".as_ptr(), &mut baov) != 0 {
                                ffi::ba_rnaptr_set_str(&mut baov, c"name".as_ptr(), name);
                                // DNA_layer_types.h: AOV_TYPE_VALUE = 0, AOV_TYPE_COLOR = 1
                                ffi::ba_rnaptr_set_enum(
                                    &mut baov,
                                    c"type".as_ptr(),
                                    if aov_type == 1 { 1 } else { 0 },
                                );
                            }
                        }
                    }
                    ffi::ba_rnaptr_idprop_aovs_foreach(
                        &cvl,
                        c"aovs".as_ptr(),
                        add_aov,
                        &mut vl_mut as *mut BaRnaPtr as *mut c_void,
                    );
                }
            }
            ffi::ba_rnaptr_coll_foreach(
                &sptr,
                c"view_layers".as_ptr(),
                mig_aovs,
                std::ptr::null_mut(),
            );
        }

        if version <= Ver(2, 93, 16) {
            let mut f = 0;
            let ao = ffi::ba_rnaptr_idprop_int(&cscene, c"ao_bounces".as_ptr(), 0, &mut f);
            let aor = ffi::ba_rnaptr_idprop_int(&cscene, c"ao_bounces_render".as_ptr(), 0, &mut f);
            let use_simp = ffi::ba_rnaptr_get_bool(&srender, c"use_simplify".as_ptr()) != 0;
            if use_simp && (ao != 0 || aor != 0) {
                ffi::ba_rnaptr_set_bool(&mut cscene, c"use_fast_gi".as_ptr(), 1);
                ffi::ba_rnaptr_set_int(&mut cscene, c"ao_bounces".as_ptr(), ao);
                ffi::ba_rnaptr_set_int(&mut cscene, c"ao_bounces_render".as_ptr(), aor);
            } else {
                ffi::ba_rnaptr_set_int(&mut cscene, c"ao_bounces".as_ptr(), 1);
                ffi::ba_rnaptr_set_int(&mut cscene, c"ao_bounces_render".as_ptr(), 1);
            }
        }

        if version <= Ver(3, 0, 25) {
            if ffi::ba_rnaptr_is_set(&cscene, c"samples".as_ptr()) == 0 {
                ffi::ba_rnaptr_set_int(&mut cscene, c"samples".as_ptr(), 128);
            }
            if ffi::ba_rnaptr_is_set(&cscene, c"preview_samples".as_ptr()) == 0 {
                ffi::ba_rnaptr_set_int(&mut cscene, c"preview_samples".as_ptr(), 32);
            }
            if ffi::ba_rnaptr_is_set(&cscene, c"use_adaptive_sampling".as_ptr()) == 0 {
                ffi::ba_rnaptr_set_bool(&mut cscene, c"use_adaptive_sampling".as_ptr(), 0);
                ffi::ba_rnaptr_set_bool(&mut cscene, c"use_preview_adaptive_sampling".as_ptr(), 0);
            }
            if ffi::ba_rnaptr_is_set(&cscene, c"use_denoising".as_ptr()) == 0 {
                ffi::ba_rnaptr_set_bool(&mut cscene, c"use_denoising".as_ptr(), 0);
            }
            if ffi::ba_rnaptr_is_set(&cscene, c"use_preview_denoising".as_ptr()) == 0 {
                ffi::ba_rnaptr_set_bool(&mut cscene, c"use_preview_denoising".as_ptr(), 0);
            }
            let mut f = 0;
            let sp = ffi::ba_rnaptr_idprop_int(&cscene, c"sampling_pattern".as_ptr(), 0, &mut f);
            if ffi::ba_rnaptr_is_set(&cscene, c"sampling_pattern".as_ptr()) == 0 || sp >= 2 {
                // TABULATED_SOBOL = 1
                ffi::ba_rnaptr_set_enum(&mut cscene, c"sampling_pattern".as_ptr(), 1);
            }
            let sq = ffi::ba_rnaptr_idprop_int(&cscene, c"use_square_samples".as_ptr(), 0, &mut f);
            if sq != 0 {
                let s = ffi::ba_rnaptr_get_int(&cscene, c"samples".as_ptr());
                let ps = ffi::ba_rnaptr_get_int(&cscene, c"preview_samples".as_ptr());
                ffi::ba_rnaptr_set_int(&mut cscene, c"samples".as_ptr(), s.saturating_mul(s));
                ffi::ba_rnaptr_set_int(
                    &mut cscene,
                    c"preview_samples".as_ptr(),
                    ps.saturating_mul(ps),
                );
                extern "C" fn sq_vl(vl: *const BaRnaPtr, _ud: *mut c_void) {
                    unsafe {
                        let mut vl_mut = *vl;
                        let s = ffi::ba_rnaptr_get_int(vl, c"samples".as_ptr());
                        ffi::ba_rnaptr_set_int(
                            &mut vl_mut,
                            c"samples".as_ptr(),
                            s.saturating_mul(s),
                        );
                    }
                }
                ffi::ba_rnaptr_coll_foreach(
                    &sptr,
                    c"view_layers".as_ptr(),
                    sq_vl,
                    std::ptr::null_mut(),
                );
                ffi::ba_rnaptr_idprop_set_int(&mut cscene, c"use_square_samples".as_ptr(), 0);
            }
        }

        if version <= Ver(3, 5, 3) {
            if ffi::ba_rnaptr_is_set(&cscene, c"use_light_tree".as_ptr()) == 0 {
                ffi::ba_rnaptr_set_bool(&mut cscene, c"use_light_tree".as_ptr(), 0);
            }
            ffi::ba_rnaptr_set_enum(&mut cscene, c"sampling_pattern".as_ptr(), 1);
        }

        if version <= Ver(4, 2, 52) {
            ffi::ba_rnaptr_set_enum(&mut cscene, c"sampling_pattern".as_ptr(), 1);
        }
    }
}

extern "C" fn migrate_light(id: *mut c_void, bmain: *mut c_void) {
    let version = id_version(bmain, id);
    if version > Ver(2, 76, 5) {
        return;
    }
    let mut ptr = BaRnaPtr::default();
    let mut clight = BaRnaPtr::default();
    unsafe {
        ffi::ba_rnaptr_id(id, &mut ptr);
        if ffi::ba_rnaptr_get_ptr(&ptr, c"cycles".as_ptr(), &mut clight) != 0
            && ffi::ba_rnaptr_is_set(&clight, c"use_multiple_importance_sampling".as_ptr()) == 0
        {
            ffi::ba_rnaptr_set_bool(&mut clight, c"use_multiple_importance_sampling".as_ptr(), 0);
        }
    }
}

extern "C" fn migrate_world(id: *mut c_void, bmain: *mut c_void) {
    let version = id_version(bmain, id);
    if version > Ver(2, 80, 18) {
        return;
    }
    let mut ptr = BaRnaPtr::default();
    let mut cworld = BaRnaPtr::default();
    unsafe {
        ffi::ba_rnaptr_id(id, &mut ptr);
        if ffi::ba_rnaptr_get_ptr(&ptr, c"cycles".as_ptr(), &mut cworld) == 0 {
            return;
        }
        if version <= Ver(2, 76, 9)
            && ffi::ba_rnaptr_is_set(&cworld, c"sample_map_resolution".as_ptr()) == 0
        {
            ffi::ba_rnaptr_set_int(&mut cworld, c"sample_map_resolution".as_ptr(), 256);
        }
        if (version <= Ver(2, 79, 4) || (version >= Ver(2, 80, 0) && version <= Ver(2, 80, 18)))
            && ffi::ba_rnaptr_is_set(&cworld, c"sampling_method".as_ptr()) == 0
        {
            let mut f = 0;
            let sal = ffi::ba_rnaptr_idprop_int(&cworld, c"sample_as_light".as_ptr(), 1, &mut f);
            // NONE=0, AUTOMATIC=1, MANUAL=2
            ffi::ba_rnaptr_set_enum(
                &mut cworld,
                c"sampling_method".as_ptr(),
                if sal != 0 { 2 } else { 0 },
            );
        }
    }
}

extern "C" fn migrate_material(id: *mut c_void, bmain: *mut c_void) {
    let version = id_version(bmain, id);
    if version > Ver(3, 5, 3) {
        return;
    }
    let mut ptr = BaRnaPtr::default();
    let mut cmat = BaRnaPtr::default();
    unsafe {
        ffi::ba_rnaptr_id(id, &mut ptr);
        if ffi::ba_rnaptr_get_ptr(&ptr, c"cycles".as_ptr(), &mut cmat) == 0 {
            return;
        }
        if version <= Ver(2, 76, 5)
            && ffi::ba_rnaptr_is_set(&cmat, c"volume_sampling".as_ptr()) == 0
        {
            // DISTANCE = 0
            ffi::ba_rnaptr_set_enum(&mut cmat, c"volume_sampling".as_ptr(), 0);
        }
        if version <= Ver(2, 79, 2) {
            let mut f = 0;
            let dm = ffi::ba_rnaptr_idprop_int(&cmat, c"displacement_method".as_ptr(), -1, &mut f);
            if dm == -1 {
                ffi::ba_rnaptr_idprop_set_int(&mut cmat, c"displacement_method".as_ptr(), 0);
            }
        }
        if version <= Ver(2, 79, 6) || (version >= Ver(2, 80, 0) && version <= Ver(2, 80, 41)) {
            let mut f = 0;
            let dm = ffi::ba_rnaptr_idprop_int(&cmat, c"displacement_method".as_ptr(), -1, &mut f);
            if dm == -1 {
                ffi::ba_rnaptr_idprop_set_int(&mut cmat, c"displacement_method".as_ptr(), 1);
            }
        }
        if version <= Ver(3, 5, 3) {
            let mut f = 0;
            let sal = ffi::ba_rnaptr_idprop_int(&cmat, c"sample_as_light".as_ptr(), 1, &mut f);
            if sal == 0 {
                // NONE = 0
                ffi::ba_rnaptr_set_enum(&mut cmat, c"emission_sampling".as_ptr(), 0);
            }
        }
    }
}
