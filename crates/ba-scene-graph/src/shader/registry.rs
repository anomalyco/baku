//! Compact Cycles 5.3 socket vocabulary. Required inputs must be connected
//! or have a value; optional ones use Cycles defaults. The fingerprint is
//! derived from these declarations, including the permitted enum labels.
use super::{NodeSpec, OutputSpec, Ty, input};

macro_rules! registry {
    ($($node:ident { $($key:ident : $ty:ident $( [ $($item:literal),* ] )? $( = $req:literal )? $( @ $link:literal )?),* $(,)? }
        -> { $($output:ident : $out:ident),* $(,)? };)*) => {
        pub(super) static SPECS: &[NodeSpec] = &[$(
            NodeSpec {
                name: stringify!($node),
                inputs: &[$(
                    input(stringify!($key), Ty::$ty, false $(|| $req)?, true $(&& $link)?, &[$($($item),*)?]),
                )*],
                outputs: &[$(
                    OutputSpec { name: stringify!($output), ty: Ty::$out },
                )*],
            },
        )*];
        pub const REGISTRY: &str = concat!(
            "BSG1/shader/v2;cycles=5.3.0;options=0;casts=numeric-int;output(surface:closure,displacement:vector);",
            $(stringify!($node), "(",
                $(stringify!($key), ":", stringify!($ty), $("[", $($item, ",",)* "]",)? $("=", stringify!($req),)? $("@", stringify!($link),)? ";",)*
                ")->", $(stringify!($output), ":", stringify!($out), ";",)* ";",
            )*
        );
    };
}

pub(super) use registry;

registry! {
    ambient_occlusion {
        color: Color, distance: F32, inside: Bool, normal: Vector, only_local: Bool, samples: I32 @ false,
    } -> { ao: F32, color: Color };
    attribute {
        attribute: Str = true,
        missing: Color,
        missing_alpha: F32,
    } -> { alpha: F32, color: Color, fac: F32, vector: Vector };
    bevel {
        normal: Vector, radius: F32, samples: I32 @ false,
    } -> { bevel: Vector };
    add_closure {
        closure1: Closure,
        closure2: Closure,
    } -> { closure: Closure };
    background_shader {
        color: Color = true,
        strength: F32 = true,
    } -> { background: Closure };
    brick_texture {
        bias: F32,
        brick_width: F32,
        color1: Color,
        color2: Color,
        mortar: Color,
        mortar_size: F32,
        mortar_smooth: F32,
        offset: F32 @ false,
        offset_frequency: I32 @ false,
        row_height: F32,
        scale: F32,
        squash: F32 @ false,
        squash_frequency: I32 @ false,
        vector: Vector,
    } -> { color: Color, fac: F32 };
    brightness_contrast {
        bright: F32,
        color: Color,
        contrast: F32,
    } -> { color: Color };
    bump {
        distance: F32,
        filter_width: F32,
        height: F32 = true,
        invert: Bool,
        normal: Vector,
        strength: F32 = true,
        use_object_space: Bool,
    } -> { normal: Vector };
    camera_info {
    } -> { view_distance: F32, view_vector: Vector, view_z_depth: F32 };
    checker_texture {
        color1: Color,
        color2: Color,
        scale: F32,
        vector: Vector,
    } -> { color: Color, fac: F32 };
    clamp {
        clamp_type: Enum["minmax", "range"],
        max: F32,
        min: F32,
        value: F32,
    } -> { result: F32 };
    color {
        value: Color @ false,
    } -> { color: Color };
    combine_color {
        b: F32,
        color_type: Enum["hsl", "hsv", "rgb"],
        g: F32,
        r: F32,
    } -> { color: Color };
    combine_xyz {
        x: F32,
        y: F32,
        z: F32,
    } -> { vector: Vector };
    diffuse_bsdf {
        color: Color,
        normal: Vector,
        roughness: F32,
    } -> { BSDF: Closure };
    displacement {
        displacement_method: Enum["both", "bump", "true"],
        height: F32,
        midlevel: F32,
        normal: Vector,
        scale: F32,
        space: Enum["object", "world"],
    } -> { displacement: Vector };
    emission {
        color: Color,
        strength: F32,
    } -> { emission: Closure };
    environment_texture {
        alpha_type: Enum["auto", "straight", "premul"] = true,
        colorspace: Str = true,
        filename: Asset = true,
        interpolation: Enum["closest", "cubic", "linear", "smart"],
        projection: Enum["equirectangular", "mirror_ball"],
        vector: Vector,
    } -> { alpha: F32, color: Color };
    fresnel {
        IOR: F32,
        normal: Vector,
    } -> { fac: F32 };
    gamma {
        color: Color,
        gamma: F32,
    } -> { color: Color };
    geometry {
    } -> { backfacing: F32, incoming: Vector, normal: Vector, parametric: Vector, position: Vector, tangent: Vector, true_normal: Vector };
    glass_bsdf {
        IOR: F32,
        anisotropy: F32,
        color: Color,
        distribution: Enum["beckmann", "ggx", "multi_ggx"],
        normal: Vector,
        rotation: F32,
        roughness: F32,
        tangent: Vector,
        thin_film_ior: F32,
        thin_film_thickness: F32,
    } -> { BSDF: Closure };
    glossy_bsdf {
        anisotropy: F32,
        color: Color,
        distribution: Enum["ashikhmin_shirley", "beckmann", "ggx", "multi_ggx"],
        normal: Vector,
        rotation: F32,
        roughness: F32,
        tangent: Vector,
    } -> { BSDF: Closure };
    gradient_texture {
        gradient_type: Enum["diagonal", "easing", "linear", "quadratic", "quadratic_sphere", "radial", "spherical"],
        vector: Vector,
    } -> { color: Color, fac: F32 };
    hsv {
        color: Color,
        fac: F32,
        hue: F32,
        saturation: F32,
        value: F32,
    } -> { color: Color };
    image_texture {
        alpha_type: Enum["auto", "straight", "premul"] = true,
        colorspace: Str = true,
        extension: Enum["black", "clamp", "mirror", "periodic"],
        filename: Asset = true,
        interpolation: Enum["closest", "cubic", "linear", "smart"],
        projection: Enum["box", "flat", "sphere", "tube"],
        projection_blend: F32 @ false,
        vector: Vector,
    } -> { alpha: F32, color: Color };
    invert {
        color: Color,
        fac: F32,
    } -> { color: Color };
    layer_weight {
        blend: F32,
        normal: Vector,
    } -> { facing: F32, fresnel: F32 };
    ies_light {
        ies: Asset,
        strength: F32,
        vector: Vector,
    } -> { fac: F32 };
    light_falloff {
        strength: F32,
        smooth: F32,
    } -> { constant: F32, linear: F32, quadratic: F32 };
    light_path {
    } -> { diffuse_depth: F32, glossy_depth: F32, is_camera_ray: F32, is_diffuse_ray: F32, is_glossy_ray: F32, is_reflection_ray: F32, is_shadow_ray: F32, is_singular_ray: F32, is_transmission_ray: F32, is_volume_scatter_ray: F32, portal_depth: F32, ray_depth: F32, ray_length: F32, transmission_depth: F32, transparent_depth: F32 };
    map_range {
        clamp: Bool,
        from_max: F32,
        from_min: F32,
        range_type: Enum["linear", "smootherstep", "smoothstep", "stepped"],
        steps: F32,
        to_max: F32,
        to_min: F32,
        value: F32,
    } -> { result: F32 };
    mapping {
        location: Vector,
        mapping_type: Enum["normal", "point", "texture", "vector"],
        rotation: Vector,
        scale: Vector,
        vector: Vector,
    } -> { vector: Vector };
    math {
        math_type: Enum["absolute", "add", "arccosine", "arcsine", "arctan2", "arctangent", "ceil", "compare", "cosh", "cosine", "degrees", "divide", "exponent", "floor", "floored_modulo", "fraction", "greater_than", "inversesqrt", "less_than", "logarithm", "maximum", "minimum", "modulo", "multiply", "multiply_add", "pingpong", "power", "radians", "round", "sign", "sine", "sinh", "smoothmax", "smoothmin", "snap", "sqrt", "subtract", "tangent", "tanh", "trunc", "wrap"],
        use_clamp: Bool,
        value1: F32,
        value2: F32,
        value3: F32,
    } -> { value: F32 };
    mix {
        color1: Color,
        color2: Color,
        fac: F32,
        mix_type: Enum["add", "burn", "color", "darken", "difference", "divide", "dodge", "exclusion", "hue", "lighten", "linear_light", "mix", "multiply", "overlay", "saturation", "screen", "soft_light", "subtract", "value"],
        use_clamp: Bool,
    } -> { color: Color };
    mix_closure {
        closure1: Closure,
        closure2: Closure,
        fac: F32,
    } -> { closure: Closure };
    mix_color {
        a: Color,
        b: Color,
        blend_type: Enum["add", "burn", "color", "darken", "difference", "divide", "dodge", "exclusion", "hue", "lighten", "linear_light", "mix", "multiply", "overlay", "saturation", "screen", "soft_light", "subtract", "value"],
        fac: F32,
        use_clamp: Bool,
        use_clamp_result: Bool,
    } -> { result: Color };
    mix_float {
        a: F32,
        b: F32,
        fac: F32,
        use_clamp: Bool,
    } -> { result: F32 };
    mix_vector {
        a: Vector,
        b: Vector,
        fac: F32,
        use_clamp: Bool,
    } -> { result: Vector };
    mix_vector_non_uniform {
        a: Vector,
        b: Vector,
        fac: Vector,
        use_clamp: Bool,
    } -> { result: Vector };
    noise_texture {
        detail: F32 = true,
        dimensions: Enum["1D", "2D", "3D", "4D"] = true,
        distortion: F32,
        gain: F32,
        lacunarity: F32,
        offset: F32,
        roughness: F32,
        scale: F32 = true,
        type: Enum["fBM", "hetero_terrain", "hybrid_multifractal", "multifractal", "ridged_multifractal"],
        use_normalize: Bool,
        vector: Vector,
        w: F32,
    } -> { color: Color, fac: F32 };
    normal {
        direction: Vector,
        normal: Vector,
    } -> { dot: F32, normal: Vector };
    normal_map {
        attribute: Str,
        base: Enum["displaced", "original"],
        color: Color,
        convention: Enum["directx", "opengl"],
        space: Enum["blender_object", "blender_world", "object", "tangent", "world"],
        strength: F32,
    } -> { normal: Vector };
    object_info {
    } -> { alpha: F32, color: Color, location: Vector, material_index: F32, object_index: F32, random: F32 };
    particle_info {
    } -> { age: F32, angular_velocity: Vector, index: F32, lifetime: F32, location: Vector, random: F32, size: F32, velocity: Vector };
    principled_bsdf {
        alpha: F32 = true,
        anisotropic: F32,
        anisotropic_rotation: F32,
        base_color: Color = true,
        coat_ior: F32,
        coat_normal: Vector,
        coat_roughness: F32,
        coat_tint: Color,
        coat: F32 = true,
        diffuse_roughness: F32,
        distribution: Enum["ggx", "multi_ggx"],
        emission_color: Color = true,
        emission_strength: F32 = true,
        ior: F32 = true,
        metallic: F32 = true,
        normal: Vector,
        roughness: F32 = true,
        sheen_roughness: F32,
        sheen_tint: Color,
        sheen_weight: F32,
        specular_ior_level: F32,
        specular_tint: Color,
        subsurface_anisotropy: F32,
        subsurface_ior: F32,
        subsurface_method: Enum["burley", "random_walk", "random_walk_legacy", "random_walk_skin"],
        subsurface_radius: Vector,
        subsurface_scale: F32,
        subsurface_weight: F32,
        tangent: Vector,
        thin_film_ior: F32,
        thin_film_thickness: F32,
        thin_wall: I32,
        transmission_dispersion_abbe_number: F32,
        transmission_dispersion_scale: F32,
        transmission: F32 = true,
    } -> { BSDF: Closure };
    refraction_bsdf {
        IOR: F32,
        color: Color,
        distribution: Enum["beckmann", "ggx"],
        normal: Vector,
        roughness: F32,
    } -> { BSDF: Closure };
    rgb_ramp {
        fac: F32 = true,
        interpolate: Bool,
        color_ramp: Array = true,
    } -> { alpha: F32, color: Color };
    separate_color {
        color: Color,
        color_type: Enum["hsl", "hsv", "rgb"],
    } -> { b: F32, g: F32, r: F32 };
    separate_xyz {
        vector: Color,
    } -> { x: F32, y: F32, z: F32 };
    sheen_bsdf {
        color: Color,
        distribution: Enum["ashikhmin", "microfiber"],
        normal: Vector,
        roughness: F32,
    } -> { BSDF: Closure };
    sky_texture {
        aerosol_density: F32,
        air_density: F32,
        altitude: F32,
        ground_albedo: F32,
        ozone_density: F32,
        sky_type: Enum["hosek_wilkie", "multiple_scattering", "preetham", "single_scattering"],
        sun_direction: Vector,
        sun_disc: Bool,
        sun_elevation: F32,
        sun_intensity: F32,
        sun_rotation: F32,
        sun_size: F32,
        turbidity: F32,
        vector: Vector,
    } -> { color: Color };
    subsurface_scattering {
        color: Color,
        method: Enum["burley", "random_walk", "random_walk_legacy", "random_walk_skin"],
        normal: Vector,
        radius: Vector,
        scale: F32,
        subsurface_anisotropy: F32,
        subsurface_ior: F32,
        subsurface_roughness: F32,
    } -> { BSSRDF: Closure };
    texture_coordinate {
        from_dupli: Bool,
        ob_tfm_t: Vector @ false,
        ob_tfm_x: Vector @ false,
        ob_tfm_y: Vector @ false,
        ob_tfm_z: Vector @ false,
        use_transform: Bool,
    } -> { UV: Vector, camera: Vector, generated: Vector, normal: Vector, object: Vector, reflection: Vector, window: Vector };
    toon_bsdf {
        color: Color,
        component: Enum["diffuse", "glossy"],
        normal: Vector,
        size: F32,
        smooth: F32,
    } -> { BSDF: Closure };
    translucent_bsdf {
        color: Color,
        normal: Vector,
    } -> { BSDF: Closure };
    transparent_bsdf {
        color: Color,
    } -> { BSDF: Closure };
    value {
        value: F32 @ false,
    } -> { value: F32 };
    vector_displacement {
        displacement_method: Enum["both", "bump", "true"],
        midlevel: F32,
        scale: F32,
        space: Enum["object", "tangent", "world"],
        vector: Color,
    } -> { displacement: Vector };
    vector_map_range {
        from_max: Vector,
        from_min: Vector,
        range_type: Enum["linear", "smootherstep", "smoothstep", "stepped"],
        steps: Vector,
        to_max: Vector,
        to_min: Vector,
        use_clamp: Bool,
        vector: Vector,
    } -> { vector: Vector };
    vector_math {
        math_type: Enum["absolute", "add", "ceil", "cosine", "cross_product", "distance", "divide", "dot_product", "faceforward", "floor", "fraction", "length", "maximum", "minimum", "modulo", "multiply", "multiply_add", "normalize", "power", "project", "reflect", "refract", "round", "scale", "sign", "sine", "snap", "subtract", "tangent", "wrap"],
        scale: F32,
        vector1: Vector,
        vector2: Vector,
        vector3: Vector,
    } -> { value: F32, vector: Vector };
    voronoi_texture {
        detail: F32,
        dimensions: Enum["1D", "2D", "3D", "4D"],
        exponent: F32,
        feature: Enum["distance_to_edge", "f1", "f2", "n_sphere_radius", "smooth_f1"],
        lacunarity: F32,
        metric: Enum["chebychev", "euclidean", "manhattan", "minkowski"],
        randomness: F32,
        roughness: F32,
        scale: F32,
        smoothness: F32,
        use_normalize: Bool,
        vector: Vector,
        w: F32,
    } -> { color: Color, distance: F32, position: Vector, radius: F32, w: F32 };
    wave_texture {
        bands_direction: Enum["diagonal", "x", "y", "z"],
        detail: F32,
        detail_roughness: F32,
        detail_scale: F32,
        distortion: F32,
        phase: F32,
        profile: Enum["saw", "sine", "tri"],
        rings_direction: Enum["spherical", "x", "y", "z"],
        scale: F32,
        vector: Vector,
        wave_type: Enum["bands", "rings"],
    } -> { color: Color, fac: F32 };
    white_noise_texture {
        dimensions: Enum["1D", "2D", "3D", "4D"],
        vector: Vector,
        w: F32,
    } -> { color: Color, value: F32 };
}
