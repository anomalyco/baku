//! Additional reflected Cycles 5.3 nodes accepted by the worker on the
//! compact wire. Keep the base schema fingerprint for deployed readers.
//! Output is implicit; conversions involving strings/closures and internal
//! sockets are not connectable by the worker.
use super::{NodeSpec, OutputSpec, Ty, input};

super::registry::registry! {
    absorption_volume {
        color: Color,
        density: F32,
    } -> { volume: Closure };
    blackbody {
        temperature: F32,
    } -> { color: Color };
    boolean_math {
        boolean1: I32,
        boolean2: I32,
        math_type: Enum["and", "imply", "nand", "nimply", "nor", "not", "or", "xnor", "xor"],
    } -> { boolean: I32 };
    convert_color_to_color {
        value_color: Color,
    } -> { value_color: Color };
    convert_color_to_float {
        value_color: Color,
    } -> { value_float: F32 };
    convert_color_to_int {
        value_color: Color,
    } -> { value_int: I32 };
    convert_color_to_normal {
        value_color: Color,
    } -> { value_normal: Vector };
    convert_color_to_point {
        value_color: Color,
    } -> { value_point: Vector };
    convert_color_to_vector {
        value_color: Color,
    } -> { value_vector: Vector };
    convert_float_to_color {
        value_float: F32,
    } -> { value_color: Color };
    convert_float_to_float {
        value_float: F32,
    } -> { value_float: F32 };
    convert_float_to_int {
        value_float: F32,
    } -> { value_int: I32 };
    convert_float_to_normal {
        value_float: F32,
    } -> { value_normal: Vector };
    convert_float_to_point {
        value_float: F32,
    } -> { value_point: Vector };
    convert_float_to_vector {
        value_float: F32,
    } -> { value_vector: Vector };
    convert_int_to_color {
        value_int: I32,
    } -> { value_color: Color };
    convert_int_to_float {
        value_int: I32,
    } -> { value_float: F32 };
    convert_int_to_int {
        value_int: I32,
    } -> { value_int: I32 };
    convert_int_to_normal {
        value_int: I32,
    } -> { value_normal: Vector };
    convert_int_to_point {
        value_int: I32,
    } -> { value_point: Vector };
    convert_int_to_vector {
        value_int: I32,
    } -> { value_vector: Vector };
    convert_normal_to_color {
        value_normal: Vector,
    } -> { value_color: Color };
    convert_normal_to_float {
        value_normal: Vector,
    } -> { value_float: F32 };
    convert_normal_to_int {
        value_normal: Vector,
    } -> { value_int: I32 };
    convert_normal_to_normal {
        value_normal: Vector,
    } -> { value_normal: Vector };
    convert_normal_to_point {
        value_normal: Vector,
    } -> { value_point: Vector };
    convert_normal_to_vector {
        value_normal: Vector,
    } -> { value_vector: Vector };
    convert_point_to_color {
        value_point: Vector,
    } -> { value_color: Color };
    convert_point_to_float {
        value_point: Vector,
    } -> { value_float: F32 };
    convert_point_to_int {
        value_point: Vector,
    } -> { value_int: I32 };
    convert_point_to_normal {
        value_point: Vector,
    } -> { value_normal: Vector };
    convert_point_to_point {
        value_point: Vector,
    } -> { value_point: Vector };
    convert_point_to_vector {
        value_point: Vector,
    } -> { value_vector: Vector };
    convert_vector_to_color {
        value_vector: Vector,
    } -> { value_color: Color };
    convert_vector_to_float {
        value_vector: Vector,
    } -> { value_float: F32 };
    convert_vector_to_int {
        value_vector: Vector,
    } -> { value_int: I32 };
    convert_vector_to_normal {
        value_vector: Vector,
    } -> { value_normal: Vector };
    convert_vector_to_point {
        value_vector: Vector,
    } -> { value_point: Vector };
    convert_vector_to_vector {
        value_vector: Vector,
    } -> { value_vector: Vector };
    float_curve {
        extrapolate: Bool,
        fac: F32,
        max_x: F32 @ false,
        min_x: F32 @ false,
        value: F32,
    } -> { value: F32 };
    gabor_texture {
        anisotropy: F32,
        frequency: F32,
        orientation_2d: F32,
        orientation_3d: Vector,
        scale: F32,
        type: Enum["2D", "3D"],
        vector: Vector,
    } -> { intensity: F32, phase: F32, value: F32 };
    get_vector_component {
        index: I32,
        vector: Vector,
    } -> { value: F32 };
    hair_bsdf {
        color: Color,
        component: Enum["reflection", "transmission"],
        offset: F32,
        roughness_u: F32,
        roughness_v: F32,
        tangent: Vector,
    } -> { BSDF: Closure };
    hair_info {
    } -> { index: F32, intercept: F32, is_strand: F32, size: F32, tangent_normal: Vector, thickness: F32 };
    holdout {
    } -> { holdout: Closure };
    integer_math {
        math_type: Enum["absolute", "add", "divide", "divide_ceil", "divide_floor", "divide_round", "floored_modulo", "gcd", "lcm", "maximum", "minimum", "modulo", "multiply", "multiply_add", "negate", "power", "sign", "subtract"],
        value1: I32,
        value2: I32,
        value3: I32,
    } -> { value: I32 };
    magic_texture {
        depth: I32 @ false,
        distortion: F32,
        scale: F32,
        vector: Vector,
    } -> { color: Color, fac: F32 };
    metallic_bsdf {
        anisotropy: F32,
        color: Color,
        distribution: Enum["beckmann", "ggx", "multi_ggx"],
        edge_tint: Color,
        fresnel_type: Enum["f82", "physical_conductor"],
        ior: Vector,
        k: Vector,
        normal: Vector,
        rotation: F32,
        roughness: F32,
        tangent: Vector,
        thin_film_ior: F32,
        thin_film_thickness: F32,
    } -> { BSDF: Closure };
    mix_closure_weight {
        fac: F32,
        weight: F32,
    } -> { weight1: F32, weight2: F32 };
    point_info {
    } -> { position: Vector, radius: F32, random: F32 };
    principled_hair_bsdf {
        R: F32,
        TRT: F32,
        TT: F32,
        absorption_coefficient: Vector,
        aspect_ratio: F32,
        coat: F32,
        color: Color,
        ior: F32,
        melanin: F32,
        melanin_redness: F32,
        model: Enum["Chiang", "Huang"],
        offset: F32,
        parametrization: Enum["Absorption coefficient", "Direct coloring", "Melanin concentration"],
        radial_roughness: F32,
        random: F32,
        random_color: F32,
        random_roughness: F32,
        roughness: F32,
        tint: Color,
    } -> { BSDF: Closure };
    principled_volume {
        absorption_color: Color,
        anisotropy: F32,
        blackbody_intensity: F32,
        blackbody_tint: Color,
        color: Color,
        color_attribute: Str,
        density: F32,
        density_attribute: Str,
        emission_color: Color,
        emission_strength: F32,
        temperature: F32,
        temperature_attribute: Str,
    } -> { volume: Closure };
    radial_tiling {
        r_gon_roundness: F32,
        r_gon_sides: F32,
        use_normalize: Bool,
        vector: Vector,
    } -> { max_unit_parameter: F32, segment_coordinates: Vector, segment_id: F32, x_axis_A_angle_bisector: F32 };
    ray_portal_bsdf {
        color: Color,
        direction: Vector,
        position: Vector,
    } -> { BSDF: Closure };
    raycast {
        direction: Vector,
        length: F32,
        only_local: Bool,
        position: Vector,
    } -> { hit_distance: F32, hit_normal: Vector, hit_position: Vector, is_hit: F32, is_self_hit: F32 };
    rgb_curves {
        extrapolate: Bool,
        fac: F32,
        max_x: F32 @ false,
        min_x: F32 @ false,
        value: Color,
    } -> { value: Color };
    rgb_to_bw {
        color: Color,
    } -> { val: F32 };
    scatter_volume {
        IOR: F32,
        alpha: F32,
        anisotropy: F32,
        backscatter: F32,
        color: Color,
        density: F32,
        diameter: F32,
        phase: Enum["Draine", "Fournier-Forand", "Henyey-Greenstein", "Mie", "Rayleigh"],
    } -> { volume: Closure };
    scene_time {
    } -> { frame: F32, seconds: F32 };
    set_normal {
        direction: Vector,
    } -> { normal: Vector };
    tangent {
        attribute: Str,
        axis: Enum["x", "y", "z"],
        direction_type: Enum["radial", "uv_map"],
    } -> { tangent: Vector };
    uvmap {
        attribute: Str,
        from_dupli: Bool,
    } -> { UV: Vector };
    vector_curves {
        extrapolate: Bool,
        fac: F32,
        max_x: F32 @ false,
        min_x: F32 @ false,
        value: Vector,
    } -> { value: Vector };
    vector_rotate {
        angle: F32,
        axis: Vector,
        center: Vector,
        invert: Bool,
        rotate_type: Enum["axis", "euler_xyz", "x_axis", "y_axis", "z_axis"],
        rotation: Vector,
        vector: Vector,
    } -> { vector: Vector };
    vector_transform {
        convert_from: Enum["camera", "object", "world"],
        convert_to: Enum["camera", "object", "world"],
        transform_type: Enum["normal", "point", "vector"],
        vector: Vector,
    } -> { vector: Vector };
    vertex_color {
        layer_name: Str,
    } -> { alpha: F32, color: Color };
    volume_coefficients {
        IOR: F32,
        absorption_coeffs: Vector,
        alpha: F32,
        anisotropy: F32,
        backscatter: F32,
        diameter: F32,
        emission_coeffs: Vector,
        phase: Enum["Draine", "Fournier-Forand", "Henyey-Greenstein", "Mie", "Rayleigh"],
        scatter_coeffs: Vector,
    } -> { volume: Closure };
    volume_info {
    } -> { color: Color, density: F32, flame: F32, temperature: F32 };
    wavelength {
        wavelength: F32,
    } -> { color: Color };
    wireframe {
        size: F32,
        use_pixel_size: Bool,
    } -> { fac: F32 };
}
