//! Nine fabrics in SI units.
//!
//! Sources: bending, shear and extension from published KES-F and FAST tables
//! (1 gf·cm²/cm of bending is 98 µN·m, 1 gf/(cm·°) of shear is 56 N/m). Tension
//! is the slope up to 100 gf/cm (98 N/m), what garments see when worn, not the
//! steeper one near rupture. Bias bending follows Cooper: it lies between a
//! quarter of warp plus weft, for threads that turn freely, and their mean.
use super::Material;
use crate::Result;

const NAMES: [&str; 9] = [
    "silk_charmeuse",
    "chiffon",
    "cotton_poplin",
    "knit_jersey",
    "heavy_fleece",
    "linen",
    "wool_suiting",
    "heavy_denim",
    "leather",
];

impl Material {
    /// Fabrics that `named` knows.
    pub const NAMES: [&'static str; 9] = NAMES;

    pub fn named(name: &str) -> Result<Self> {
        Ok(match name {
            "silk_charmeuse" => Self::silk_charmeuse(),
            "chiffon" => Self::chiffon(),
            "cotton_poplin" => Self::cotton_poplin(),
            "knit_jersey" => Self::knit_jersey(),
            "heavy_fleece" => Self::heavy_fleece(),
            "linen" => Self::linen(),
            "wool_suiting" => Self::wool_suiting(),
            "heavy_denim" => Self::heavy_denim(),
            "leather" => Self::leather(),
            _ => {
                return Err(format!(
                    "unknown fabric '{name}', use one of {}",
                    NAMES.join(", ")
                ));
            }
        })
    }

    /// 19 momme satin: slick, heavy for its softness, runs like a liquid.
    pub fn silk_charmeuse() -> Self {
        Self {
            name: "silk_charmeuse".into(),
            kg_m2: 0.082,
            stretch: [6000., 5000.],
            // Long floats let the threads slide: the least shear of all wovens.
            shear: 12.,
            poisson: 0.1,
            max_stretch: [0.03, 0.03],
            // 5-end satin of 69 g/m²: 0.046 and 0.014 gf·cm²/cm, softer once washed.
            bend: [3.2e-6, 1.4e-6, 1.6e-6],
            bend_hardening: 1.3e-7,
            crease_angle: 3.2,
            crease_rate: 0.4,
            damping: [0.0001, 0.0004],
            thickness: 0.00018,
            friction: [0.26, 0.2],
            body_friction: [0.22, 0.18],
            drag: 1.1,
            skin_drag: 0.04,
            lift: 0.6,
        }
    }

    /// Open plain weave of hard twisted yarn: hardly any weight, yet springy.
    pub fn chiffon() -> Self {
        Self {
            name: "chiffon".into(),
            kg_m2: 0.038,
            stretch: [4000., 3000.],
            shear: 14.,
            poisson: 0.1,
            max_stretch: [0.04, 0.05],
            // Plain silk of 34 g/m²: 0.028 and 0.020 gf·cm²/cm, softer once washed.
            bend: [2.1e-6, 1.6e-6, 1.7e-6],
            bend_hardening: 6e-8,
            crease_angle: 3.8,
            crease_rate: 0.3,
            // So light that damped threads would shake on a fine mesh.
            damping: [0., 0.0004],
            thickness: 0.00012,
            friction: [0.38, 0.3],
            body_friction: [0.28, 0.22],
            // Air passes through.
            drag: 0.8,
            skin_drag: 0.06,
            lift: 0.4,
        }
    }

    /// Pressed shirting.
    pub fn cotton_poplin() -> Self {
        Self {
            name: "cotton_poplin".into(),
            kg_m2: 0.118,
            // 3 % and 3.4 % at 100 gf/cm.
            stretch: [4000., 3000.],
            shear: 40.,
            poisson: 0.1,
            max_stretch: [0.025, 0.03],
            // Shirtings span 2.5 to 12.7 µN·m; this one still has its finish.
            bend: [9.5e-6, 4.8e-6, 5.4e-6],
            bend_hardening: 2.5e-7,
            crease_angle: 2.9,
            crease_rate: 1.,
            damping: [0.0001, 0.0004],
            thickness: 0.00025,
            friction: [0.7, 0.45],
            body_friction: [0.42, 0.35],
            drag: 1.1,
            skin_drag: 0.05,
            lift: 0.6,
        }
    }

    /// Cotton single jersey, wales along the warp.
    pub fn knit_jersey() -> Self {
        Self {
            name: "knit_jersey".into(),
            kg_m2: 0.16,
            // Loops open before threads stretch: 12 % along, 25 % across at 98 N/m.
            stretch: [800., 390.],
            shear: 27.,
            poisson: 0.3,
            max_stretch: [0.2, 0.35],
            // 0.025 to 0.05 gf·cm²/cm along the wales, half of it across.
            bend: [3e-6, 1.7e-6, 1.9e-6],
            bend_hardening: 1.4e-6,
            crease_angle: 4.,
            crease_rate: 0.3,
            damping: [0.0001, 0.0004],
            thickness: 0.0006,
            friction: [0.75, 0.6],
            body_friction: [0.4, 0.32],
            drag: 1.1,
            skin_drag: 0.07,
            lift: 0.6,
        }
    }

    /// Brushed sweatshirt fleece. No published bending values were found; these
    /// follow from weight and thickness between jersey and interlock knits.
    pub fn heavy_fleece() -> Self {
        Self {
            name: "heavy_fleece".into(),
            kg_m2: 0.34,
            stretch: [1600., 900.],
            shear: 60.,
            poisson: 0.25,
            max_stretch: [0.12, 0.2],
            bend: [2.2e-5, 1.7e-5, 1.8e-5],
            bend_hardening: 6e-6,
            crease_angle: 5.,
            crease_rate: 0.2,
            damping: [0.0001, 0.0004],
            thickness: 0.0022,
            friction: [0.85, 0.7],
            body_friction: [0.45, 0.38],
            drag: 1.2,
            skin_drag: 0.1,
            lift: 0.6,
        }
    }

    /// Finished dress linen: crisp, sheds little, creases where it is bent.
    pub fn linen() -> Self {
        Self {
            name: "linen".into(),
            kg_m2: 0.165,
            // Flax hardly gives: 1.5 % at 500 gf/cm.
            stretch: [7000., 6000.],
            shear: 30.,
            poisson: 0.1,
            max_stretch: [0.015, 0.02],
            // 0.285 gf·cm²/cm finished, 0.49 raw, and a drape coefficient of 75 %.
            bend: [4.2e-5, 3.1e-5, 2.9e-5],
            bend_hardening: 6e-7,
            crease_angle: 2.7,
            crease_rate: 1.2,
            damping: [0.0001, 0.0004],
            thickness: 0.0004,
            friction: [0.8, 0.65],
            body_friction: [0.36, 0.3],
            drag: 1.1,
            skin_drag: 0.05,
            lift: 0.6,
        }
    }

    /// Worsted twill for jackets and trousers: soft weight that springs back.
    pub fn wool_suiting() -> Self {
        Self {
            name: "wool_suiting".into(),
            kg_m2: 0.25,
            stretch: [4000., 2800.],
            shear: 38.,
            poisson: 0.1,
            max_stretch: [0.035, 0.05],
            // 211 to 250 g/m²: 10.6 to 17 along the warp, 7.6 to 11 across.
            bend: [1.4e-5, 9.5e-6, 9.5e-6],
            bend_hardening: 1e-6,
            crease_angle: 4.2,
            crease_rate: 0.3,
            damping: [0.0001, 0.0004],
            thickness: 0.0005,
            friction: [0.85, 0.7],
            body_friction: [0.45, 0.4],
            drag: 1.1,
            skin_drag: 0.07,
            lift: 0.6,
        }
    }

    /// 14 ounce 3/1 twill, one wash.
    pub fn heavy_denim() -> Self {
        Self {
            name: "heavy_denim".into(),
            kg_m2: 0.475,
            stretch: [9000., 6000.],
            // 3.5 gf/(cm·°).
            shear: 190.,
            poisson: 0.1,
            max_stretch: [0.015, 0.02],
            // 0.273 gf·cm²/cm at 354 g/m², which grows with the cube of the weight.
            bend: [1.5e-4, 7e-5, 8.2e-5],
            bend_hardening: 4e-6,
            crease_angle: 2.2,
            crease_rate: 0.6,
            damping: [0.0001, 0.0004],
            thickness: 0.001,
            friction: [0.75, 0.55],
            body_friction: [0.4, 0.33],
            drag: 1.1,
            skin_drag: 0.05,
            lift: 0.6,
        }
    }

    /// Cow nappa of 1.1 mm. No threads, so nearly alike in every direction.
    pub fn leather() -> Self {
        Self {
            name: "leather".into(),
            kg_m2: 0.75,
            stretch: [9000., 8000.],
            // An even sheet: stretch / (2 (1 + poisson)).
            shear: 3200.,
            poisson: 0.35,
            max_stretch: [0.05, 0.06],
            // From bending lengths of 2.4 to 3.2 cm and drape coefficients above 80 %.
            bend: [2.4e-4, 2.2e-4, 2.3e-4],
            bend_hardening: 3e-6,
            crease_angle: 3.5,
            crease_rate: 0.4,
            damping: [0.0001, 0.0004],
            thickness: 0.0011,
            friction: [0.7, 0.6],
            body_friction: [0.55, 0.48],
            drag: 1.1,
            skin_drag: 0.03,
            lift: 0.6,
        }
    }
}

#[test]
fn every_name_gives_a_valid_fabric_of_that_name() {
    for name in Material::NAMES {
        let fabric = Material::named(name).unwrap();
        assert_eq!(fabric.name, name);
        fabric.validate().unwrap();
    }
    let error = Material::named("felt").unwrap_err();
    assert!(
        error.contains("'felt'") && error.contains("wool_suiting"),
        "{error}"
    );
}
