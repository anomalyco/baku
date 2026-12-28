//! Fabrics in SI units.
//!
//! Sources: bending, shear and extension from published KES-F and FAST tables
//! (1 gf·cm²/cm of bending is 98 µN·m, 1 gf/(cm·°) of shear is 56 N/m). Tension
//! is the slope up to 100 gf/cm (98 N/m), what garments see when worn, not the
//! steeper one near rupture. Bias bending follows Cooper: it lies between a
//! quarter of warp plus weft, for threads that turn freely, and their mean.
use super::Material;
use crate::Result;

const NAMES: [&str; 37] = [
    "silk_charmeuse",
    "chiffon",
    "cotton_poplin",
    "knit_jersey",
    "heavy_fleece",
    "linen",
    "wool_suiting",
    "heavy_denim",
    "leather",
    "satin",
    "crepe",
    "rib",
    "twill",
    "gabardine",
    "corduroy",
    "tweed",
    "flannel",
    "canvas",
    "wool_coating",
    "knit",
    "lambswool",
    "velvet",
    "suede",
    "nylon",
    "tulle",
    "washed_denim",
    "raw_denim",
    "worn_denim",
    "hide",
    "silk",
    "poplin",
    "jersey",
    "fleece",
    "wool",
    "suiting",
    "coating",
    "denim",
];

impl Material {
    /// Fabrics that `named` knows.
    pub const NAMES: [&'static str; 37] = NAMES;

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
            "satin" => Self::satin(),
            "crepe" => Self::crepe(),
            "rib" => Self::rib(),
            "twill" => Self::twill(),
            "gabardine" => Self::gabardine(),
            "corduroy" => Self::corduroy(),
            "tweed" => Self::tweed(),
            "flannel" => Self::flannel(),
            "canvas" => Self::canvas(),
            "wool_coating" => Self::wool_coating(),
            "knit" => Self::knit(),
            "lambswool" => Self::lambswool(),
            "velvet" => Self::velvet(),
            "suede" => Self::suede(),
            "nylon" => Self::nylon(),
            "tulle" => Self::tulle(),
            "washed_denim" => Self::washed_denim(),
            "raw_denim" => Self::raw_denim(),
            "worn_denim" => Self::worn_denim(),
            "hide" => Self::hide(),
            "silk" => Self::silk_charmeuse().called("silk"),
            "poplin" => Self::cotton_poplin().called("poplin"),
            "jersey" => Self::knit_jersey().called("jersey"),
            "fleece" => Self::heavy_fleece().called("fleece"),
            "wool" => Self::wool_suiting().called("wool"),
            "suiting" => Self::wool_suiting().called("suiting"),
            "coating" => Self::wool_coating().called("coating"),
            "denim" => Self::heavy_denim().called("denim"),
            _ => {
                return Err(format!(
                    "unknown fabric '{name}', use one of {}",
                    NAMES.join(", ")
                ));
            }
        })
    }

    fn called(mut self, name: &'static str) -> Self {
        self.name = name.into();
        self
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

    /// Silk satin: heavier than charmeuse with a firm hand and a liquid sheen.
    pub fn satin() -> Self {
        Self {
            name: "satin".into(),
            kg_m2: 0.125,
            stretch: [5000., 4200.],
            shear: 16.,
            poisson: 0.12,
            max_stretch: [0.03, 0.03],
            bend: [5.5e-6, 3.2e-6, 3.5e-6],
            bend_hardening: 2e-7,
            crease_angle: 3.,
            crease_rate: 0.45,
            damping: [0.0001, 0.0004],
            thickness: 0.00022,
            friction: [0.3, 0.24],
            body_friction: [0.24, 0.2],
            drag: 1.1,
            skin_drag: 0.04,
            lift: 0.55,
        }
    }

    /// High-twist crepe: pebbled surface, springy and fairly forgiving.
    pub fn crepe() -> Self {
        Self {
            name: "crepe".into(),
            kg_m2: 0.19,
            stretch: [900., 650.],
            shear: 20.,
            poisson: 0.2,
            max_stretch: [0.1, 0.14],
            bend: [3.6e-6, 2.9e-6, 3.0e-6],
            bend_hardening: 2e-7,
            crease_angle: 3.4,
            crease_rate: 0.5,
            damping: [0.0001, 0.0004],
            thickness: 0.00055,
            friction: [0.6, 0.45],
            body_friction: [0.36, 0.3],
            drag: 1.1,
            skin_drag: 0.06,
            lift: 0.55,
        }
    }

    /// Rib knit: strong wales, pulled in across, with little bending stiffness.
    pub fn rib() -> Self {
        Self {
            name: "rib".into(),
            kg_m2: 0.21,
            stretch: [300., 100.],
            shear: 20.,
            poisson: 0.3,
            max_stretch: [0.25, 0.4],
            bend: [4.5e-6, 2.8e-6, 3.0e-6],
            bend_hardening: 6e-7,
            crease_angle: 3.8,
            crease_rate: 0.25,
            damping: [0.0001, 0.0004],
            thickness: 0.001,
            friction: [0.8, 0.65],
            body_friction: [0.45, 0.38],
            drag: 1.15,
            skin_drag: 0.08,
            lift: 0.6,
        }
    }

    /// Worsted twill: crisp diagonal rib, good recovery.
    pub fn twill() -> Self {
        Self {
            name: "twill".into(),
            kg_m2: 0.26,
            stretch: [1500., 1200.],
            shear: 28.,
            poisson: 0.12,
            max_stretch: [0.03, 0.04],
            bend: [2.0e-5, 1.6e-5, 1.7e-5],
            bend_hardening: 1.2e-6,
            crease_angle: 3.2,
            crease_rate: 0.6,
            damping: [0.0001, 0.0004],
            thickness: 0.00065,
            friction: [0.8, 0.65],
            body_friction: [0.42, 0.35],
            drag: 1.1,
            skin_drag: 0.06,
            lift: 0.6,
        }
    }

    /// Worsted gabardine: steep twill, dense and slick along the wale.
    pub fn gabardine() -> Self {
        Self {
            name: "gabardine".into(),
            kg_m2: 0.24,
            stretch: [2600., 1800.],
            shear: 85.,
            poisson: 0.1,
            max_stretch: [0.025, 0.035],
            bend: [1.6e-5, 1.1e-5, 1.1e-5],
            bend_hardening: 1e-6,
            crease_angle: 3.,
            crease_rate: 0.5,
            damping: [0.0001, 0.0004],
            thickness: 0.00055,
            friction: [0.7, 0.55],
            body_friction: [0.4, 0.33],
            drag: 1.1,
            skin_drag: 0.05,
            lift: 0.6,
        }
    }

    /// Cotton corduroy: cut-pile wales, thicker and stiffer along the warp.
    pub fn corduroy() -> Self {
        Self {
            name: "corduroy".into(),
            kg_m2: 0.3,
            stretch: [2200., 1500.],
            shear: 55.,
            poisson: 0.1,
            max_stretch: [0.025, 0.035],
            bend: [3.0e-5, 1.2e-5, 1.6e-5],
            bend_hardening: 2e-6,
            crease_angle: 2.5,
            crease_rate: 0.8,
            damping: [0.0001, 0.0004],
            thickness: 0.0015,
            friction: [0.85, 0.7],
            body_friction: [0.45, 0.38],
            drag: 1.15,
            skin_drag: 0.07,
            lift: 0.6,
        }
    }

    /// Wool tweed: coarse, elastic and a little bulky.
    pub fn tweed() -> Self {
        Self {
            name: "tweed".into(),
            kg_m2: 0.34,
            stretch: [1800., 1500.],
            shear: 60.,
            poisson: 0.12,
            max_stretch: [0.03, 0.04],
            bend: [3.4e-5, 2.8e-5, 2.7e-5],
            bend_hardening: 2.5e-6,
            crease_angle: 3.6,
            crease_rate: 0.4,
            damping: [0.0001, 0.0004],
            thickness: 0.0012,
            friction: [0.9, 0.75],
            body_friction: [0.5, 0.42],
            drag: 1.2,
            skin_drag: 0.08,
            lift: 0.6,
        }
    }

    /// Brushed wool flannel: soft, warm and matte.
    pub fn flannel() -> Self {
        Self {
            name: "flannel".into(),
            kg_m2: 0.28,
            stretch: [1200., 900.],
            shear: 30.,
            poisson: 0.12,
            max_stretch: [0.04, 0.05],
            bend: [2.2e-5, 1.8e-5, 1.6e-5],
            bend_hardening: 1.5e-6,
            crease_angle: 3.5,
            crease_rate: 0.25,
            damping: [0.0001, 0.0004],
            thickness: 0.0014,
            friction: [0.9, 0.75],
            body_friction: [0.48, 0.4],
            drag: 1.2,
            skin_drag: 0.08,
            lift: 0.6,
        }
    }

    /// Cotton canvas duck: tight, heavy weave that stands on its own.
    pub fn canvas() -> Self {
        Self {
            name: "canvas".into(),
            kg_m2: 0.46,
            stretch: [6000., 4500.],
            shear: 130.,
            poisson: 0.12,
            max_stretch: [0.015, 0.02],
            bend: [1.3e-4, 9e-5, 9e-5],
            bend_hardening: 3e-6,
            crease_angle: 2.4,
            crease_rate: 0.8,
            damping: [0.0001, 0.0004],
            thickness: 0.0011,
            friction: [0.85, 0.7],
            body_friction: [0.45, 0.38],
            drag: 1.15,
            skin_drag: 0.05,
            lift: 0.6,
        }
    }

    /// Heavy wool coating: thick, dense and slow to crease.
    pub fn wool_coating() -> Self {
        Self {
            name: "wool_coating".into(),
            kg_m2: 0.46,
            stretch: [1300., 1000.],
            shear: 30.,
            poisson: 0.1,
            max_stretch: [0.04, 0.05],
            bend: [4.0e-5, 3.2e-5, 3.1e-5],
            bend_hardening: 2e-6,
            crease_angle: 4.,
            crease_rate: 0.2,
            damping: [0.0001, 0.0004],
            thickness: 0.0018,
            friction: [0.9, 0.75],
            body_friction: [0.5, 0.42],
            drag: 1.2,
            skin_drag: 0.09,
            lift: 0.6,
        }
    }

    /// Chunky wool knit: stretchy, thick and softly draped.
    pub fn knit() -> Self {
        Self {
            name: "knit".into(),
            kg_m2: 0.34,
            stretch: [45., 28.],
            shear: 9.,
            poisson: 0.3,
            max_stretch: [0.45, 0.6],
            bend: [1.6e-5, 1.1e-5, 1.2e-5],
            bend_hardening: 4e-6,
            crease_angle: 4.2,
            crease_rate: 0.15,
            damping: [0.0001, 0.0004],
            thickness: 0.0028,
            friction: [0.85, 0.7],
            body_friction: [0.48, 0.4],
            drag: 1.2,
            skin_drag: 0.1,
            lift: 0.6,
        }
    }

    /// Lambswool scarf: loosely woven, soft and a little felted.
    pub fn lambswool() -> Self {
        Self {
            name: "lambswool".into(),
            kg_m2: 0.23,
            stretch: [260., 200.],
            shear: 7.,
            poisson: 0.2,
            max_stretch: [0.18, 0.25],
            bend: [7.0e-6, 5.5e-6, 6.0e-6],
            bend_hardening: 8e-7,
            crease_angle: 3.8,
            crease_rate: 0.15,
            damping: [0.0001, 0.0004],
            thickness: 0.0035,
            friction: [0.85, 0.7],
            body_friction: [0.5, 0.42],
            drag: 1.2,
            skin_drag: 0.09,
            lift: 0.6,
        }
    }

    /// Cotton velvet: dense cut pile with a deep, soft pile.
    pub fn velvet() -> Self {
        Self {
            name: "velvet".into(),
            kg_m2: 0.28,
            stretch: [500., 350.],
            shear: 12.,
            poisson: 0.2,
            max_stretch: [0.06, 0.08],
            bend: [7.0e-6, 5.0e-6, 5.2e-6],
            bend_hardening: 4e-7,
            crease_angle: 3.6,
            crease_rate: 0.3,
            damping: [0.0001, 0.0004],
            thickness: 0.0013,
            friction: [0.65, 0.5],
            body_friction: [0.4, 0.32],
            drag: 1.15,
            skin_drag: 0.07,
            lift: 0.65,
        }
    }

    /// Brushed suede: thick, matte and slightly stiff.
    pub fn suede() -> Self {
        Self {
            name: "suede".into(),
            kg_m2: 0.55,
            stretch: [1800., 1600.],
            shear: 120.,
            poisson: 0.3,
            max_stretch: [0.05, 0.06],
            bend: [9e-5, 8e-5, 8.2e-5],
            bend_hardening: 2e-6,
            crease_angle: 3.6,
            crease_rate: 0.4,
            damping: [0.0001, 0.0004],
            thickness: 0.0012,
            friction: [0.8, 0.65],
            body_friction: [0.55, 0.48],
            drag: 1.15,
            skin_drag: 0.05,
            lift: 0.6,
        }
    }

    /// Ripstop nylon: light, slick and springy.
    pub fn nylon() -> Self {
        Self {
            name: "nylon".into(),
            kg_m2: 0.075,
            stretch: [1600., 1500.],
            shear: 60.,
            poisson: 0.15,
            max_stretch: [0.12, 0.12],
            bend: [1e-5, 8e-6, 8.5e-6],
            bend_hardening: 3e-6,
            crease_angle: 3.2,
            crease_rate: 0.7,
            damping: [0.0001, 0.0004],
            thickness: 0.00015,
            friction: [0.3, 0.24],
            body_friction: [0.24, 0.2],
            drag: 0.9,
            skin_drag: 0.03,
            lift: 0.45,
        }
    }

    /// Stiff net tulle: almost weightless, crisp and open.
    pub fn tulle() -> Self {
        Self {
            name: "tulle".into(),
            kg_m2: 0.022,
            stretch: [300., 250.],
            shear: 30.,
            poisson: 0.2,
            max_stretch: [0.12, 0.15],
            bend: [8e-6, 6.4e-6, 6.6e-6],
            bend_hardening: 2e-7,
            crease_angle: 4.5,
            crease_rate: 0.25,
            damping: [0., 0.0004],
            thickness: 0.0002,
            friction: [0.5, 0.38],
            body_friction: [0.3, 0.24],
            drag: 0.85,
            skin_drag: 0.05,
            lift: 0.45,
        }
    }

    /// Washed medium denim: softened twill with a broken-in hand.
    pub fn washed_denim() -> Self {
        Self {
            name: "washed_denim".into(),
            kg_m2: 0.4,
            stretch: [2200., 1600.],
            shear: 45.,
            poisson: 0.12,
            max_stretch: [0.02, 0.025],
            bend: [2e-5, 1.5e-5, 1.6e-5],
            bend_hardening: 1.5e-6,
            crease_angle: 2.6,
            crease_rate: 0.7,
            damping: [0.0001, 0.0004],
            thickness: 0.00095,
            friction: [0.72, 0.55],
            body_friction: [0.4, 0.33],
            drag: 1.1,
            skin_drag: 0.05,
            lift: 0.6,
        }
    }

    /// Raw denim: stiff, dense and sharply creased.
    pub fn raw_denim() -> Self {
        Self {
            name: "raw_denim".into(),
            kg_m2: 0.45,
            stretch: [3000., 2200.],
            shear: 70.,
            poisson: 0.12,
            max_stretch: [0.015, 0.02],
            bend: [3.4e-5, 2.4e-5, 2.6e-5],
            bend_hardening: 3e-6,
            crease_angle: 2.2,
            crease_rate: 0.7,
            damping: [0.0001, 0.0004],
            thickness: 0.0011,
            friction: [0.8, 0.6],
            body_friction: [0.42, 0.35],
            drag: 1.15,
            skin_drag: 0.05,
            lift: 0.6,
        }
    }

    /// Worn-in denim: lighter, looser and softer again.
    pub fn worn_denim() -> Self {
        Self {
            name: "worn_denim".into(),
            kg_m2: 0.37,
            stretch: [1800., 1300.],
            shear: 38.,
            poisson: 0.12,
            max_stretch: [0.025, 0.03],
            bend: [1.5e-5, 1.1e-5, 1.2e-5],
            bend_hardening: 1e-6,
            crease_angle: 2.8,
            crease_rate: 0.7,
            damping: [0.0001, 0.0004],
            thickness: 0.00085,
            friction: [0.68, 0.52],
            body_friction: [0.38, 0.32],
            drag: 1.1,
            skin_drag: 0.05,
            lift: 0.6,
        }
    }

    /// Thick rawhide: firm, waxy and heavier than garment leather.
    pub fn hide() -> Self {
        Self {
            name: "hide".into(),
            kg_m2: 0.65,
            stretch: [2500., 2200.],
            shear: 160.,
            poisson: 0.32,
            max_stretch: [0.05, 0.06],
            bend: [1.6e-4, 1.4e-4, 1.45e-4],
            bend_hardening: 3e-6,
            crease_angle: 3.4,
            crease_rate: 0.4,
            damping: [0.0001, 0.0004],
            thickness: 0.0012,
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
