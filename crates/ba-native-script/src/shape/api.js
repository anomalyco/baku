// Unified Baku native modeling & scene API (`ba.shape`, alias `shape`).
// Z-up, meters, degrees, sRGB colors. Pure immutable Shape/Mat/Anchor values.
// Only .put(name)/.set(name) and doc.* mutate the session; throws roll back atomically.

const __shapeErr = (code, msg, got, help, fix) => {
    let s = `error[${code}]: ${msg}`;
    if (got !== undefined) s += ` | got: ${got}`;
    if (help) s += ` | help: ${help}`;
    if (fix) s += ` | fix: ${fix}`;
    return new TypeError(s);
};

const __shapeUnknown = (code, kind, got, valid, fixFn, extraCount = 0, sampleHint = "") => {
    const hits = __call("shape", { kind: "nearest", input: String(got), candidates: valid });
    const more = extraCount > 0 ? ` (+${extraCount} more)` : "";
    let help = hits.length
        ? `did you mean ${hits.map(h => `'${h}'`).join(", ")}?`
        : (valid.length <= 12 ? `valid ${kind}s: ${valid.join(", ")}` : `${valid.length}${more} valid ${kind}s (${sampleHint || "see ba guide shape"})`);
    if (hits.length && valid.length <= 12) help += ` (valid: ${valid.join(", ")})`;
    else if (hits.length && sampleHint) help += ` (e.g. ${sampleHint})`;
    else if (hits.length && extraCount > 0) help += more;
    const fix = hits.length && fixFn ? fixFn(hits[0]) : undefined;
    return __shapeErr(code, `unknown ${kind} '${got}'`, JSON.stringify(got), help, fix);
};

// Units & math
const __cm = x => x * 0.01;
const __mm = x => x * 0.001;
const __deg = x => x;
const __rad = x => x * 180 / Math.PI;
const __lerp = (a, b, t) => Array.isArray(a) ? a.map((v, i) => v + (b[i] - v) * t) : a + (b - a) * t;
const __clamp = (x, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x));
const __smoothstep = (e0, e1, x) => { const t = __clamp((x - e0) / (e1 - e0)); return t * t * (3 - 2 * t); };
const __seq = (n, fn) => Array.from({ length: n }, (_, i) => fn(i, n > 1 ? i / (n - 1) : 0));

const __vAdd = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const __vSub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const __vMul = (a, s) => Array.isArray(s) ? [a[0] * s[0], a[1] * s[1], a[2] * s[2]] : [a[0] * s, a[1] * s, a[2] * s];
const __vDot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const __vCross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const __vLen = a => Math.hypot(a[0], a[1], a[2]);
const __vNorm = a => { const l = __vLen(a); return l > 1e-12 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 1]; };

function __V(x, y, z) {
    const arr = Array.isArray(x) ? [x[0], x[1], x[2]] : [x, y ?? x, z ?? x];
    return {
        x: arr[0], y: arr[1], z: arr[2],
        0: arr[0], 1: arr[1], 2: arr[2], length: 3,
        add: b => __V(__vAdd(arr, b)),
        sub: b => __V(__vSub(arr, b)),
        mul: s => __V(__vMul(arr, s)),
        dot: b => __vDot(arr, b),
        cross: b => __V(__vCross(arr, b)),
        len: () => __vLen(arr),
        norm: () => __V(__vNorm(arr)),
        lerp: (b, t) => __V(__lerp(arr, b, t)),
        toArray: () => arr.slice(),
        toJSON: () => arr.slice(),
        [Symbol.iterator]: () => arr[Symbol.iterator](),
    };
}

// Color helpers: sRGB by default; linear() is explicit escape hatch.
const __srgbToLin = c => c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
const __linear = (r, g, b) => Object.freeze({ __linear: true, rgb: [r, g, b] });
const __rgb = (r, g, b) => [r / 255, g / 255, b / 255];

function __parseColor(c, label = "color") {
    if (c && typeof c === "object" && c.__linear) {
        if (!Array.isArray(c.rgb) || c.rgb.length !== 3 || !c.rgb.every(Number.isFinite))
            throw __shapeErr("BA101", `invalid linear ${label}`, JSON.stringify(c), "pass linear(r, g, b) with finite numbers");
        return c.rgb.map(v => Math.max(0, v));
    }
    if (typeof c === "string") {
        const m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(c.trim());
        if (!m) throw __shapeErr("BA101", `invalid hex ${label} '${c}'`, JSON.stringify(c), "use '#rrggbb', '#rgb', or sRGB [r, g, b] in 0..1", `"#c81d25"`);
        const h = m[1].length === 3 ? m[1].split("").map(x => x + x).join("") : m[1];
        return [0, 2, 4].map(i => __srgbToLin(parseInt(h.slice(i, i + 2), 16) / 255));
    }
    if (Array.isArray(c) && (c.length === 3 || c.length === 4) && c.slice(0, 3).every(v => Number.isFinite(v) && v >= 0 && v <= 1)) {
        return c.slice(0, 3).map(__srgbToLin);
    }
    throw __shapeErr("BA101", `invalid ${label}`, JSON.stringify(c), "use '#rrggbb', sRGB [r, g, b] in 0..1, rgb(r,g,b), or linear(r,g,b)", `"#b08d3c"`);
}

function __numRange(v, label, lo, hi, code = "BA104") {
    if (!Number.isFinite(v) || v < lo || v > hi)
        throw __shapeErr(code, `${label} ${v} out of range (${lo}..${hi})`, String(v), `provide a finite number between ${lo} and ${hi}`);
    return v;
}

// 36 curated sRGB-first PBR presets:
// [hex, metallic, roughness, coat, coatRough, transmission, ior, sss, sheen, aniso, bump, scale, pattern, color2Hex]
const __SHAPE_PRESETS = {
    // Metals (10)
    steel:            ["#b8bcc0", 1.0, 0.28, 0.0, 0.03, 0.0, 2.5, 0.0, 0.0, 0.0,  0.008, 120, "noise", null],
    brushed_steel:    ["#c4c8cc", 1.0, 0.34, 0.0, 0.03, 0.0, 2.5, 0.0, 0.0, 0.55, 0.014, 180, "brushed", null],
    chrome:           ["#eef0f2", 1.0, 0.04, 0.0, 0.03, 0.0, 2.5, 0.0, 0.0, 0.0,  0.002, 100, "none", null],
    aluminum:         ["#d8dce0", 1.0, 0.24, 0.0, 0.03, 0.0, 2.5, 0.0, 0.0, 0.0,  0.008, 140, "noise", null],
    brushed_aluminum: ["#d4d8dc", 1.0, 0.32, 0.0, 0.03, 0.0, 2.5, 0.0, 0.0, 0.60, 0.014, 180, "brushed", null],
    gold:             ["#f5c85b", 1.0, 0.16, 0.0, 0.03, 0.0, 2.5, 0.0, 0.0, 0.0,  0.004, 120, "none", null],
    brass:            ["#d4a84f", 1.0, 0.20, 0.0, 0.03, 0.0, 2.5, 0.0, 0.0, 0.0,  0.006, 120, "none", null],
    brushed_brass:    ["#cfa248", 1.0, 0.28, 0.0, 0.03, 0.0, 2.5, 0.0, 0.0, 0.55, 0.012, 180, "brushed", null],
    copper:           ["#e08a6c", 1.0, 0.22, 0.0, 0.03, 0.0, 2.5, 0.0, 0.0, 0.0,  0.006, 120, "none", null],
    cast_iron:        ["#36383c", 0.9, 0.52, 0.0, 0.03, 0.0, 2.5, 0.0, 0.0, 0.0,  0.045, 90,  "noise", "#222428"],
    // Glass & Liquid (4)
    glass:            ["#f2faf8", 0.0, 0.02, 0.0, 0.02, 1.0, 1.50, 0.0, 0.0, 0.0, 0.0,   1,   "none", null],
    frosted_glass:    ["#edf4f2", 0.0, 0.24, 0.0, 0.05, 0.92,1.50, 0.0, 0.0, 0.0, 0.006, 220, "noise", null],
    tinted_glass:     ["#5c9e96", 0.0, 0.04, 0.2, 0.02, 0.95,1.50, 0.0, 0.0, 0.0, 0.0,   1,   "none", null],
    water:            ["#b8dce8", 0.0, 0.01, 0.0, 0.01, 1.0, 1.333,0.0, 0.0, 0.0, 0.008, 30,  "wave", null],
    // Polymers & Soft (7)
    matte_plastic:    ["#d0d0d2", 0.0, 0.48, 0.0, 0.03, 0.0, 1.46, 0.0, 0.0, 0.0, 0.005, 160, "none", null],
    gloss_plastic:    ["#c82828", 0.0, 0.16, 0.4, 0.03, 0.0, 1.46, 0.0, 0.0, 0.0, 0.002, 160, "none", null],
    rubber:           ["#202226", 0.0, 0.78, 0.0, 0.03, 0.0, 1.52, 0.0, 0.0, 0.0, 0.022, 140, "noise", null],
    leather:          ["#5c2d16", 0.0, 0.46, 0.12,0.18, 0.0, 1.50, 0.0, 0.08,0.0, 0.032, 180, "pebble", "#3d1c0c"],
    fabric:           ["#4a586e", 0.0, 0.86, 0.0, 0.03, 0.0, 1.45, 0.0, 0.45,0.0, 0.055, 180, "noise", "#323d4f"],
    velvet:           ["#5a2030", 0.0, 0.72, 0.0, 0.03, 0.0, 1.45, 0.0, 0.90,0.0, 0.03,  240, "noise", "#38101c"],
    carbon:           ["#222428", 0.25,0.28, 0.85,0.04, 0.0, 1.52, 0.0, 0.0, 0.0, 0.015, 220, "carbon", "#14161a"],
    // Coatings & Ceramics (4)
    car_paint:        ["#b5121b", 0.30,0.22, 1.0, 0.02, 0.0, 1.50, 0.0, 0.0, 0.0, 0.002, 160, "none", null],
    enamel:           ["#164e4a", 0.10,0.20, 0.80,0.04, 0.0, 1.52, 0.0, 0.0, 0.0, 0.004, 140, "none", null],
    ceramic:          ["#f0ece1", 0.0, 0.16, 0.65,0.05, 0.0, 1.52, 0.08,0.0, 0.0, 0.006, 140, "none", null],
    matte_ceramic:    ["#dfd8cc", 0.0, 0.62, 0.05,0.25, 0.0, 1.52, 0.06,0.0, 0.0, 0.018, 120, "noise", null],
    // Natural (9)
    wood:             ["#8f552b", 0.0, 0.46, 0.14,0.20, 0.0, 1.50, 0.0, 0.0, 0.0, 0.032, 18,  "wood", "#42210b"],
    walnut:           ["#63391e", 0.0, 0.36, 0.28,0.14, 0.0, 1.50, 0.0, 0.0, 0.0, 0.026, 22,  "wood", "#231006"],
    oak:              ["#b8864e", 0.0, 0.50, 0.10,0.24, 0.0, 1.50, 0.0, 0.0, 0.0, 0.030, 18,  "wood", "#63401c"],
    plywood:          ["#c9a675", 0.0, 0.54, 0.06,0.25, 0.0, 1.50, 0.0, 0.0, 0.0, 0.024, 32,  "stripes", "#7d5830"],
    marble:           ["#f0eee8", 0.0, 0.14, 0.45,0.04, 0.0, 1.52, 0.05,0.0, 0.0, 0.008, 7,   "marble", "#52565e"],
    concrete:         ["#96948d", 0.0, 0.82, 0.0, 0.03, 0.0, 1.50, 0.0, 0.0, 0.0, 0.065, 18,  "noise", "#66645e"],
    terracotta:       ["#bc5e3b", 0.0, 0.68, 0.04,0.20, 0.0, 1.50, 0.04,0.0, 0.0, 0.045, 36,  "noise", "#80371e"],
    stone:            ["#76736c", 0.0, 0.78, 0.0, 0.03, 0.0, 1.50, 0.0, 0.0, 0.0, 0.065, 16,  "voronoi", "#4a4741"],
    wax:              ["#f2e4c8", 0.0, 0.36, 0.10,0.12, 0.0, 1.44, 0.65,0.0, 0.0, 0.008, 60,  "none", null],
    // Emissive (2)
    neon:             ["#34d399", 0.0, 0.25, 0.30,0.05, 0.0, 1.50, 0.0, 0.0, 0.0, 0.0,   1,   "none", null],
    emissive:         ["#fff1d6", 0.0, 0.35, 0.0, 0.03, 0.0, 1.50, 0.0, 0.0, 0.0, 0.0,   1,   "none", null],
};
const __PRESET_NAMES = Object.keys(__SHAPE_PRESETS);
const __PRESET_ALIASES = { plastic: "matte_plastic", porcelain: "ceramic", iron: "cast_iron", bronze: "brass", linen: "fabric", birch: "oak", granite: "stone", acrylic: "glass", titanium: "steel", crimson_clearcoat: "car_paint" };
const __PATTERNS = ["none", "noise", "wood", "marble", "brushed", "pebble", "stripes", "wave", "checker", "voronoi", "carbon"];
const __MAT_KEYS = ["color", "color2", "metallic", "roughness", "roughVar", "coat", "coatRough", "coatTint", "transmission", "ior", "alpha", "sss", "sssScale", "sheen", "sheenTint", "aniso", "anisoRot", "thinFilm", "thinFilmIor", "emission", "bump", "round", "scale", "pattern", "dirt", "dirtColor", "dirtDist", "wear", "map"];

function __shapeMat(preset, overrides = {}) {
    if (preset && typeof preset === "object" && !Array.isArray(preset)) {
        if (preset.__shapeMat) {
            if (!overrides || !Object.keys(overrides).length) return preset;
            return __shapeMat(preset.preset, { ...preset.raw, ...overrides });
        }
        const { preset: p = "matte_plastic", ...fields } = preset;
        return __shapeMat(p, { ...fields, ...overrides });
    }
    if (typeof preset === "string" && preset.trim().startsWith("#")) {
        return __shapeMat("matte_plastic", { color: preset.trim(), ...overrides });
    }
    if (preset === "clay" || preset === "sculpt_clay") {
        return __shapeMat("matte_ceramic", {
            color: "#b8a38e", roughness: 0.56, coat: 0.05, coatRough: 0.30,
            sheen: 0.14, pattern: "none", bump: 0, dirt: 0.38, dirtDist: 0.032, dirtColor: "#44342a",
            ...overrides,
        });
    }
    if (typeof preset !== "string")
        throw __shapeErr("BA102", "mat() expects a preset name, '#hex', or { ... }", JSON.stringify(preset), "see ba guide materials", `mat("brass")`);
    const resolved = __PRESET_ALIASES[preset] || preset;
    if (!Object.hasOwn(__SHAPE_PRESETS, resolved)) {
        const rest = Object.keys(overrides || {}).length ? `, ${JSON.stringify(overrides)}` : "";
        throw __shapeUnknown("BA102", "material preset", preset, __PRESET_NAMES, h => `mat("${h}"${rest})`, 0, "steel, chrome, brass, walnut, ceramic, ...");
    }
    if (!overrides || typeof overrides !== "object" || Array.isArray(overrides))
        throw __shapeErr("BA103", "mat() overrides must be an object", JSON.stringify(overrides), "pass { color, roughness, ... }");
    const spec = { __shapeMat: true, preset: resolved, raw: { ...overrides } };
    for (const k of Object.keys(overrides)) {
        if (k === "clearcoat") { spec.coat = __numRange(overrides[k], "clearcoat", 0, 1); continue; }
        if (!__MAT_KEYS.includes(k)) {
            throw __shapeUnknown("BA103", "material option", k, __MAT_KEYS, h => {
                const copy = { ...overrides };
                const val = copy[k];
                delete copy[k];
                copy[h] = val;
                return `mat("${preset}", ${JSON.stringify(copy)})`;
            });
        }
        const v = overrides[k];
        if (v === undefined) continue;
        if (k === "color" || k === "color2" || k === "coatTint" || k === "sheenTint" || k === "dirtColor") spec[k] = __parseColor(v, k);
        else if (k === "ior" || k === "thinFilmIor") spec[k] = __numRange(v, k, 1, 3);
        else if (k === "anisoRot") spec[k] = __numRange(v, k, -3600, 3600) / 360;
        else if (k === "thinFilm") spec[k] = __numRange(v, k, 0, 2000);
        else if (k === "sssScale" || k === "dirtDist" || k === "round") spec[k] = __numRange(v, k, 0, 2);
        else if (k === "scale") spec[k] = __numRange(v, k, 0.01, 10000);
        else if (k === "pattern") {
            if (!__PATTERNS.includes(v)) throw __shapeUnknown("BA104", "pattern", v, __PATTERNS, h => `mat("${preset}", { pattern: "${h}" })`);
            spec[k] = v;
        } else if (k === "map") {
            if (typeof v !== "string" || !v.length) throw __shapeErr("BA105", "map must be a PNG path string");
            spec[k] = v;
        } else if (k === "emission") {
            if (typeof v === "number") spec[k] = { strength: __numRange(v, "emission", 0, 10000) };
            else if (typeof v === "object" && !Array.isArray(v) && !v.__linear)
                spec[k] = { color: v.color !== undefined ? __parseColor(v.color, "emission.color") : undefined, strength: __numRange(v.strength ?? 1, "emission.strength", 0, 10000) };
            else spec[k] = { color: __parseColor(v, "emission"), strength: 4 };
        } else {
            spec[k] = __numRange(v, k, 0, 1);
        }
    }
    return Object.freeze(spec);
}
__shapeMat.presets = Object.freeze(__PRESET_NAMES.slice());

function __shapeLoadImage(relPath) {
    const existing = state.images.find(im => im.shapePath === relPath);
    if (existing) return existing.name;
    const loaded = __call("studio.image", { path: relPath });
    const name = unique(state.images, relPath.split("/").pop() || "img.png");
    state.images.push({ ...loaded, name, packed: true, shapePath: relPath, colorspace_settings: { name: "sRGB" } });
    changed();
    return name;
}

function __shapeCompileMat(spec) {
    if (spec && spec.__graphName) return spec.__graphName;
    const p = __SHAPE_PRESETS[spec.preset];
    const baseHex = p[0];
    const color = spec.color ?? __parseColor(baseHex);
    const hasColor2 = !!(spec.color2 || p[13]);
    const color2 = spec.color2 ?? (!spec.color && p[13] ? __parseColor(p[13]) : color.map(c => c * 0.48));
    const metallic = spec.metallic ?? p[1];
    const roughness = spec.roughness ?? p[2];
    const coat = spec.coat ?? p[3];
    const coatRough = spec.coatRough ?? p[4];
    const transmission = spec.transmission ?? p[5];
    const ior = spec.ior ?? p[6];
    const sss = spec.sss ?? p[7];
    const sssScale = spec.sssScale ?? 0.008;
    const sheen = spec.sheen ?? p[8];
    const aniso = spec.aniso ?? p[9];
    const anisoRot = spec.anisoRot ?? 0;
    const bump = spec.bump ?? p[10];
    const scale = spec.scale ?? p[11];
    const pattern = spec.pattern ?? p[12];
    const alpha = spec.alpha ?? 1;
    const thinFilm = spec.thinFilm ?? 0;
    const thinFilmIor = spec.thinFilmIor ?? 1.33;
    const round = spec.round ?? 0;
    const dirt = spec.dirt ?? 0;
    const dirtColor = spec.dirtColor ?? __parseColor("#1a1410");
    const dirtDist = spec.dirtDist ?? 0.04;
    const defRoughVar = pattern === "none" ? 0 : (pattern === "wood" || pattern === "marble" ? 0.14 : (pattern === "voronoi" || pattern === "pebble" || pattern === "noise" ? 0.12 : 0.06));
    const roughVar = spec.roughVar ?? (spec.wear ? spec.wear * 0.18 : defRoughVar);
    const defEmit = spec.preset === "neon" ? 8 : (spec.preset === "emissive" ? 4 : 0);
    const emitColor = spec.emission?.color ?? color;
    const emitStrength = spec.emission?.strength ?? defEmit;
    const sig = JSON.stringify({
        preset: spec.preset, color, color2, metallic, roughness, coat, coatRough,
        coatTint: spec.coatTint, transmission, ior, sss, sssScale, sheen, sheenTint: spec.sheenTint,
        aniso, anisoRot, bump, scale, pattern, alpha, thinFilm, thinFilmIor, round,
        dirt, dirtColor, dirtDist, roughVar, emitColor, emitStrength, map: spec.map,
    });
    const found = state.materials.find(m => m.shape_sig === sig);
    if (found) return found.name;

    const name = unique(state.materials, spec.preset);
    const tree = { nodes: [], links: [], next: 1 };
    const add = (type, values = {}, x = 0, y = 0, props = {}) => {
        const [nname, inputs, outputs, defProps] = catalog[type];
        const node = {
            id: tree.next++, name: nname, type: "ShaderNode" + type,
            props: { location: [x, y], label: "", ...defProps, ...props },
            inputs: inputs.map(v => {
                const [iname, initial] = typeof v === "string" ? [v] : v;
                const val = values[iname] ?? initial;
                return val === undefined ? { name: iname } : { name: iname, value: val };
            }),
            outputs: outputs.map(oname => ({ name: oname })),
        };
        tree.nodes.push(node);
        return node;
    };
    const link = (a, out, b, inp) => tree.links.push({
        from: a.id, to: b.id, out, input: inp,
        out_index: a.outputs.findIndex(o => o.name === out),
        input_index: b.inputs.findIndex(i => i.name === inp),
    });

    const bsdfVals = {
        "Base Color": [...color, 1], "Metallic": metallic, "Roughness": roughness,
        "IOR": ior, "Alpha": alpha, "Transmission Weight": transmission,
        "Coat Weight": coat, "Coat Roughness": coatRough,
        "Emission Color": [...emitColor, 1], "Emission Strength": emitStrength,
    };
    if (sss > 0) { bsdfVals["Subsurface Weight"] = sss; bsdfVals["Subsurface Scale"] = sssScale; }
    if (sheen > 0) bsdfVals["Sheen Weight"] = sheen;
    if (aniso > 0) { bsdfVals["Anisotropic"] = aniso; bsdfVals["Anisotropic Rotation"] = anisoRot; }
    if (thinFilm > 0) { bsdfVals["Thin Film Thickness"] = thinFilm; bsdfVals["Thin Film IOR"] = thinFilmIor; }
    if (spec.coatTint) bsdfVals["Coat Tint"] = [...spec.coatTint, 1];
    if (spec.sheenTint) bsdfVals["Sheen Tint"] = [...spec.sheenTint, 1];
    const bsdf = add("BsdfPrincipled", bsdfVals, 0, 100);
    link(bsdf, "BSDF", add("OutputMaterial", {}, 320, 100), "Surface");

    // Helper for shared procedural scalar mask
    let colorSrc = null; // [node, outName]
    let facSrc = null;
    if (spec.map) {
        const imgName = __shapeLoadImage(spec.map);
        const img = add("TexImage", {}, -420, 200);
        img.image = imgName;
        if (scale !== 1) {
            const tc = add("TexCoord", {}, -900, 200);
            const mp = add("Mapping", { Scale: [scale, scale, 1] }, -660, 200);
            link(tc, "UV", mp, "Vector");
            link(mp, "Vector", img, "Vector");
        }
        colorSrc = [img, "Color"];
    } else if (pattern !== "none") {
        if (pattern === "wood" || pattern === "brushed") {
            const tc = add("TexCoord", {}, -1080, 100);
            const stretch = pattern === "wood" ? [scale * 0.18, scale * 3.2, scale * 3.2] : [scale * 6.0, scale * 0.25, scale * 0.25];
            const mp = add("Mapping", { Scale: stretch }, -860, 100);
            const ns = add("TexNoise", { Scale: 1.0, Detail: 4, Roughness: 0.6 }, -640, 100);
            link(tc, "Object", mp, "Vector");
            link(mp, "Vector", ns, "Vector");
            facSrc = [ns, "Fac"];
            if (pattern === "wood") {
                const ramp = add("ValToRGB", {}, -400, 180);
                ramp.ramp = {
                    interpolation: "LINEAR", color_mode: "RGB",
                    elements: [
                        { position: 0.34, color: [...color2, 1] },
                        { position: 0.44, color: [...color, 1] },
                        { position: 0.52, color: [...__lerp(color2, color, 0.25), 1] },
                        { position: 0.60, color: [...color.map(c => Math.min(1, c * 1.22)), 1] },
                        { position: 0.70, color: [...color2, 1] },
                    ],
                };
                link(ns, "Fac", ramp, "Fac");
                colorSrc = [ramp, "Color"];
            }
        } else if (pattern === "marble") {
            const tc = add("TexCoord", {}, -1080, 100);
            const mp = add("Mapping", { Rotation: [0.65, 0.48, 0.32], Scale: [1.0, 1.0, 1.0] }, -860, 100);
            const wv = add("TexWave", { Scale: scale, Distortion: 8.5, Detail: 5 }, -640, 100);
            link(tc, "Object", mp, "Vector");
            link(mp, "Vector", wv, "Vector");
            const ramp = add("ValToRGB", {}, -400, 180);
            ramp.ramp = {
                interpolation: "LINEAR", color_mode: "RGB",
                elements: [
                    { position: 0.0, color: [...color, 1] },
                    { position: 0.42, color: [...color, 1] },
                    { position: 0.50, color: [...color2, 1] },
                    { position: 0.58, color: [...color, 1] },
                    { position: 1.0, color: [...color.map(c => Math.min(1, c * 1.05)), 1] },
                ],
            };
            link(wv, "Fac", ramp, "Fac");
            colorSrc = [ramp, "Color"];
            facSrc = [wv, "Fac"];
        } else if (pattern === "stripes" || pattern === "wave") {
            const wv = add("TexWave", { Scale: scale, Distortion: pattern === "wave" ? 2.5 : 0.4, Detail: 2 }, -640, 100);
            const ramp = add("ValToRGB", {}, -400, 180);
            ramp.ramp = {
                interpolation: "LINEAR", color_mode: "RGB",
                elements: [{ position: 0.35, color: [...color2, 1] }, { position: 0.65, color: [...color, 1] }],
            };
            link(wv, "Fac", ramp, "Fac");
            if (spec.color2 || pattern === "stripes") colorSrc = [ramp, "Color"];
            facSrc = [wv, "Fac"];
        } else if (pattern === "checker" || pattern === "carbon") {
            const ck = add("TexChecker", { Color1: [...color, 1], Color2: [...color2, 1], Scale: scale }, -520, 180);
            colorSrc = [ck, "Color"];
            facSrc = [ck, "Fac"];
        } else if (pattern === "voronoi" || pattern === "pebble") {
            const vn = add("TexVoronoi", { Scale: scale, Randomness: pattern === "pebble" ? 0.85 : 1.0 }, -640, 100);
            if (hasColor2) {
                const ramp = add("ValToRGB", {}, -400, 180);
                ramp.ramp = {
                    interpolation: "LINEAR", color_mode: "RGB",
                    elements: [{ position: 0.18, color: [...color2, 1] }, { position: 0.72, color: [...color, 1] }],
                };
                link(vn, "Distance", ramp, "Fac");
                colorSrc = [ramp, "Color"];
            }
            facSrc = [vn, "Distance"];
        } else {
            const ns = add("TexNoise", { Scale: scale, Detail: 4, Roughness: 0.6 }, -640, 100);
            facSrc = [ns, "Fac"];
            if (hasColor2) {
                const ramp = add("ValToRGB", {}, -400, 180);
                ramp.ramp = {
                    interpolation: "LINEAR", color_mode: "RGB",
                    elements: [{ position: 0.35, color: [...color2, 1] }, { position: 0.65, color: [...color, 1] }],
                };
                link(ns, "Fac", ramp, "Fac");
                colorSrc = [ramp, "Color"];
            }
        }
    }

    // Optional AO crevice dirt blended cleanly into base color.
    if (dirt > 0) {
        const amt = __clamp(dirt);
        const ao = add("AmbientOcclusion", { Distance: dirtDist }, -460, 40, { samples: 8, only_local: true });
        const aoRamp = add("ValToRGB", {}, -300, 40);
        aoRamp.ramp = {
            interpolation: "LINEAR", color_mode: "RGB",
            elements: [
                { position: 0.0, color: [...__lerp(color, dirtColor, amt), 1] },
                { position: 0.75, color: [...color, 1] },
            ],
        };
        link(ao, "AO", aoRamp, "Fac");
        if (colorSrc) {
            const aoFactor = add("ValToRGB", {}, -300, -40);
            aoFactor.ramp = {
                interpolation: "LINEAR", color_mode: "RGB",
                elements: [
                    { position: 0.0, color: [...dirtColor, 1] },
                    { position: 0.70, color: [1, 1, 1, 1] },
                ],
            };
            link(ao, "AO", aoFactor, "Fac");
            const dMix = add("MixRGB", { Fac: amt, Color1: [1, 1, 1, 1], Color2: [1, 1, 1, 1] }, -160, 180, { blend_type: "MULTIPLY", use_clamp: true });
            link(colorSrc[0], colorSrc[1], dMix, "Color1");
            link(aoFactor, "Color", dMix, "Color2");
            colorSrc = [dMix, "Color"];
        } else {
            colorSrc = [aoRamp, "Color"];
        }
    }
    if (colorSrc) link(colorSrc[0], colorSrc[1], bsdf, "Base Color");

    if (roughVar > 0) {
        const src = facSrc ?? (() => {
            const ns = add("TexNoise", { Scale: Math.max(8, scale * 0.5), Detail: 3, Roughness: 0.6 }, -640, -60);
            return [ns, "Fac"];
        })();
        const rLo = __clamp(roughness - roughVar * 0.5, 0.02, 0.98);
        const rHi = __clamp(roughness + roughVar * 0.5, 0.02, 0.98);
        const rRamp = add("ValToRGB", {}, -340, -60);
        rRamp.ramp = {
            interpolation: "LINEAR", color_mode: "RGB",
            elements: [{ position: 0.25, color: [rLo, rLo, rLo, 1] }, { position: 0.75, color: [rHi, rHi, rHi, 1] }],
        };
        const rSep = add("SeparateXYZ", {}, -170, -60);
        link(src[0], src[1], rRamp, "Fac");
        link(rRamp, "Color", rSep, "Vector");
        link(rSep, "X", bsdf, "Roughness");
    }

    let normalSrc = null;
    if (bump > 0) {
        const src = facSrc ?? (() => {
            const ns = add("TexNoise", { Scale: scale, Detail: 3, Roughness: 0.55 }, -640, -220);
            return [ns, "Fac"];
        })();
        const bp = add("Bump", { Strength: bump, Distance: 0.002 }, -300, -220);
        link(src[0], src[1], bp, "Height");
        normalSrc = [bp, "Normal"];
    }
    if (round > 0) {
        const bv = add("Bevel", { Radius: round }, -140, -220, { samples: 4 });
        if (normalSrc) link(normalSrc[0], normalSrc[1], bv, "Normal");
        normalSrc = [bv, "Normal"];
    }
    if (normalSrc) link(normalSrc[0], normalSrc[1], bsdf, "Normal");

    state.materials.push({
        ...materialDefaults(), name, use_nodes: true, tree,
        diffuse_color: [...color, alpha], metallic, roughness,
        noise_scale: scale, bump_strength: bump,
        emission_color: emitColor, emission_strength: emitStrength,
        transmission, ior, clearcoat: coat, shape_sig: sig,
    });
    changed();
    return name;
}

function __shapeCompileDecalMat(path, alpha, roughness, coat) {
    const imgName = __shapeLoadImage(path);
    const sig = JSON.stringify({ decal: imgName, alpha, roughness, coat });
    const found = state.materials.find(m => m.shape_sig === sig);
    if (found) return found.name;
    const name = unique(state.materials, "decal");
    const tree = { nodes: [], links: [], next: 1 };
    const add = (type, values = {}, x = 0, y = 0) => {
        const [nname, inputs, outputs, defProps] = catalog[type];
        const node = {
            id: tree.next++, name: nname, type: "ShaderNode" + type,
            props: { location: [x, y], label: "", ...defProps },
            inputs: inputs.map(v => {
                const [iname, initial] = typeof v === "string" ? [v] : v;
                const val = values[iname] ?? initial;
                return val === undefined ? { name: iname } : { name: iname, value: val };
            }),
            outputs: outputs.map(oname => ({ name: oname })),
        };
        tree.nodes.push(node);
        return node;
    };
    const link = (a, out, b, inp) => tree.links.push({
        from: a.id, to: b.id, out, input: inp,
        out_index: a.outputs.findIndex(o => o.name === out),
        input_index: b.inputs.findIndex(i => i.name === inp),
    });
    const img = add("TexImage", {}, -360, 100);
    img.image = imgName;
    const bsdf = add("BsdfPrincipled", { Roughness: roughness, "Coat Weight": coat, Alpha: alpha }, 0, 100);
    link(img, "Color", bsdf, "Base Color");
    link(img, "Alpha", bsdf, "Alpha");
    link(bsdf, "BSDF", add("OutputMaterial", {}, 300, 100), "Surface");
    state.materials.push({
        ...materialDefaults(), name, use_nodes: true, tree,
        diffuse_color: [1, 1, 1, alpha], metallic: 0, roughness, clearcoat: coat, shape_sig: sig,
    });
    changed();
    return name;
}

// 2D Sketch helpers (CCW XY contours at z=0)
const __sketch = Object.freeze({
    rect: (w, h) => [[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]],
    rrect: (w, h, r, segs = 8) => {
        const rr = Math.min(r, w * 0.499, h * 0.499);
        const hx = w / 2 - rr, hy = h / 2 - rr, pts = [];
        const cs = [[hx, hy, 0], [-hx, hy, Math.PI / 2], [-hx, -hy, Math.PI], [hx, -hy, 1.5 * Math.PI]];
        for (const [cx, cy, a0] of cs) {
            for (let k = 0; k <= segs; k++) {
                const a = a0 + (Math.PI / 2) * (k / segs);
                pts.push([cx + rr * Math.cos(a), cy + rr * Math.sin(a)]);
            }
        }
        return pts;
    },
    circle: (r, segs = 32) => Array.from({ length: segs }, (_, i) => {
        const a = 2 * Math.PI * i / segs;
        return [r * Math.cos(a), r * Math.sin(a)];
    }),
    ellipse: (rx, ry, segs = 32) => Array.from({ length: segs }, (_, i) => {
        const a = 2 * Math.PI * i / segs;
        return [rx * Math.cos(a), ry * Math.sin(a)];
    }),
    stadium: (w, h, segs = 12) => __sketch.rrect(w, h, Math.min(w, h) * 0.499, segs),
    slot: (len, w, segs = 12) => __sketch.rrect(len, w, Math.min(len, w) * 0.499, segs),
    poly: (n, r) => __sketch.circle(r, n),
    star: (n, ro, ri) => Array.from({ length: n * 2 }, (_, i) => {
        const a = Math.PI * i / n, r = i % 2 === 0 ? ro : ri;
        return [r * Math.cos(a), r * Math.sin(a)];
    }),
    arc: (cx, cy, r, a0, a1, segs = 12) => Array.from({ length: segs + 1 }, (_, i) => {
        const a = (a0 + (a1 - a0) * i / segs) * Math.PI / 180;
        return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
    }),
});

const __toPt = p => {
    if (p && typeof p === "object" && p.pos) return p.pos.slice(0, 3);
    if (p && typeof p === "object" && typeof p.toArray === "function") return p.toArray();
    if (Array.isArray(p)) return p.slice();
    throw __shapeErr("BA302", "expected a point [x,y,z] or Anchor", JSON.stringify(p));
};

function __spline(pts, segs = 24, opts = {}) {
    const clean = pts.map(__toPt);
    const n = typeof segs === "number" ? segs : (segs?.segs ?? 24);
    const closed = typeof segs === "object" ? !!segs.closed : !!opts.closed;
    if (!closed && n >= 2) {
        return __call("shape", { kind: "spline", args: [clean, Math.max(2, Math.round(n / Math.max(1, clean.length - 1)))] });
    }
    // Closed Catmull-Rom in JS
    const out = [], L = clean.length, per = Math.max(2, Math.round(n / L));
    for (let i = 0; i < L; i++) {
        const p0 = clean[(i - 1 + L) % L], p1 = clean[i], p2 = clean[(i + 1) % L], p3 = clean[(i + 2) % L];
        for (let k = 0; k < per; k++) {
            const t = k / per, t2 = t * t, t3 = t2 * t;
            out.push(p1.map((_, d) => 0.5 * ((2 * p1[d]) + (-p0[d] + p2[d]) * t + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t2 + (-p0[d] + 3 * p1[d] - 3 * p2[d] + p3[d]) * t3)));
        }
    }
    return out;
}

function __bezier(pts, segs = 24) {
    const c = pts.map(__toPt), out = [];
    const deCasteljau = (arr, t) => arr.length === 1 ? arr[0] : deCasteljau(arr.slice(0, -1).map((p, i) => __lerp(p, arr[i + 1], t)), t);
    for (let i = 0; i <= segs; i++) out.push(deCasteljau(c, i / segs));
    return out;
}

function __path(pts, opts = {}) {
    const { mode = "catmull", segs = 32, closed = false } = opts;
    if (mode === "linear") return pts.map(__toPt);
    if (mode === "bezier") return __bezier(pts, segs);
    return __spline(pts, segs, { closed });
}

// Anchors: { pos:[x,y,z], dir:[x,y,z], up:[x,y,z] }
const __BUILTIN_ANCHORS = ["top", "bottom", "front", "back", "left", "right", "center", "+++", "++-", "+-+", "+--", "-++", "-+-", "--+", "---"];
function __builtinAnchor(bbox, name) {
    const { min: lo, max: hi } = bbox;
    const mid = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    switch (name) {
        case "center": return { pos: mid, dir: [0, 0, 1], up: [0, 1, 0] };
        case "top": case "+z": return { pos: [mid[0], mid[1], hi[2]], dir: [0, 0, 1], up: [0, 1, 0] };
        case "bottom": case "-z": return { pos: [mid[0], mid[1], lo[2]], dir: [0, 0, -1], up: [0, 1, 0] };
        case "front": case "-y": return { pos: [mid[0], lo[1], mid[2]], dir: [0, -1, 0], up: [0, 0, 1] };
        case "back": case "+y": return { pos: [mid[0], hi[1], mid[2]], dir: [0, 1, 0], up: [0, 0, 1] };
        case "right": case "+x": return { pos: [hi[0], mid[1], mid[2]], dir: [1, 0, 0], up: [0, 0, 1] };
        case "left": case "-x": return { pos: [lo[0], mid[1], mid[2]], dir: [-1, 0, 0], up: [0, 0, 1] };
    }
    if (/^[+-]{3}$/.test(name)) {
        const s = [name[0] === "+" ? 1 : -1, name[1] === "+" ? 1 : -1, name[2] === "+" ? 1 : -1];
        return { pos: [s[0] > 0 ? hi[0] : lo[0], s[1] > 0 ? hi[1] : lo[1], s[2] > 0 ? hi[2] : lo[2]], dir: __vNorm(s), up: [0, 0, 1] };
    }
    return null;
}

function __rotPtXYZ(p, rx, ry, rz, origin = [0, 0, 0]) {
    let x = p[0] - origin[0], y = p[1] - origin[1], z = p[2] - origin[2];
    const ax = rx * Math.PI / 180, ay = ry * Math.PI / 180, az = rz * Math.PI / 180;
    let c = Math.cos(ax), s = Math.sin(ax); [y, z] = [y * c - z * s, y * s + z * c];
    c = Math.cos(ay); s = Math.sin(ay); [x, z] = [x * c + z * s, -x * s + z * c];
    c = Math.cos(az); s = Math.sin(az); [x, y] = [x * c - y * s, x * s + y * c];
    return [x + origin[0], y + origin[1], z + origin[2]];
}

function __xformAnchors(map, fn) {
    const out = {};
    for (const [k, a] of Object.entries(map || {})) out[k] = fn(a);
    return out;
}

function __faceBasis(side) {
    switch (side) {
        case "front": case "-y": return { u: [1, 0, 0], v: [0, 0, 1], n: [0, -1, 0] };
        case "back": case "+y": return { u: [-1, 0, 0], v: [0, 0, 1], n: [0, 1, 0] };
        case "right": case "+x": return { u: [0, 1, 0], v: [0, 0, 1], n: [1, 0, 0] };
        case "left": case "-x": return { u: [0, -1, 0], v: [0, 0, 1], n: [-1, 0, 0] };
        case "top": case "+z": return { u: [1, 0, 0], v: [0, 1, 0], n: [0, 0, 1] };
        case "bottom": case "-z": return { u: [1, 0, 0], v: [0, -1, 0], n: [0, 0, -1] };
        default: throw __shapeUnknown("BA307", "face", side, ["front", "back", "left", "right", "top", "bottom"]);
    }
}

// Tracked world-space metadata for parts & groups
let __shapeRig = null, __shapeView = null, __shapeWorldSet = false, __shapeTargetRes = null;
function __shapeReset() { __shapeRig = null; __shapeView = null; __shapeWorldSet = false; }

function __shapeCall(kind, args, opts = {}, id = null, target = null) {
    return __call("shape", { kind, args, opts, id, target });
}

function __normTarget(t) {
    if (typeof t === "string" || t == null) return t;
    if (t && typeof t === "object" && (t.pos || typeof t.toArray === "function")) return __toPt(t);
    if (Array.isArray(t)) {
        if (t.length > 0 && (Array.isArray(t[0]) || (t[0] && typeof t[0] === "object"))) return t.map(__toPt);
        return __toPt(t);
    }
    return t;
}

function __normSelector(sel) {
    if (typeof sel === "string" || sel == null) return sel;
    if (Array.isArray(sel)) {
        if (sel.length === 3 && sel.every(Number.isFinite)) return sel.slice();
        return sel.map(__normSelector);
    }
    if (typeof sel === "object") {
        if (sel.pos || typeof sel.toArray === "function") return { near: __toPt(sel) };
        const out = { ...sel };
        for (const k of ["near", "at", "point"]) if (out[k] !== undefined) out[k] = __toPt(out[k]);
        if (out.normal !== undefined && typeof out.normal !== "string") out.normal = __toPt(out.normal);
        for (const k of ["along", "path"]) if (Array.isArray(out[k])) out[k] = out[k].map(__toPt);
        if (Array.isArray(out.box) && out.box.length === 2) out.box = [__toPt(out.box[0]), __toPt(out.box[1])];
        if (out.plane && typeof out.plane === "object") {
            out.plane = { ...out.plane };
            if (out.plane.normal && typeof out.plane.normal !== "string") out.plane.normal = __toPt(out.plane.normal);
            if (out.plane.at && typeof out.plane.at === "object") out.plane.at = __toPt(out.plane.at);
        }
        return out;
    }
    return sel;
}

function __normStroke(st) {
    if (!st || typeof st !== "object") return st;
    const out = { ...st };
    for (const k of ["from", "to", "delta", "normal", "center", "pos"]) {
        if (out[k] !== undefined && out[k] !== null) out[k] = __toPt(out[k]);
    }
    if (out.at !== undefined && out.at !== null && typeof out.at !== "string") {
        out.at = __normTarget(out.at);
    }
    for (const k of ["path", "curve", "points"]) {
        if (out[k] !== undefined && out[k] !== null) out[k] = __normTarget(out[k]);
    }
    return out;
}

class __Shape {
    constructor(id, surface = null, angle = 35, anchors = {}, decals = []) {
        this.id = id;
        this.surface = surface;
        this.angle = angle;
        this.anchors = anchors;
        this.decals = decals;
        Object.freeze(this);
    }
    stats() { return __call("shape", { kind: "stats", id: this.id }); }
    get bbox() { return this.stats().bbox; }
    get size() { return this.stats().size; }
    get center() { return this.stats().center; }
    mat(spec, overrides) {
        return new __Shape(this.id, __shapeMat(spec, overrides), this.angle, this.anchors, this.decals);
    }
    smooth(arg0 = 35, radius, strength = 0.6, opts = {}) {
        if (arguments.length === 0 || typeof arg0 === "number") {
            __numRange(arg0, "smooth angle", 0, 180, "BA302");
            return new __Shape(this.id, this.surface, arg0, this.anchors, this.decals);
        }
        return this.sculptSmooth(arg0, radius, strength, opts);
    }
    flat() { return new __Shape(this.id, this.surface, null, this.anchors, this.decals); }
    withAnchor(name, pos, opts = {}) {
        const p = __toPt(pos);
        const dir = __vNorm(opts.dir ?? [0, 0, 1]);
        const up = __vNorm(opts.up ?? [0, 1, 0]);
        return new __Shape(this.id, this.surface, this.angle, { ...this.anchors, [name]: { pos: p, dir, up } }, this.decals);
    }
    anchor(name) {
        if (Object.hasOwn(this.anchors, name)) return { ...this.anchors[name], pos: this.anchors[name].pos.slice() };
        const a = __builtinAnchor(this.stats().bbox, name);
        if (a) return a;
        throw __shapeUnknown("BA203", "anchor", name, [...__BUILTIN_ANCHORS, ...Object.keys(this.anchors)], h => `.anchor("${h}")`);
    }
    face(side, opts = {}) {
        const f = __call("shape", { kind: "face_frame", id: this.id, side });
        const u = opts.u ?? 0.5, v = opts.v ?? 0.5;
        const pos = __vAdd(__vAdd(f.origin, __vMul(f.u, (u - 0.5) * f.w)), __vMul(f.v, (v - 0.5) * f.h));
        return { pos, dir: f.n, up: f.v, u: f.u, v: f.v, w: f.w, h: f.h };
    }
    decal(imgPath, opts = {}) {
        const face = opts.face ?? "front";
        __faceBasis(face);
        const at = opts.at ?? [0.5, 0.5];
        let w, h;
        const sz = opts.size ?? 0.05;
        if (Array.isArray(sz)) { [w, h] = sz; }
        else {
            const info = __call("shape", { kind: "png_size", path: imgPath });
            w = sz;
            h = sz * (info.height / info.width);
        }
        const entry = { path: imgPath, face, at, w, h, rot: opts.rot ?? 0, alpha: opts.alpha ?? 1, offset: opts.offset ?? 0.0005, roughness: opts.roughness ?? 0.25, coat: opts.coat ?? 0.3 };
        return new __Shape(this.id, this.surface, this.angle, this.anchors, [...this.decals, entry]);
    }
    move(x, y, z) {
        if (Array.isArray(x) || (x && typeof x === "object" && x.pos)) { const p = __toPt(x); return this.move(p[0], p[1], p[2]); }
        const id = __shapeCall("move", [x, y ?? 0, z ?? 0], {}, this.id);
        const anchors = __xformAnchors(this.anchors, a => ({ ...a, pos: __vAdd(a.pos, [x, y ?? 0, z ?? 0]) }));
        return new __Shape(id, this.surface, this.angle, anchors, this.decals);
    }
    at(x, y, z) {
        const p = (Array.isArray(x) || (x && typeof x === "object")) ? __toPt(x) : [x, y ?? 0, z ?? 0];
        const d = __vSub(p, this.center);
        return this.move(d[0], d[1], d[2]);
    }
    rot(rx, ry, rz, origin) {
        const args = origin ? [rx, ry, rz, __toPt(origin)] : [rx, ry, rz];
        const orig = origin ? __toPt(origin) : [0, 0, 0];
        const id = __shapeCall("rot", args, {}, this.id);
        const anchors = __xformAnchors(this.anchors, a => ({
            pos: __rotPtXYZ(a.pos, rx, ry, rz, orig),
            dir: __vNorm(__rotPtXYZ(a.dir, rx, ry, rz)),
            up: __vNorm(__rotPtXYZ(a.up, rx, ry, rz)),
        }));
        return new __Shape(id, this.surface, this.angle, anchors, this.decals);
    }
    scale(sx, sy, sz) {
        if (Array.isArray(sx)) return this.scale(sx[0], sx[1], sx[2]);
        const args = sy === undefined ? [sx] : (sz === undefined ? [sx, sy] : [sx, sy, sz]);
        const s = [sx, sy ?? sx, sz ?? sy ?? sx];
        const id = __shapeCall("scale", args, {}, this.id);
        const anchors = __xformAnchors(this.anchors, a => ({ ...a, pos: __vMul(a.pos, s) }));
        return new __Shape(id, this.surface, this.angle, anchors, this.decals);
    }
    z0(z = 0) {
        const oldMinZ = this.stats().bbox.min[2];
        const dz = z - oldMinZ;
        const id = __shapeCall("z0", [z], {}, this.id);
        const anchors = __xformAnchors(this.anchors, a => ({ ...a, pos: [a.pos[0], a.pos[1], a.pos[2] + dz] }));
        return new __Shape(id, this.surface, this.angle, anchors, this.decals);
    }
    mirror(axis, opts = {}) { return new __Shape(__shapeCall("mirror", [axis], opts, this.id), this.surface, this.angle, this.anchors, this.decals); }
    flip(axis, opts = {}) { return new __Shape(__shapeCall("flip", [axis], opts, this.id), this.surface, this.angle, {}, this.decals); }
    array(n, step) { return new __Shape(__shapeCall("array", [n, __toPt(step)], {}, this.id), this.surface, this.angle, {}, this.decals); }
    grid(nx, ny, dx, dy) { return new __Shape(__shapeCall("grid", [nx, ny, dx, dy ?? dx], {}, this.id), this.surface, this.angle, {}, this.decals); }
    radial(n, rOrOpts = 0, axis = "z") {
        if (typeof rOrOpts === "object" && rOrOpts !== null) {
            return new __Shape(__shapeCall("radial", [n, rOrOpts.r ?? 0, rOrOpts.axis ?? "z"], {}, this.id), this.surface, this.angle, {}, this.decals);
        }
        return new __Shape(__shapeCall("radial", [n, rOrOpts, axis], {}, this.id), this.surface, this.angle, {}, this.decals);
    }
    add(b, opts = {}) { const sid = __shapeId(b); return new __Shape(__shapeCall("add", [sid], opts, this.id, sid), this.surface, this.angle, this.anchors, this.decals); }
    cut(b, opts = {}) { const sid = __shapeId(b); return new __Shape(__shapeCall("cut", [sid], opts, this.id, sid), this.surface, this.angle, this.anchors, this.decals); }
    intersect(b, opts = {}) { const sid = __shapeId(b); return new __Shape(__shapeCall("intersect", [sid], opts, this.id, sid), this.surface, this.angle, this.anchors, this.decals); }
    join(...others) {
        const list = (others.length === 1 && Array.isArray(others[0]) ? others[0] : others).map(__shapeId);
        return new __Shape(__shapeCall("join", [list], {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    bevel(mask, w, segs = 1) { return new __Shape(__shapeCall("bevel", [__normSelector(mask), w, segs], {}, this.id), this.surface, this.angle, this.anchors, this.decals); }
    fillet(mask, r, segs = 4) { return new __Shape(__shapeCall("fillet", [__normSelector(mask), r, segs], {}, this.id), this.surface, this.angle, this.anchors, this.decals); }
    bevelEdges(selector, w, opts = {}) {
        const o = typeof opts === "number" ? { segs: opts } : (opts || {});
        return new __Shape(__shapeCall("bevel_edges", [__normSelector(selector), w], o, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    bevel_edges(selector, w, opts = {}) { return this.bevelEdges(selector, w, opts); }
    faces(selector = "all") {
        const norm = __normSelector(selector);
        const info = __call("shape", { kind: "faces_inspect", id: this.id, selector: norm });
        const self = this;
        return Object.freeze({
            ...info,
            selector: norm,
            extrude: (dist, opts = {}) => self.extrudeFaces(norm, dist, opts),
            inset: (thickness, opts = {}) => self.insetFaces(norm, thickness, opts),
        });
    }
    edges(selector = "all") {
        const norm = __normSelector(selector);
        const info = __call("shape", { kind: "edges_inspect", id: this.id, selector: norm });
        const self = this;
        return Object.freeze({
            ...info,
            selector: norm,
            crease: (weight) => self.edgeCrease(norm, weight),
            bevel: (width, opts = {}) => self.bevelEdges(norm, width, opts),
        });
    }
    extrudeFaces(selector, dist, opts = {}) {
        const o = { ...(opts || {}) };
        if (o.offset) o.offset = __toPt(o.offset);
        return new __Shape(__shapeCall("extrude_faces", [__normSelector(selector), dist], o, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    extrude_faces(selector, dist, opts = {}) { return this.extrudeFaces(selector, dist, opts); }
    insetFaces(selector, thickness, opts = {}) {
        return new __Shape(__shapeCall("inset_faces", [__normSelector(selector), thickness], opts || {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    inset_faces(selector, thickness, opts = {}) { return this.insetFaces(selector, thickness, opts); }
    loopCut(axisOrPlane, pos = null, opts = {}) {
        let p = pos, o = opts || {};
        if (p && typeof p === "object" && !Array.isArray(p) && !p.pos && p.normal === undefined && p.axis === undefined) {
            o = p;
            p = null;
        } else if (p && typeof p === "object" && p.pos) {
            p = __toPt(p);
        }
        let ax = axisOrPlane;
        if (ax && typeof ax === "object" && !Array.isArray(ax)) {
            ax = { ...ax };
            if (ax.normal && typeof ax.normal !== "string") ax.normal = __toPt(ax.normal);
            if (ax.at && typeof ax.at === "object") ax.at = __toPt(ax.at);
        }
        return new __Shape(__shapeCall("loop_cut", [ax, p ?? null], o, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    loop_cut(axisOrPlane, pos = null, opts = {}) { return this.loopCut(axisOrPlane, pos, opts); }
    edgeCrease(selector, weight) {
        return new __Shape(__shapeCall("edge_crease", [__normSelector(selector), weight], {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    edge_crease(selector, weight) { return this.edgeCrease(selector, weight); }
    crease(arg0, arg1, arg2, arg3 = {}) {
        if (typeof arg2 === "number") {
            return this.sculptCrease(arg0, arg1, arg2, arg3);
        }
        return this.edgeCrease(arg0, arg1);
    }
    mirrorX(opts = {}) {
        return new __Shape(__shapeCall("mirror_x", ["x"], opts || {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    mirror_x(opts = {}) { return this.mirrorX(opts); }
    symmetrize(axis = "x", opts = {}) {
        if (axis && typeof axis === "object") return this.symmetrize("x", axis);
        return new __Shape(__shapeCall("symmetrize", [axis], opts || {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    subdiv(levels = 2) { return new __Shape(__shapeCall("subdiv", [levels], {}, this.id), this.surface, this.angle, this.anchors, this.decals); }
    subsurf(levels = 1) { return new __Shape(__shapeCall("subsurf", [levels], {}, this.id), this.surface, this.angle, this.anchors, this.decals); }
    voxelRemesh(voxelSize, opts = {}) {
        if (voxelSize && typeof voxelSize === "object") {
            return new __Shape(__shapeCall("voxel_remesh", [], voxelSize, this.id), this.surface, this.angle, {}, this.decals);
        }
        const args = voxelSize === undefined || voxelSize === null ? [] : [voxelSize];
        return new __Shape(__shapeCall("voxel_remesh", args, opts || {}, this.id), this.surface, this.angle, {}, this.decals);
    }
    voxel_remesh(voxelSize, opts = {}) { return this.voxelRemesh(voxelSize, opts); }
    remesh(voxelSize, opts = {}) { return this.voxelRemesh(voxelSize, opts); }
    sculpt(strokes, opts = {}) {
        if (!Array.isArray(strokes)) throw __shapeErr("BA301", "sculpt() expects an array of stroke objects", JSON.stringify(strokes));
        const norm = strokes.map(__normStroke);
        return new __Shape(__shapeCall("sculpt", [norm], opts || {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    grab(from, to, radius, opts = {}) {
        return new __Shape(__shapeCall("grab", [__toPt(from), __toPt(to), radius], opts || {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    clay(pathOrAt, radius, strength, opts = {}) {
        return new __Shape(__shapeCall("clay", [__normTarget(pathOrAt), radius, strength], opts || {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    sculptCrease(pathOrAt, radius, strength, opts = {}) {
        return new __Shape(__shapeCall("sculpt_crease", [__normTarget(pathOrAt), radius, strength], opts || {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    ridge(pathOrAt, radius, strength, opts = {}) {
        return new __Shape(__shapeCall("ridge", [__normTarget(pathOrAt), radius, strength], opts || {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    pinch(pathOrAt, radius, strength = 0.6, opts = {}) {
        if (strength && typeof strength === "object") return this.pinch(pathOrAt, radius, strength.strength ?? 0.6, strength);
        return new __Shape(__shapeCall("pinch", [__normTarget(pathOrAt), radius, strength], opts || {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    flatten(atOrPath, radius, strength = 0.6, opts = {}) {
        if (strength && typeof strength === "object") return this.flatten(atOrPath, radius, strength.strength ?? 0.6, strength);
        const o = { ...(opts || {}) };
        if (o.normal) o.normal = __toPt(o.normal);
        return new __Shape(__shapeCall("flatten", [__normTarget(atOrPath), radius, strength], o, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    inflate(atOrPath, radius, strength, opts = {}) {
        return new __Shape(__shapeCall("inflate", [__normTarget(atOrPath), radius, strength], opts || {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    deflate(atOrPath, radius, strength, opts = {}) {
        return new __Shape(__shapeCall("deflate", [__normTarget(atOrPath), radius, strength], opts || {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    sculptSmooth(atOrPath = "all", radius = null, strength = 0.6, opts = {}) {
        if (atOrPath && typeof atOrPath === "object" && !Array.isArray(atOrPath) && !atOrPath.pos && typeof atOrPath.toArray !== "function") {
            return new __Shape(__shapeCall("sculpt_smooth", [atOrPath], {}, this.id), this.surface, this.angle, this.anchors, this.decals);
        }
        if (strength && typeof strength === "object") {
            return this.sculptSmooth(atOrPath, radius, strength.strength ?? 0.6, strength);
        }
        const args = radius == null ? [__normTarget(atOrPath)] : [__normTarget(atOrPath), radius, strength];
        return new __Shape(__shapeCall("sculpt_smooth", args, opts || {}, this.id), this.surface, this.angle, this.anchors, this.decals);
    }
    smoothMesh(opts = {}) { return this.sculptSmooth(opts); }
    shell(t, opts = {}) { return new __Shape(__shapeCall("shell", [t], opts, this.id), this.surface, this.angle, this.anchors, this.decals); }
    solidify(t) { return new __Shape(__shapeCall("solidify", [t], {}, this.id), this.surface, this.angle, this.anchors, this.decals); }
    cleave(axis, at = 0, opts = {}) { return new __Shape(__shapeCall("cleave", [axis, at], opts, this.id), this.surface, this.angle, this.anchors, this.decals); }
    deform(kind, opts = {}) { return new __Shape(__shapeCall("deform", [kind], opts, this.id), this.surface, this.angle, {}, this.decals); }
    recess(face, opts = {}) { return new __Shape(__shapeCall("recess", [face], opts, this.id), this.surface, this.angle, this.anchors, this.decals); }
    hole(face, opts = {}) { return new __Shape(__shapeCall("hole", [face], opts, this.id), this.surface, this.angle, this.anchors, this.decals); }
    louver(face, opts = {}) { return new __Shape(__shapeCall("louver", [face], opts, this.id), this.surface, this.angle, this.anchors, this.decals); }
    align(axis, mode, ref) {
        const ax = axis === "x" ? 0 : axis === "y" ? 1 : axis === "z" ? 2 : -1;
        if (ax < 0) throw __shapeUnknown("BA302", "axis", axis, ["x", "y", "z"]);
        const pick = bb => mode === "min" ? bb.min[ax] : mode === "max" ? bb.max[ax] : (bb.min[ax] + bb.max[ax]) / 2;
        const dst = typeof ref === "number" ? ref : pick(__targetBbox(ref));
        const src = pick(this.stats().bbox);
        const d = [0, 0, 0]; d[ax] = dst - src;
        return this.move(d[0], d[1], d[2]);
    }
    on(target, opts = {}) {
        const to = opts.to ?? "top";
        const from = opts.from ?? "bottom";
        const tBbox = __targetBbox(target);
        const tAnc = (target && typeof target.anchor === "function") ? target.anchor(to) : __builtinAnchor(tBbox, to);
        if (!tAnc) throw __shapeUnknown("BA203", "anchor", to, __BUILTIN_ANCHORS);
        return this.attach(tAnc, { from, offset: opts.offset ?? opts.at ?? [0, 0], gap: opts.gap ?? 0, embed: opts.embed ?? 0, spin: opts.spin ?? 0, orient: opts.orient ?? "keep" });
    }
    against(target, side, opts = {}) {
        const opp = { front: "back", back: "front", left: "right", right: "left", top: "bottom", bottom: "top" };
        if (!opp[side]) throw __shapeUnknown("BA307", "side", side, Object.keys(opp));
        return this.on(target, { ...opts, to: side, from: opp[side] });
    }
    attach(anchor, opts = {}) {
        const anc = (anchor && anchor.pos) ? anchor : { pos: __toPt(anchor), dir: [0, 0, 1], up: [0, 1, 0] };
        const from = opts.from ?? "bottom";
        const gap = (opts.gap ?? 0) - (opts.embed ?? 0);
        const spin = opts.spin ?? 0;
        let cur = this;
        if (spin) cur = cur.rot(0, 0, spin, cur.center);
        const orientMode = opts.orient ?? "keep";
        if (orientMode === "oppose" || orientMode === "same") {
            const want = orientMode === "oppose" ? __vMul(__vNorm(anc.dir), -1) : __vNorm(anc.dir);
            const sAnc = cur.anchor(from);
            const have = __vNorm(sAnc.dir);
            const dot = __clamp(__vDot(have, want), -1, 1);
            if (dot < 0.99999) {
                const yaw = Math.atan2(want[1], want[0]) - Math.atan2(have[1], have[0]);
                const pitch = Math.asin(__clamp(want[2], -1, 1)) - Math.asin(__clamp(have[2], -1, 1));
                cur = cur.rot(-pitch * 180 / Math.PI, 0, yaw * 180 / Math.PI, sAnc.pos);
            }
        }
        const sAnc = cur.anchor(from);
        const off = opts.offset ?? [0, 0];
        const dir = __vNorm(anc.dir);
        const up = Math.abs(__vDot(dir, anc.up ?? [0, 1, 0])) > 0.98 ? [1, 0, 0] : __vNorm(anc.up ?? [0, 1, 0]);
        const u = __vNorm(__vCross(up, dir));
        const v = __vNorm(__vCross(dir, u));
        const dst = __vAdd(__vAdd(__vAdd(anc.pos, __vMul(u, off[0])), __vMul(v, off[1])), __vMul(dir, gap));
        const delta = __vSub(dst, sAnc.pos);
        return cur.move(delta[0], delta[1], delta[2]);
    }
    aim(target, opts = {}) {
        const tp = __toPt(target);
        const c = this.center;
        const d = __vNorm(__vSub(tp, c));
        const yaw = Math.atan2(d[1], d[0]) * 180 / Math.PI;
        const pitch = Math.acos(__clamp(d[2], -1, 1)) * 180 / Math.PI;
        const roll = opts.roll ?? 0;
        return this.rot(pitch, roll, yaw + 90, c);
    }
    put(name, opts = {}) {
        drain();
        if (!name || typeof name !== "string" || name.length >= 64)
            throw __shapeErr("BA201", "put() requires a short string name (1..63 chars)", JSON.stringify(name));
        const replace = !!opts.replace;
        if (opts.unique && state.objects.some(o => o.name === name)) {
            let k = 1;
            while (state.objects.some(o => o.name === `${name}_${k}`)) k++;
            name = `${name}_${k}`;
        }
        const existing = state.objects.find(o => o.name === name);
        if (existing && !replace) {
            throw __shapeErr("BA201", `part '${name}' already exists in scene`, `put("${name}")`, "use a unique name, pass { unique: true } in loops, { replace: true }, or call .set(name)", `.put("${name}", { unique: true })`);
        }
        const material = this.surface != null ? __shapeCompileMat(this.surface) : (existing?.material ?? null);
        const res = __call("shape", { kind: "commit", id: this.id, name, replace });
        let rec;
        if (existing && replace) {
            rec = existing;
            rec.location = [0, 0, 0]; rec.rotation = [0, 0, 0]; delete rec.rotation_euler; rec.scale = [1, 1, 1];
            rec.material = material;
            rec.shape = true;
            rec.smooth = this.angle !== null;
            if (rec.smooth) rec.angle = this.angle * Math.PI / 180;
            rec.shapeAnchors = this.anchors;
            if (res.creases && res.creases.length) rec.shapeCreases = res.creases;
            else delete rec.shapeCreases;
            changed();
        } else {
            rec = registerMesh(res.object);
            rec.shape = true;
            rec.material = material;
            rec.smooth = this.angle !== null;
            if (rec.smooth) rec.angle = this.angle * Math.PI / 180;
            rec.shapeAnchors = this.anchors;
            if (res.creases && res.creases.length) rec.shapeCreases = res.creases;
            changed();
        }
        if (opts.parent) rec.shapeParent = opts.parent;
        // Emit attached decal patches tagged isDecal so QA & framing skip them.
        if (this.decals.length) {
            for (let i = 0; i < this.decals.length; i++) {
                const dc = this.decals[i];
                const dName = `${name}__decal_${i}`.slice(0, 63);
                const qid = __call("shape", { kind: "decal_quad", id: this.id, opts: dc });
                const oldD = state.objects.find(o => o.name === dName);
                const dRes = __call("shape", { kind: "commit", id: qid, name: dName, replace: !!oldD });
                const dRec = oldD || registerMesh(dRes.object);
                dRec.isDecal = true;
                dRec.smooth = false;
                dRec.material = __shapeCompileDecalMat(dc.path, dc.alpha, dc.roughness, dc.coat);
                changed();
            }
        }
        return __makePart(name);
    }
    set(name, opts = {}) { return this.put(name, { ...opts, replace: true }); }
    commit(name) { const n = unique(state.objects, name); this.put(n, { replace: false }); return this; }
}

function __shapeId(v) {
    if (v instanceof __Shape) return v.id;
    if (v && v.__shapePart) return __call("shape", { kind: "from_object", name: v.name });
    throw __shapeErr("BA301", "expected a Shape or Part", typeof v, "pass a shape such as box(1) or a committed Part");
}

function __targetBbox(v) {
    if (v instanceof __Shape) return v.stats().bbox;
    if (v && v.__shapePart) return __call("shape", { kind: "obj_bounds", name: v.name });
    if (typeof v === "string") return __call("shape", { kind: "obj_bounds", name: v });
    throw __shapeErr("BA202", "expected a Shape, Part, or part name", String(v));
}

function __makePart(name) {
    const rec = () => {
        const r = state.objects.find(o => o.name === name);
        if (!r) {
            const names = state.objects.filter(o => o.type === "MESH" && !o.studioRig && !o.isDecal).map(o => o.name);
            throw __shapeUnknown("BA202", "part", name, names, h => `doc.get("${h}")`);
        }
        return r;
    };
    const bounds = () => __call("shape", { kind: "obj_bounds", name });
    const part = {
        __shapePart: true, name,
        get bbox() { const b = bounds(); return { min: b.min, max: b.max }; },
        get size() { return bounds().size; },
        get center() { return bounds().center; },
        get pos() { return bounds().center; },
        anchor(n) {
            const r = rec();
            if (r.shapeAnchors && Object.hasOwn(r.shapeAnchors, n)) return { ...r.shapeAnchors[n], pos: r.shapeAnchors[n].pos.slice() };
            const a = __builtinAnchor(bounds(), n);
            if (a) return a;
            throw __shapeUnknown("BA203", "anchor", n, __BUILTIN_ANCHORS);
        },
        face(side, opts = {}) {
            const bb = bounds();
            const f = __faceBasis(side);
            const anc = __builtinAnchor(bb, side);
            const u = opts.u ?? 0.5, v = opts.v ?? 0.5;
            const fw = Math.abs(__vDot(f.u, bb.size)), fh = Math.abs(__vDot(f.v, bb.size));
            const pos = __vAdd(__vAdd(anc.pos, __vMul(f.u, (u - 0.5) * fw)), __vMul(f.v, (v - 0.5) * fh));
            return { pos, dir: f.n, up: f.v, u: f.u, v: f.v, w: fw, h: fh };
        },
        move(x, y, z) { return __doc.update(name, { move: [x, y, z] }); },
        rot(rx, ry, rz) { return __doc.update(name, { rot: [rx, ry, rz] }); },
        scale(s) { return __doc.update(name, { scale: Array.isArray(s) ? s : [s, s, s] }); },
        mat(spec, overrides) { return __doc.update(name, { mat: __shapeMat(spec, overrides) }); },
        key(frame, pose, opts) { __key(name, frame, pose, opts); return part; },
        skin(rigObj, mode = "auto", opts = {}) { __skinPart(name, rigObj, mode, opts); return part; },
        stats() { return __doc.toShape(name).stats(); },
        toShape() { return __doc.toShape(name); },
        remove() { return __doc.remove(name); },
    };
    return part;
}

// Builder factories
function __splitOpts(args) {
    const copy = args.slice();
    const last = copy[copy.length - 1];
    const isPlain = last && typeof last === "object" && !Array.isArray(last) && !(last instanceof __Shape) && !last.__shapePart && !last.__shapeMat && !last.pos && !last.__linear;
    const opts = isPlain ? { ...copy.pop() } : {};
    return [copy, opts];
}

function __mkSolid(kind, args, opts) {
    const surface = opts.mat;
    delete opts.mat;
    if (opts.at && !Array.isArray(opts.at[0])) opts.at = __toPt(opts.at);
    const id = __shapeCall(kind, args, opts);
    const sh = new __Shape(id);
    return surface !== undefined ? sh.mat(surface) : sh;
}

const __builders = {};
for (const kind of ["box", "cyl", "cone", "sphere", "icosphere", "capsule", "dome", "wedge", "torus", "pipe", "polygon", "plane", "cushion", "gear", "text3d", "sheet"]) {
    __builders[kind] = (...raw) => {
        const [args, opts] = __splitOpts(raw);
        return __mkSolid(kind, args, opts);
    };
}
__builders.rbox = (w, d, h, r, opts = {}) => __mkSolid("rbox", [w, d, h, r], { ...opts });
__builders.strut = (a, b, r, opts = {}) => __mkSolid("strut", [__toPt(a), __toPt(b), r], { ...opts });
__builders.revolve = (pts, opts = {}) => __mkSolid("revolve", [pts], { ...opts });
__builders.extrude = (pts2d, h, opts = {}) => {
    const o = { ...opts };
    const z0 = o.z0 ?? 0; delete o.z0;
    return __mkSolid("extrude2d", [pts2d, z0, z0 + h], o);
};
__builders.extrude2d = (pts2d, z0, z1, opts = {}) => __mkSolid("extrude2d", [pts2d, z0, z1], { ...opts });
__builders.tube = (ptsOrPath, r = 0.02, opts = {}) => {
    const o = { ...opts };
    const pts = ptsOrPath.map(__toPt);
    const rad = typeof r === "function" ? pts.map((_, i) => r(pts.length > 1 ? i / (pts.length - 1) : 0)) : r;
    return __mkSolid("tube", [pts, rad], o);
};
__builders.arcTube = (...raw) => {
    // Support both new named-object form arcTube({center,rx,rz,a0,a1,plane,ease}, r, opts) and 6-arg form
    if (raw[0] && typeof raw[0] === "object" && !Array.isArray(raw[0])) {
        const spec = raw[0], r = raw[1] ?? spec.r ?? 0.02, opts = { ...(raw[2] || {}) };
        const c = __toPt(spec.center ?? [0, 0, 0]);
        const rx = spec.rx ?? spec.r ?? 0.5, rz = spec.rz ?? rx;
        const a0 = spec.a0 ?? spec.start ?? 0, a1 = spec.a1 ?? spec.end ?? 180;
        const segs = opts.segs ?? 40;
        const ease = spec.ease ?? 0;
        const plane = spec.plane ?? "xz";
        const pts = [];
        for (let i = 0; i <= segs; i++) {
            let t = i / segs;
            if (ease > 0) { const st = t * t * (3 - 2 * t); t = t + (st - t) * __clamp(ease); }
            const a = (a0 + (a1 - a0) * t) * Math.PI / 180;
            const u = rx * Math.cos(a), v = rz * Math.sin(a);
            if (plane === "xy") pts.push([c[0] + u, c[1] + v, c[2]]);
            else if (plane === "yz") pts.push([c[0], c[1] + u, c[2] + v]);
            else pts.push([c[0] + u, c[1], c[2] + v]);
        }
        return __mkSolid("tube", [pts, r], { segs: opts.radial ?? 24, mat: opts.mat, closed: false });
    }
    const [args, opts] = __splitOpts(raw);
    return __mkSolid("arcTube", args, opts);
};
__builders.sweep = (profile2d, path3d, opts = {}) => __mkSolid("sweep", [profile2d, path3d.map(__toPt)], { ...opts });
__builders.loft = (rings, opts = {}) => {
    const o = { ...opts };
    if (o.loop !== undefined) { o.closed = !!o.loop; delete o.loop; }
    const norm = rings.map(ring => {
        if (Array.isArray(ring)) return ring.map(__toPt);
        if (ring && typeof ring === "object") {
            if (Array.isArray(ring.pts)) return ring.pts.map(([x, y]) => [x, y, ring.z ?? 0]);
            if (ring.rx !== undefined) {
                const segs = ring.segs ?? 32, exp = 2 / (ring.n ?? 2);
                const [cx, cy] = ring.at ?? [0, 0], z = ring.z ?? 0, ry = ring.ry ?? ring.rx;
                const sp = (v, e) => Math.sign(v) * Math.pow(Math.abs(v), e);
                return Array.from({ length: segs }, (_, i) => {
                    const a = 2 * Math.PI * i / segs;
                    return [cx + ring.rx * sp(Math.cos(a), exp), cy + ry * sp(Math.sin(a), exp), z];
                });
            }
        }
        throw __shapeErr("BA305", "loft ring must be [[x,y,z],...], { z, pts }, or { z, rx, ry, n }");
    });
    return __mkSolid("loft", [norm], o);
};
// --- Analytical Smooth-Blended SDF CSG DAG (`sdf.*` + `sdf.profileHull`) ---
class __Sdf {
    constructor(node) {
        this.__isSdf = true;
        this.node = node;
        Object.freeze(this);
    }
    at(x, y, z) {
        const p = (Array.isArray(x) || (x && typeof x === "object")) ? __toPt(x) : [x, y ?? 0, z ?? 0];
        return new __Sdf({ op: "translate", child: this.node, offset: p });
    }
    move(x, y, z) { return this.at(x, y, z); }
    rot(rx, ry, rz) {
        const d = Array.isArray(rx) ? [rx[0], rx[1] ?? 0, rx[2] ?? 0] : [rx, ry ?? 0, rz ?? 0];
        return new __Sdf({ op: "rotate", child: this.node, deg: d });
    }
    scale(sx, sy, sz) {
        const s = Array.isArray(sx) ? [sx[0], sx[1] ?? sx[0], sx[2] ?? sx[0]] : [sx, sy ?? sx, sz ?? sy ?? sx];
        return new __Sdf({ op: "scale", child: this.node, scale: s });
    }
    offset(d) { return new __Sdf({ op: "offset", child: this.node, d }); }
    round(r) { return this.offset(r); }
    shell(t) { return new __Sdf({ op: "shell", child: this.node, t }); }
    onion(t) { return this.shell(t); }
    mirrorX(k = 0) {
        const kk = typeof k === "object" ? (k?.k ?? 0) : (k ?? 0);
        return new __Sdf({ op: "mirror", child: this.node, axis: "x", k: kk });
    }
    mirror_x(k = 0) { return this.mirrorX(k); }
    mirror(axis = "x", k = 0) {
        if (typeof axis === "number") return this.mirrorX(axis);
        return new __Sdf({ op: "mirror", child: this.node, axis, k: k ?? 0 });
    }
    symmetrize(axis = "x", k = 0) { return this.mirror(axis, k); }
    union(other, k = 0) {
        if (Array.isArray(other)) return other.reduce((acc, item) => acc.union(item, k), this);
        const oNode = __toSdfNode(other);
        const kk = typeof k === "object" ? (k?.k ?? 0) : (k ?? 0);
        if (this.node.op === "union") {
            return new __Sdf({ op: "union", items: [...this.node.items, { node: oNode, k: kk }] });
        }
        return new __Sdf({ op: "union", items: [{ node: this.node, k: 0 }, { node: oNode, k: kk }] });
    }
    smoothUnion(other, k = 0.012) { return this.union(other, k); }
    smooth_union(other, k = 0.012) { return this.union(other, k); }
    add(other, k = 0) { return this.union(other, k); }
    diff(other, k = 0) {
        if (Array.isArray(other)) return other.reduce((acc, item) => acc.diff(item, k), this);
        const oNode = __toSdfNode(other);
        const kk = typeof k === "object" ? (k?.k ?? 0) : (k ?? 0);
        if (this.node.op === "diff") {
            return new __Sdf({ op: "diff", a: this.node.a, cutters: [...this.node.cutters, { node: oNode, k: kk }] });
        }
        return new __Sdf({ op: "diff", a: this.node, cutters: [{ node: oNode, k: kk }] });
    }
    smoothDiff(other, k = 0.008) { return this.diff(other, k); }
    smooth_diff(other, k = 0.008) { return this.diff(other, k); }
    cut(other, k = 0) { return this.diff(other, k); }
    smoothCut(other, k = 0.008) { return this.diff(other, k); }
    sub(other, k = 0) { return this.diff(other, k); }
    intersect(other, k = 0) {
        if (Array.isArray(other)) return other.reduce((acc, item) => acc.intersect(item, k), this);
        const oNode = __toSdfNode(other);
        const kk = typeof k === "object" ? (k?.k ?? 0) : (k ?? 0);
        return new __Sdf({ op: "intersect", a: this.node, b: oNode, k: kk });
    }
    smoothIntersect(other, k = 0.012) { return this.intersect(other, k); }
    smooth_intersect(other, k = 0.012) { return this.intersect(other, k); }
    planeCut(point, normal, k = 0.008, opts = {}) {
        const pt = __toPt(point), nm = __toPt(normal);
        let cur = this.intersect(new __Sdf({ op: "plane", point: pt, normal: nm }), k);
        if (opts && (opts.mirrorX || opts.symmetry === "x")) {
            cur = cur.intersect(new __Sdf({ op: "plane", point: [-pt[0], pt[1], pt[2]], normal: [-nm[0], nm[1], nm[2]] }), k);
        }
        return cur;
    }
    plane_cut(point, normal, k = 0.008) { return this.planeCut(point, normal, k); }
    toMesh(voxelSize, opts = {}) {
        let o = { ...(opts || {}) };
        if (voxelSize && typeof voxelSize === "object") {
            o = { ...voxelSize };
        } else if (voxelSize !== undefined && voxelSize !== null) {
            o.voxelSize = voxelSize;
        }
        const surface = o.mat;
        delete o.mat;
        const id = __call("shape", { kind: "sdf_tree", tree: this.node, opts: o });
        const sh = new __Shape(id);
        return surface !== undefined ? sh.mat(surface) : sh;
    }
    toShape(voxelSize, opts = {}) { return this.toMesh(voxelSize, opts); }
    // Forgiving fallbacks if an agent calls Shape methods directly on an __Sdf without .toMesh()
    mat(spec, overrides) { return this.toMesh().mat(spec, overrides); }
    put(name, opts) { return this.toMesh().put(name, opts); }
    set(name, opts) { return this.toMesh().set(name, opts); }
    commit(name) { return this.toMesh().commit(name); }
    stats() { return this.toMesh().stats(); }
}

function __toSdfNode(x) {
    if (x instanceof __Sdf) return x.node;
    if (x instanceof __Shape || (x && x.__shapePart)) return { op: "mesh", id: __shapeId(x) };
    if (typeof x === "string") return { op: "mesh", id: __call("shape", { kind: "from_object", name: x }) };
    if (x && typeof x === "object" && x.op) return x;
    throw __shapeErr("BA301", "expected an SDF node (e.g. sdf.sphere(0.1)) or Shape", String(x));
}

function __applySdfOpts(s, opts) {
    if (!opts || typeof opts !== "object") return s;
    let cur = s;
    if (opts.scale !== undefined) cur = cur.scale(opts.scale);
    if (opts.rot !== undefined) cur = cur.rot(opts.rot);
    if (opts.at !== undefined) cur = cur.at(opts.at);
    if (opts.mirrorX) cur = cur.mirrorX(typeof opts.mirrorX === "number" ? opts.mirrorX : 0);
    return cur;
}

function __smoothClosed2D(pts, per = 5) {
    const L = pts.length;
    if (L < 4 || per <= 1) return pts;
    const out = [];
    for (let i = 0; i < L; i++) {
        const p0 = pts[(i - 1 + L) % L], p1 = pts[i], p2 = pts[(i + 1) % L], p3 = pts[(i + 2) % L];
        for (let k = 0; k < per; k++) {
            const t = k / per, t2 = t * t, t3 = t2 * t;
            out.push([
                0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3),
                0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3),
            ]);
        }
    }
    return out;
}

function __norm2DPoly(pts, autoMirrorX = false, smoothCurve = false) {
    if (!Array.isArray(pts) || pts.length < 3)
        throw __shapeErr("BA302", "2D polygon requires at least 3 [u, v] points", JSON.stringify(pts));
    // Strip duplicate closing vertex if repeated
    let clean = pts.map(p => [Number(p[0]), Number(p[1])]);
    if (clean.length > 3 && Math.hypot(clean[0][0] - clean[clean.length - 1][0], clean[0][1] - clean[clean.length - 1][1]) < 1e-6) {
        clean.pop();
    }
    if (autoMirrorX) {
        const minU = Math.min(...clean.map(p => p[0]));
        const maxU = Math.max(...clean.map(p => p[0]));
        if (minU >= -1e-4 && maxU > 1e-4 && Math.abs(clean[0][0]) <= 1.5e-3 && Math.abs(clean[clean.length - 1][0]) <= 1.5e-3) {
            const left = clean.slice(1, -1).reverse().map(([u, v]) => [-u, v]);
            clean = [...clean, ...left];
        }
    }
    return smoothCurve ? __smoothClosed2D(clean, 5) : clean;
}

const __sdfFn = (ops, opts = {}) => {
    if (ops instanceof __Sdf) return ops.toMesh(opts);
    const norm = ops.map(op => {
        const out = { ...op };
        if (out.kind && !out.type) { out.type = out.kind; delete out.kind; }
        if (out.op === "sub") out.op = "subtract";
        if (out.op === "int") out.op = "intersect";
        if (out.type === "ellipsoid" && out.rx !== undefined) { out.r = [out.rx, out.ry ?? out.rx, out.rz ?? out.rx]; delete out.rx; delete out.ry; delete out.rz; }
        if (out.type === "box" && out.w !== undefined) { out.size = [out.w, out.d ?? out.w, out.h ?? out.w]; delete out.w; delete out.d; delete out.h; }
        if (out.a) out.a = __toPt(out.a);
        if (out.b) out.b = __toPt(out.b);
        if (out.at) out.at = __toPt(out.at);
        return out;
    });
    return __mkSolid("sdf", [norm], { ...opts });
};

Object.assign(__sdfFn, {
    sphere: (r, opts) => __applySdfOpts(new __Sdf({ op: "sphere", r }), opts),
    ellipsoid: (rx, ry, rz, opts) => {
        if (Array.isArray(rx)) return __applySdfOpts(new __Sdf({ op: "ellipsoid", r: [rx[0], rx[1] ?? rx[0], rx[2] ?? rx[0]] }), ry);
        return __applySdfOpts(new __Sdf({ op: "ellipsoid", r: [rx, ry ?? rx, rz ?? ry ?? rx] }), opts);
    },
    capsule: (p0, p1, r, opts) => __applySdfOpts(new __Sdf({ op: "capsule", a: __toPt(p0), b: __toPt(p1), r }), opts),
    taperedCapsule: (p0, p1, r0, r1, opts) => __applySdfOpts(new __Sdf({ op: "tapered_capsule", a: __toPt(p0), b: __toPt(p1), r0, r1: r1 ?? r0 }), opts),
    roundCone: (p0, p1, r0, r1, opts) => __sdfFn.taperedCapsule(p0, p1, r0, r1, opts),
    spline: (points, radii = 0.01, opts = {}) => {
        const pts = points.map(__toPt);
        let rads;
        if (typeof radii === "number") rads = pts.map(() => radii);
        else if (typeof radii === "function") rads = pts.map((_, i) => radii(pts.length > 1 ? i / (pts.length - 1) : 0, i));
        else if (Array.isArray(radii)) {
            if (radii.length === pts.length) rads = radii.slice();
            else if (radii.length >= 2) {
                rads = pts.map((_, i) => {
                    const u = (pts.length > 1 ? i / (pts.length - 1) : 0) * (radii.length - 1);
                    const k = Math.min(radii.length - 2, Math.floor(u));
                    return radii[k] + (radii[k + 1] - radii[k]) * (u - k);
                });
            } else rads = pts.map(() => radii[0] ?? 0.01);
        } else throw __shapeErr("BA302", "sdf.spline radii must be a number, array, or (t) => r function");
        return __applySdfOpts(new __Sdf({ op: "spline", points: pts, radii: rads, linear: !!opts?.linear, k: opts?.k ?? 0 }), opts);
    },
    rbox: (w, d, h, r = 0, opts) => {
        if (Array.isArray(w)) return __applySdfOpts(new __Sdf({ op: "rbox", size: [w[0], w[1] ?? w[0], w[2] ?? w[0]], r: d ?? 0 }), h);
        if (typeof d === "object" && d !== null) return __applySdfOpts(new __Sdf({ op: "rbox", size: [w, w, w], r: d.r ?? 0 }), d);
        if (typeof r === "object" && r !== null) return __applySdfOpts(new __Sdf({ op: "rbox", size: [w, d ?? w, h ?? w], r: r.r ?? 0 }), r);
        return __applySdfOpts(new __Sdf({ op: "rbox", size: [w, d ?? w, h ?? d ?? w], r }), opts);
    },
    box: (w, d, h, opts) => __sdfFn.rbox(w, d ?? w, h ?? d ?? w, 0, opts),
    cyl: (r, h, opts = {}) => __applySdfOpts(new __Sdf({ op: "cyl", r, h, round: opts?.round ?? opts?.r ?? 0, axis: opts?.axis ?? "z" }), opts),
    cone: (r0, r1, h, opts = {}) => __applySdfOpts(new __Sdf({ op: "cone", r0, r1, h, round: opts?.round ?? 0, axis: opts?.axis ?? "z" }), opts),
    torus: (R, r, opts = {}) => __applySdfOpts(new __Sdf({ op: "torus", major: R, minor: r, axis: opts?.axis ?? "z" }), opts),
    extrude2D: (poly2d, depth, opts = {}) => {
        const plane = opts.plane ?? "xz";
        const poly = __norm2DPoly(poly2d, plane === "xz" && opts.autoMirror !== false, !!opts.smooth);
        const s = new __Sdf({ op: "extrude2d", poly, depth, plane, round: opts.round ?? 0 });
        return __applySdfOpts(s, opts);
    },
    extrude2d: (poly2d, depth, opts = {}) => __sdfFn.extrude2D(poly2d, depth, opts),
    planeCut: (point, normal) => new __Sdf({ op: "plane", point: __toPt(point), normal: __toPt(normal) }),
    mesh: (shapeOrPart) => new __Sdf(__toSdfNode(shapeOrPart)),
    union: (list, k = 0) => {
        const arr = Array.isArray(list) ? list : [list];
        if (!arr.length) throw __shapeErr("BA301", "sdf.union expects a non-empty array of SDF nodes");
        let acc = arr[0] instanceof __Sdf ? arr[0] : new __Sdf(__toSdfNode(arr[0]));
        for (let i = 1; i < arr.length; i++) acc = acc.union(arr[i], k);
        return acc;
    },
    smoothUnion: (list, k = 0.012) => __sdfFn.union(list, k),
    intersect: (list, k = 0) => {
        const arr = Array.isArray(list) ? list : [list];
        if (!arr.length) throw __shapeErr("BA301", "sdf.intersect expects a non-empty array of SDF nodes");
        let acc = arr[0] instanceof __Sdf ? arr[0] : new __Sdf(__toSdfNode(arr[0]));
        for (let i = 1; i < arr.length; i++) acc = acc.intersect(arr[i], k);
        return acc;
    },
    smoothIntersect: (list, k = 0.012) => __sdfFn.intersect(list, k),
    profileHull: (spec = {}) => {
        const k = spec.k ?? 0.012;
        const round = spec.round ?? 0.004;
        const smooth = spec.smooth !== false && !spec.linear;
        const front = spec.front ? __norm2DPoly(spec.front, true, smooth) : null;
        const side = spec.side ? __norm2DPoly(spec.side, false, smooth) : null;
        const top = spec.top ? __norm2DPoly(spec.top, true, smooth) : null;
        if (!front && !side && !top)
            throw __shapeErr("BA302", "sdf.profileHull({ front?, side?, top?, k?, round? }) requires at least front or side 2D polygon");
        const spanOf = (pts, idx) => {
            if (!pts) return null;
            let lo = Infinity, hi = -Infinity;
            for (const p of pts) { lo = Math.min(lo, p[idx]); hi = Math.max(hi, p[idx]); }
            return [lo, hi, hi - lo];
        };
        const xSpan = spanOf(front, 0) ?? spanOf(top, 0) ?? [-0.5, 0.5, 1.0];
        const ySpan = spanOf(side, 0) ?? spanOf(top, 1) ?? [-0.5, 0.5, 1.0];
        const zSpan = spanOf(front, 1) ?? spanOf(side, 1) ?? [-0.5, 0.5, 1.0];
        const pad = 4 * (k + round) + 0.2;
        const parts = [];
        if (front) {
            const dY = spec.depth ?? (Math.max(Math.abs(ySpan[0]), Math.abs(ySpan[1])) * 2 + pad);
            parts.push(new __Sdf({ op: "extrude2d", poly: front, depth: dY, plane: "xz", round }));
        }
        if (side) {
            const dX = spec.depth ?? (Math.max(Math.abs(xSpan[0]), Math.abs(xSpan[1])) * 2 + pad);
            parts.push(new __Sdf({ op: "extrude2d", poly: side, depth: dX, plane: "yz", round }));
        }
        if (top) {
            const zMid = (zSpan[0] + zSpan[1]) * 0.5;
            const dZ = spec.depth ?? (zSpan[2] + pad);
            parts.push(new __Sdf({ op: "extrude2d", poly: top, depth: dZ, plane: "xy", round }).at(0, 0, zMid));
        }
        let acc = parts[0];
        for (let i = 1; i < parts.length; i++) acc = acc.intersect(parts[i], k);
        return __applySdfOpts(acc, spec);
    },
});
__builders.sdf = __sdfFn;

function __stack(shapes, opts = {}) {
    if (!Array.isArray(shapes) || !shapes.length) throw __shapeErr("BA302", "stack() expects a nonempty array of shapes");
    const axis = opts.axis ?? "z", gap = opts.gap ?? 0;
    const to = axis === "z" ? "top" : axis === "x" ? "right" : "back";
    const from = axis === "z" ? "bottom" : axis === "x" ? "left" : "front";
    let acc = shapes[0], prev = shapes[0];
    for (let i = 1; i < shapes.length; i++) {
        const placed = shapes[i].on(prev, { to, from, gap });
        acc = acc.join(placed);
        prev = placed;
    }
    return acc;
}

// World, studio, light, frame, camera (zero-trig!)
function __shapeWorld(opts = {}) {
    if (typeof opts?.graph === "function") return __shapeWorld.graph(opts.graph, opts);
    __shapeWorldSet = true;
    const strength = opts.strength ?? 1.0;
    const name = "ShapeWorld";
    let w = state.worlds.find(x => x.name === name);
    if (!w) { w = { name, use_nodes: true, color: [0.05, 0.05, 0.05, 1] }; state.worlds.push(w); }
    const tree = { nodes: [], links: [], next: 1 };
    const add = (type, values = {}, x = 0, y = 0) => {
        const [nname, inputs, outputs, defProps] = catalog[type];
        const node = {
            id: tree.next++, name: nname, type: "ShaderNode" + type,
            props: { location: [x, y], label: "", ...defProps },
            inputs: inputs.map(v => {
                const [iname, initial] = typeof v === "string" ? [v] : v;
                const val = values[iname] ?? initial;
                return val === undefined ? { name: iname } : { name: iname, value: val };
            }),
            outputs: outputs.map(oname => ({ name: oname })),
        };
        tree.nodes.push(node);
        return node;
    };
    const link = (a, out, b, inp) => tree.links.push({
        from: a.id, to: b.id, out, input: inp,
        out_index: a.outputs.findIndex(o => o.name === out),
        input_index: b.inputs.findIndex(i => i.name === inp),
    });
    const out = add("OutputWorld", {}, 300, 0);
    if (opts.sky) {
        const sc = typeof opts.sky === "object" ? opts.sky : opts;
        const modelRaw = String(typeof opts.sky === "string" ? opts.sky : (sc.model ?? "nishita")).toUpperCase();
        const sky_type = modelRaw === "PREETHAM" ? "PREETHAM" : modelRaw === "HOSEK" || modelRaw === "HOSEK_WILKIE" ? "HOSEK_WILKIE" : modelRaw === "MULTIPLE_SCATTERING" ? "MULTIPLE_SCATTERING" : "NISHITA";
        const elevDeg = sc.sunElevation ?? sc.elevation ?? 18;
        const rotDeg = sc.sunRotation ?? sc.rotation ?? sc.azimuth ?? 35;
        const elev = elevDeg * Math.PI / 180;
        const rot = rotDeg * Math.PI / 180;
        const ce = Math.cos(elev);
        const skyNode = add("TexSky", {}, -360, 0);
        skyNode.props = {
            ...skyNode.props,
            sky_type,
            sun_disc: sc.sunDisc ?? sc.sun_disc ?? true,
            sun_size: (sc.sunSize ?? 0.545) * Math.PI / 180,
            sun_intensity: sc.sunIntensity ?? 1.0,
            sun_elevation: elev,
            sun_rotation: rot,
            sun_direction: [Math.sin(rot) * ce, -Math.cos(rot) * ce, Math.sin(elev)],
            altitude: sc.altitude ?? 0,
            air_density: sc.air ?? sc.airDensity ?? 1.0,
            dust_density: sc.dust ?? sc.aerosol ?? sc.dustDensity ?? 1.2,
            aerosol_density: sc.dust ?? sc.aerosol ?? sc.dustDensity ?? 1.2,
            ozone_density: sc.ozone ?? sc.ozoneDensity ?? 1.2,
            turbidity: sc.turbidity ?? 2.2,
            ground_albedo: sc.groundAlbedo ?? 0.3,
        };
        const bg = add("Background", { Strength: opts.strength ?? sc.strength ?? 0.35 }, 0, 0);
        link(skyNode, "Color", bg, "Color");
        link(bg, "Background", out, "Surface");
        state.scene.view_settings.view_transform = "AgX";
        if (opts.exposure !== undefined || sc.exposure !== undefined) {
            state.scene.view_settings.exposure = opts.exposure ?? sc.exposure;
        }
    } else if (opts.top || opts.horizon || opts.bottom) {
        const top = __parseColor(opts.top ?? "#1c2430", "world.top");
        const mid = __parseColor(opts.horizon ?? "#3b424c", "world.horizon");
        const bot = __parseColor(opts.bottom ?? "#121418", "world.bottom");
        const tc = add("TexCoord", {}, -720, 0);
        const sep = add("SeparateXYZ", {}, -520, 0);
        const ramp = add("ValToRGB", {}, -300, 0);
        ramp.ramp = {
            interpolation: "LINEAR", color_mode: "RGB",
            elements: [
                { position: 0.0, color: [...bot, 1] },
                { position: 0.48, color: [...mid, 1] },
                { position: 1.0, color: [...top, 1] },
            ],
        };
        const bg = add("Background", { Strength: strength }, 0, 0);
        link(tc, "Generated", sep, "Vector");
        link(sep, "Z", ramp, "Fac");
        link(ramp, "Color", bg, "Color");
        link(bg, "Background", out, "Surface");
    } else {
        const col = __parseColor(opts.color ?? "#181a1f", "world.color");
        const bg = add("Background", { Color: [...col, 1], Strength: strength }, 0, 0);
        link(bg, "Background", out, "Surface");
        w.color = [...col, 1];
    }
    w.use_nodes = true;
    w.tree = tree;
    state.scene.world = name;
    changed();
}

function __shapeSky(modelOrOpts = "nishita", opts = {}) {
    if (modelOrOpts && typeof modelOrOpts === "object") {
        __shapeWorld({ ...modelOrOpts, sky: modelOrOpts.model ?? "nishita" });
    } else {
        __shapeWorld({ ...opts, sky: String(modelOrOpts) });
    }
}

const __aimRot = (from, to) => {
    const d = __vSub(to, from);
    return [Math.atan2(Math.hypot(d[0], d[1]), -d[2]), 0, Math.atan2(-d[0], d[1])];
};

function __shapeLight(kind, opts = {}) {
    const t = String(kind).toUpperCase();
    if (!["AREA", "POINT", "SUN"].includes(t))
        throw __shapeUnknown("BA104", "light kind", kind, ["area", "point", "sun"], h => `light("${h}", ...)`);
    const at = __toPt(opts.at ?? [2, -2, 3]);
    let rotation = [0.6, 0, 0.5];
    if (opts.look !== undefined) {
        const lp = (opts.look instanceof __Shape || opts.look?.__shapePart) ? opts.look.center : __toPt(opts.look);
        rotation = __aimRot(at, lp);
    } else if (opts.rot) {
        rotation = opts.rot.map(v => v * Math.PI / 180);
    }
    const color = opts.color ? __parseColor(opts.color, "light.color") : [1, 1, 1];
    const energy = opts.power ?? (t === "SUN" ? 3 : 120);
    const size = Array.isArray(opts.size) ? opts.size[0] : (opts.size ?? 0.8);
    if (opts.name) { const ex = state.objects.find(o => o.name === opts.name && o.type === "LIGHT"); if (ex) remove(ex); }
    const name = opts.name ?? unique(state.objects, t === "SUN" ? "Sun" : "Light");
    const light = addSpecial("LIGHT", { name, type: t, location: at, rotation, color, energy, size });
    const lRec = find(state.objects, light.object);
    if (!opts.visibleCamera) lRec.hide_camera = true;
    if (opts.angle !== undefined) find(state.lights, lRec.data).angle = opts.angle * Math.PI / 180;
    changed();
    return light.object;
}

const __STUDIO_PRESETS = ["product", "daylight", "dramatic", "warm", "dark", "clay"];
function __shapeStudio(preset = "product", opts = {}) {
    if (!__STUDIO_PRESETS.includes(preset))
        throw __shapeUnknown("BA102", "studio preset", preset, __STUDIO_PRESETS, h => `studio("${h}")`);
    if (opts && opts.rulers !== undefined) {
        state.shapeRulers = opts.rulers;
        changed();
    }
    __shapeRig = { preset, opts };
}

function __shapeRulers(enabled = true) {
    state.shapeRulers = enabled;
    changed();
}

function __compileRulerMats() {
    let axMat = state.materials.find(m => m.name === "__StudioRulerAxesMat")?.name;
    if (!axMat) {
        axMat = __shapeMat.graph(n =>
            n.mixShader(n.transparent("#ffffff"), n.emission("#ffd166", 1.8), n.lightPath().isCameraRay),
            { name: "__StudioRulerAxesMat" }
        ).name;
    }
    let grMat = state.materials.find(m => m.name === "__StudioRulerGridMat")?.name;
    if (!grMat) {
        grMat = __shapeMat.graph(n =>
            n.mixShader(n.transparent("#ffffff"), n.emission("#7dd3fc", 1.1), n.math("MULTIPLY", n.lightPath().isCameraRay, 0.30)),
            { name: "__StudioRulerGridMat" }
        ).name;
    }
    return { axMat, grMat };
}

const __VIEWS = {
    hero: [32, 20], three_quarter: [32, 16], quarter: [32, 16],
    front: [0, 8], back: [180, 8], left: [-90, 8], right: [90, 8],
    profile: [90, 6], side: [90, 6], top: [0, 88], iso: [45, 35],
};
function __shapeFrame(target = "all", opts = {}) {
    const view = opts.view ? __VIEWS[opts.view] : null;
    if (opts.view && !view) throw __shapeUnknown("BA205", "view preset", opts.view, Object.keys(__VIEWS), h => `frame("all", { view: "${h}" })`);
    const azimuth = opts.azimuth ?? (view ? view[0] : 32);
    const elevation = opts.elevation ?? (view ? view[1] : 20);
    const fov = __numRange(opts.fov ?? 36, "fov", 5, 160, "BA205");
    const fill = __numRange(opts.fill ?? 0.82, "fill", 0.01, 1.0, "BA205");
    let box = null;
    if (target !== "all" && target != null) {
        const list = Array.isArray(target) ? target : [target];
        for (const item of list) {
            const b = __targetBbox(item);
            if (!box) box = { min: b.min.slice(), max: b.max.slice() };
            else for (let i = 0; i < 3; i++) { box.min[i] = Math.min(box.min[i], b.min[i]); box.max[i] = Math.max(box.max[i], b.max[i]); }
        }
    }
    let offset = [0, 0, 0];
    if (opts.offset !== undefined) {
        if (!Array.isArray(opts.offset) || opts.offset.length !== 3 || !opts.offset.every(Number.isFinite))
            throw __shapeErr("BA205", "frame offset must be [dx, dy, dz]", JSON.stringify(opts.offset), "pass 3 world-space meter offsets", "frame(\"all\", { offset: [0, 0, 0.05] })");
        offset = opts.offset.slice();
    }
    __shapeView = { box, deferred: target === "all" || target == null, azimuth, elevation, fov, fill, offset, dof: opts.dof ?? null, exclude: opts.exclude ?? null };
}

function __applyDof(camData, dof, at, defaultDist) {
    if (!dof) return;
    if (dof === false) { camData.dof = { use_dof: false, focus_distance: 10, aperture_fstop: 2.8 }; return; }
    const d = typeof dof === "number" ? { fstop: dof, focus: "auto" } : dof;
    const fstop = __numRange(d.fstop ?? d.aperture_fstop ?? 2.8, "dof.fstop", 0.1, 64, "BA205");
    let focus = defaultDist;
    if (typeof d.focus === "number") focus = __numRange(d.focus, "dof.focus", 0.001, 1e6, "BA205");
    else if (typeof d.focus_distance === "number") focus = __numRange(d.focus_distance, "dof.focus_distance", 0.001, 1e6, "BA205");
    else if (d.focus && d.focus !== "auto") {
        const tp = (d.focus instanceof __Shape || d.focus?.__shapePart) ? d.focus.center : (typeof d.focus === "string" ? __targetBbox(d.focus).center : __toPt(d.focus));
        focus = Math.hypot(tp[0] - at[0], tp[1] - at[1], tp[2] - at[2]);
    }
    camData.dof = { use_dof: true, focus_distance: Math.max(0.001, focus), aperture_fstop: fstop };
}

function __shapeCamera(opts = {}) {
    const at = __toPt(opts.at ?? [2, -3, 1.8]);
    const lp = opts.look !== undefined
        ? ((opts.look instanceof __Shape || opts.look?.__shapePart) ? opts.look.center : __toPt(opts.look))
        : [0, 0, 0];
    const rotation = __aimRot(at, lp);
    const lens = opts.lens ?? (18 / Math.tan(__numRange(opts.fov ?? 36, "fov", 5, 160, "BA205") * Math.PI / 360));
    const name = opts.name ?? "Studio Camera";
    if (!opts.name) for (const item of state.objects.filter(o => o.studioView)) remove(item);
    else { const ex = state.objects.find(o => o.name === name); if (ex) remove(ex); }
    const cam = addSpecial("CAMERA", { name, location: at, rotation, lens });
    if (opts.active !== false) state.scene.camera = cam.object;
    if (!opts.name) find(state.objects, cam.object).studioView = true;
    const cData = find(state.cameras, find(state.objects, cam.object).data);
    __applyDof(cData, opts.dof, at, Math.hypot(lp[0] - at[0], lp[1] - at[1], lp[2] - at[2]));
    __shapeView = null;
    changed();
    return cam.object;
}

function __shapeFinish() {
    if (state.shapePhysics && Object.values(state.shapePhysics).some(e => !e.solved && (e.kind === "cloth" || e.kind === "rigid"))) {
        __solvePhysics();
    }
    if (!__shapeRig && !__shapeView) return;
    if (__shapeTargetRes) {
        state.scene.render.resolution_x = __shapeTargetRes[0];
        state.scene.render.resolution_y = __shapeTargetRes[1];
    }
    __flush();
    const all = __call("shape", { kind: "bounds" }) ?? __shapeView?.box ?? (__shapeRig ? { min: [-0.5, -0.5, 0], max: [0.5, 0.5, 1] } : null);
    if (!all) throw __shapeErr("BA204", "cannot frame an empty scene", undefined, "commit at least one part with .put(\"Name\") before calling frame()");
    const mid = [(all.min[0] + all.max[0]) / 2, (all.min[1] + all.max[1]) / 2, (all.min[2] + all.max[2]) / 2];
    const size = Math.max(all.max[0] - all.min[0], all.max[1] - all.min[1], all.max[2] - all.min[2], 0.01);

    if (__shapeRig) {
        const { preset, opts } = __shapeRig;
        const isClay = preset === "clay";
        const dark = preset === "dramatic" || preset === "dark";
        const warm = preset === "warm" || preset === "daylight";
        const fillRatio = opts.fillRatio ?? (dark ? 0.14 : isClay ? 0.28 : 0.42);
        if (isClay) {
            const clayMatName = __shapeCompileMat(__shapeMat("clay", opts.color ? { color: opts.color } : {}));
            for (const o of state.objects) {
                if (o.type === "MESH" && !o.studioRig && !o.isDecal && o.linked !== false) {
                    if (!o.material || opts.override === true) o.material = clayMatName;
                }
            }
        }
        for (const item of state.objects.filter(o => o.studioRig && !o.isRuler)) remove(item);
        if (opts.floor !== false) {
            const floor = mesh.cube({ name: "Studio Ground", size: 1, scale: [size * 80, size * 80, size * 0.01], location: [mid[0], mid[1], all.min[2] - size * 0.00505] });
            const fRec = find(state.objects, floor.object);
            fRec.studioRig = true;
            const fHex = typeof opts.floor === "string" ? opts.floor : (dark ? "#1e2026" : isClay ? "#262930" : warm ? "#d6cec2" : "#cfd3d8");
            fRec.material = opts.floor && opts.floor.__shapeMat
                ? __shapeCompileMat(opts.floor)
                : __shapeCompileMat(__shapeMat("matte_plastic", { color: fHex, roughness: (dark || isClay) ? 0.62 : 0.72, bump: 0 }));
        }
        const area = (name, dx, dy, dz, power, width, hex) => {
            const loc = [mid[0] + dx * size, mid[1] + dy * size, mid[2] + dz * size];
            const rot = __aimRot(loc, mid);
            const l = addSpecial("LIGHT", { name, type: "AREA", location: loc, rotation: rot, color: __parseColor(hex), energy: power * size * size, size: width * size });
            const lRec = find(state.objects, l.object);
            lRec.studioRig = true;
            lRec.hide_camera = true;
        };
        // High-contrast 3-point softboxes positioned above the camera cone for crisp speculars without visible cards.
        const keyP = dark ? 220 : warm ? 240 : isClay ? 225 : 210;
        area("Key", isClay ? -1.55 : -1.4, isClay ? -1.35 : -1.5, 2.2, keyP, dark ? 0.85 : isClay ? 1.15 : 1.65, warm ? "#ffebd2" : "#fff3e4");
        area("Fill", 1.8, -0.8, 1.5, keyP * fillRatio, 2.0, isClay ? "#c6dbf7" : "#d0e2ff");
        area("Rim", 0.4, 1.7, 2.3, dark ? 260 : isClay ? 245 : 170, 1.4, "#fff7ec");
        if (opts.world !== false && !__shapeWorldSet) {
            // Soft studio cyclorama gradient gives smooth horizon roll-off and crisp reflections on chrome.
            __shapeWorld(dark
                ? { top: "#10141c", horizon: "#242b38", bottom: "#0a0c10", strength: 0.45 }
                : isClay
                    ? { top: "#272b34", horizon: "#383e4a", bottom: "#181b21", strength: 0.42 }
                    : warm
                        ? { top: "#6f7d8c", horizon: "#cfc4b4", bottom: "#9b9184", strength: 0.40 }
                        : { top: "#5c6573", horizon: "#c4c8ce", bottom: "#9499a2", strength: 0.44 });
            __shapeWorldSet = false;
        }
        state.scene.view_settings.view_transform = "AgX";
        state.scene.view_settings.exposure = opts.exposure !== undefined ? opts.exposure : (warm ? -0.25 : 0);
        if (!__shapeView && !state.scene.camera) __shapeFrame("all");
        __shapeRig = null;
        changed();
    }
    if (__shapeView) {
        const { box, azimuth, elevation, fov, fill, offset, dof, exclude } = __shapeView;
        for (const item of state.objects.filter(o => o.isRuler)) remove(item);
        let b = box ?? all;
        if (!box && Array.isArray(exclude) && exclude.length) {
            const keep = state.objects
                .filter(o => o.type === "MESH" && !o.studioRig && !o.isDecal && o.linked !== false && !exclude.includes(o.name))
                .map(o => o.name);
            if (keep.length) b = __doc.bounds(keep) ?? all;
        }
        if (state.shapeRulers) {
            const azN = ((azimuth % 360) + 360) % 360;
            let rView = null;
            if (elevation >= 75) rView = "top";
            else if (Math.abs(elevation) <= 18) {
                if (azN <= 15 || azN >= 345) rView = "front";
                else if (Math.abs(azN - 90) <= 15) rView = "side";
                else if (Math.abs(azN - 180) <= 15) rView = "back";
                else if (Math.abs(azN - 270) <= 15) rView = "left";
            }
            if (rView) {
                const { axMat, grMat } = __compileRulerMats();
                const built = __call("shape", { kind: "ortho_rulers", opts: { min: b.min, max: b.max, view: rView } });
                const rAx = __call("shape", { kind: "commit", id: built.axes, name: "__StudioRulerAxes", replace: true });
                let recAx = state.objects.find(o => o.name === "__StudioRulerAxes") || registerMesh(rAx.object);
                recAx.studioRig = true; recAx.isRuler = true; recAx.smooth = false; recAx.material = axMat;
                const rGr = __call("shape", { kind: "commit", id: built.grid, name: "__StudioRulerGrid", replace: true });
                let recGr = state.objects.find(o => o.name === "__StudioRulerGrid") || registerMesh(rGr.object);
                recGr.studioRig = true; recGr.isRuler = true; recGr.smooth = false; recGr.material = grMat;
                const rb = __call("shape", { kind: "obj_bounds", name: "__StudioRulerAxes" });
                if (rb) {
                    b = {
                        min: [Math.min(b.min[0], rb.min[0]), Math.min(b.min[1], rb.min[1]), Math.min(b.min[2], rb.min[2])],
                        max: [Math.max(b.max[0], rb.max[0]), Math.max(b.max[1], rb.max[1]), Math.max(b.max[2], rb.max[2])],
                    };
                }
            }
        }
        const c = [(b.min[0] + b.max[0]) / 2 + offset[0], (b.min[1] + b.max[1]) / 2 + offset[1], (b.min[2] + b.max[2]) / 2 + offset[2]];
        const yaw = azimuth * Math.PI / 180, pitch = elevation * Math.PI / 180;
        const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
        const dir = [sy * cp, -cy * cp, sp], right = [cy, sy, 0], up = [-sy * sp, cy * sp, cp];
        const w = state.scene.render.resolution_x, r = state.scene.render.resolution_y;
        const slope = Math.tan(fov * Math.PI / 360);
        let dist = 0;
        for (let m = 0; m < 8; m++) {
            const p = [((m & 1) ? b.max[0] : b.min[0]) - c[0], ((m & 2) ? b.max[1] : b.min[1]) - c[1], ((m & 4) ? b.max[2] : b.min[2]) - c[2]];
            dist = Math.max(dist, __vDot(dir, p) + Math.max(Math.abs(__vDot(right, p)) * Math.max(1, r / w), Math.abs(__vDot(up, p)) * Math.max(1, w / r)) / (slope * fill));
        }
        const loc = __vAdd(c, __vMul(dir, dist));
        for (const item of state.objects.filter(o => o.studioView)) remove(item);
        const cam = addSpecial("CAMERA", { name: "Studio Camera", location: loc, rotation: [Math.PI / 2 - pitch, 0, yaw], lens: 18 / slope });
        state.scene.camera = cam.object;
        find(state.objects, cam.object).studioView = true;
        const data = find(state.cameras, find(state.objects, cam.object).data);
        data.clip_start = Math.max(1e-4, dist * 0.0005);
        data.clip_end = dist * 100;
        __applyDof(data, dof, loc, dist);
        if (!__shapeView.deferred) __shapeView = null;
        changed();
    }
}

// Groups (world-pose-preserving pivot capture + active delta), Instancing, Animation, Physics, Surgical doc.*
function __ensureGroups() { if (!state.shapeGroups) state.shapeGroups = {}; return state.shapeGroups; }

function __shapeGroup(name, children, opts = {}) {
    const groups = __ensureGroups();
    if (groups[name] && !opts.replace)
        throw __shapeErr("BA201", `group '${name}' already exists`, `group("${name}", ...)`, "pass { replace: true } or call doc.ungroup(name)");
    const names = children.map(c => typeof c === "string" ? c : c.name);
    for (const cn of names) if (!state.objects.some(o => o.name === cn))
        throw __shapeUnknown("BA202", "part", cn, state.objects.filter(o => o.type === "MESH" && !o.studioRig).map(o => o.name));
    const bb = __doc.bounds(names);
    const pivot = opts.pivot === "bottom" ? [bb.center[0], bb.center[1], bb.min[2]]
        : (opts.pivot === "center" || opts.pivot === undefined) ? bb.center
        : __toPt(opts.pivot);
    groups[name] = { name, children: names, pivot, rot: [0, 0, 0], at: [0, 0, 0] };
    changed();
    if (opts.rot || opts.at) __applyGroupDelta(name, opts.at ?? [0, 0, 0], opts.rot ?? [0, 0, 0]);
    return { __shapeGroup: true, name, pivot, children: names, key: (f, pose, ko) => __key(name, f, pose, ko) };
}

function __applyGroupDelta(name, at, rot) {
    const g = __ensureGroups()[name];
    if (!g) throw __shapeErr("BA202", `group '${name}' not found`);
    const drot = [rot[0] - g.rot[0], rot[1] - g.rot[1], rot[2] - g.rot[2]];
    const dat = [at[0] - g.at[0], at[1] - g.at[1], at[2] - g.at[2]];
    for (const cn of g.children) {
        const sh = __doc.toShape(cn);
        let next = sh;
        if (drot[0] || drot[1] || drot[2]) next = next.rot(drot[0], drot[1], drot[2], g.pivot);
        if (dat[0] || dat[1] || dat[2]) next = next.move(dat[0], dat[1], dat[2]);
        const r = state.objects.find(o => o.name === cn);
        __call("shape", { kind: "commit", id: next.id, name: cn, replace: true });
        if (r) { r.location = [0, 0, 0]; r.rotation = [0, 0, 0]; delete r.rotation_euler; r.scale = [1, 1, 1]; }
    }
    g.rot = rot.slice();
    g.at = at.slice();
    changed();
}

function __shapeInst(shapeOrName, transforms, opts = {}) {
    const base = shapeOrName instanceof __Shape ? shapeOrName : __doc.toShape(typeof shapeOrName === "string" ? shapeOrName : shapeOrName.name);
    const prefix = opts.prefix ?? "Inst";
    const out = [];
    for (let i = 0; i < transforms.length; i++) {
        const tr = transforms[i];
        let cur = base;
        if (Array.isArray(tr)) cur = cur.move(tr[0], tr[1], tr[2]);
        else {
            if (tr.scale !== undefined) cur = Array.isArray(tr.scale) ? cur.scale(...tr.scale) : cur.scale(tr.scale);
            if (tr.rot) cur = cur.rot(...tr.rot);
            if (tr.at) { const p = __toPt(tr.at); cur = cur.move(p[0], p[1], p[2]); }
            if (tr.mat) cur = cur.mat(tr.mat);
        }
        if (opts.mat && !tr.mat) cur = cur.mat(opts.mat);
        out.push(cur.set(`${prefix}_${i}`));
    }
    return out;
}

function __timeline(opts = {}) {
    if (opts.fps !== undefined) state.scene.render.fps = opts.fps;
    if (opts.start !== undefined) state.scene.frame_start = opts.start;
    if (opts.end !== undefined) state.scene.frame_end = opts.end;
    if (opts.frame !== undefined) state.scene.frame_current = opts.frame;
    changed();
}

function __key(target, frame, pose = {}, opts = {}) {
    const tName = target === "camera" ? (state.scene.camera || "Studio Camera") : (typeof target === "string" ? target : target.name);
    const groups = __ensureGroups();
    const interp = opts.ease === "linear" ? "LINEAR" : opts.ease === "step" ? "CONSTANT" : "BEZIER";
    const setCurve = (owner, path, idx, val) => {
        let c = state.curves.find(x => x.owner === owner && x.path === path && x.index === idx);
        if (!c) { c = { owner, kind: "OBJECT", path, index: idx, keys: [] }; state.curves.push(c); }
        c.keys = c.keys.filter(k => k.frame !== frame);
        c.keys.push({ frame, value: val, interpolation: interp });
        c.keys.sort((a, b) => a.frame - b.frame);
    };
    if (groups[tName]) {
        const g = groups[tName];
        if (pose.rot) {
            const rel = [pose.rot[0] - g.rot[0], pose.rot[1] - g.rot[1], pose.rot[2] - g.rot[2]];
            const rad = rel.map(v => v * Math.PI / 180);
            const cur = __rotPtXYZ([0, 0, 0], rel[0], rel[1], rel[2], g.pivot);
            for (const cn of g.children) {
                for (let i = 0; i < 3; i++) {
                    setCurve(cn, "rotation_euler", i, rad[i]);
                    setCurve(cn, "location", i, cur[i] + (pose.at ? pose.at[i] - g.at[i] : 0));
                }
            }
        } else if (pose.at) {
            for (const cn of g.children) for (let i = 0; i < 3; i++) setCurve(cn, "location", i, pose.at[i] - g.at[i]);
        }
        changed();
        return;
    }
    if (target && target.__shapeRig || (state.armatures && state.armatures.some(a => a.name === tName))) {
        const arm = (state.armatures ?? []).find(a => a.name === tName);
        if (!arm) throw __shapeUnknown("BA202", "rig", tName, (state.armatures ?? []).map(a => a.name));
        const boneNames = arm.bones.map(b => b.name);
        for (const [bn, bp] of Object.entries(pose || {})) {
            if (!boneNames.includes(bn)) throw __shapeUnknown("BA202", "bone", bn, boneNames);
            const q = JSON.stringify(bn);
            if (bp.rot) { const r = bp.rot.map(v => v * Math.PI / 180); for (let i = 0; i < 3; i++) setCurve(tName, `pose.bones[${q}].rotation_euler`, i, r[i]); }
            if (bp.loc || bp.at) { const p = __toPt(bp.loc ?? bp.at); for (let i = 0; i < 3; i++) setCurve(tName, `pose.bones[${q}].location`, i, p[i]); }
            if (bp.scale) { const s = Array.isArray(bp.scale) ? bp.scale : [bp.scale, bp.scale, bp.scale]; for (let i = 0; i < 3; i++) setCurve(tName, `pose.bones[${q}].scale`, i, s[i]); }
        }
        if (state.scene.frame_end < frame) state.scene.frame_end = frame;
        changed();
        return;
    }
    const obj = state.objects.find(o => o.name === tName);
    if (!obj) throw __shapeUnknown("BA202", "target", tName, state.objects.map(o => o.name));
    if (pose.at) { const p = __toPt(pose.at); for (let i = 0; i < 3; i++) setCurve(tName, "location", i, p[i]); }
    if (pose.rot) { const r = pose.rot.map(v => v * Math.PI / 180); for (let i = 0; i < 3; i++) setCurve(tName, "rotation_euler", i, r[i]); }
    if (pose.scale) { const s = Array.isArray(pose.scale) ? pose.scale : [pose.scale, pose.scale, pose.scale]; for (let i = 0; i < 3; i++) setCurve(tName, "scale", i, s[i]); }
    changed();
}

function __turntable(frames = 24, opts = {}) {
    __shapeFinish();
    __shapeView = null;
    __flush();
    const fps = opts.fps ?? 24, azimuth = opts.azimuth ?? 32, elevation = opts.elevation ?? 18;
    const fov = opts.fov ?? 36, fill = opts.fill ?? 0.82, turns = opts.turns ?? 1, loop = opts.loop !== false;
    __timeline({ fps, start: 1, end: frames, frame: 1 });
    const all = opts.target && opts.target !== "all" ? __targetBbox(opts.target) : __call("shape", { kind: "bounds" });
    if (!all) throw __shapeErr("BA204", "turntable() requires at least one committed part");
    const c = [(all.min[0] + all.max[0]) / 2, (all.min[1] + all.max[1]) / 2, (all.min[2] + all.max[2]) / 2];
    const r = Math.hypot(all.max[0] - all.min[0], all.max[1] - all.min[1], all.max[2] - all.min[2]) * 0.5;
    const dist = r / (Math.tan(fov * Math.PI / 360) * fill) * 1.15;
    const pitch = elevation * Math.PI / 180;
    for (let f = 1; f <= frames; f++) {
        const denom = loop ? frames : Math.max(1, frames - 1);
        const yaw = (azimuth + (360 * turns * (f - 1)) / denom) * Math.PI / 180;
        const loc = [c[0] + dist * Math.sin(yaw) * Math.cos(pitch), c[1] - dist * Math.cos(yaw) * Math.cos(pitch), c[2] + dist * Math.sin(pitch)];
        const rotDeg = [(Math.PI / 2 - pitch) * 180 / Math.PI, 0, yaw * 180 / Math.PI];
        if (f === 1 && !state.scene.camera) __shapeCamera({ at: loc, look: c, fov });
        __key("camera", f, { at: loc, rot: rotDeg }, { ease: "linear" });
    }
}

function __cloth(target, opts = {}) {
    __flush();
    const name = typeof target === "string" ? target : (target?.name ?? opts.target ?? opts.object);
    const o = { ...(typeof target === "object" && !target?.__shapePart && !(target instanceof __Shape) ? target : opts), target: name };
    if (Array.isArray(o.colliders)) o.colliders = o.colliders.map(c => typeof c === "string" ? c : c.name);
    const res = __call("shape", { kind: "cloth", opts: o });
    const rec = state.objects.find(x => x.name === name);
    if (rec) { rec.location = [0, 0, 0]; rec.rotation = [0, 0, 0]; delete rec.rotation_euler; rec.scale = [1, 1, 1]; rec.smooth = true; rec.isCloth = true; changed(); }
    return res;
}

function __fluid(opts = {}) {
    __flush();
    const o = { ...opts };
    if (Array.isArray(o.colliders)) o.colliders = o.colliders.map(c => typeof c === "string" ? c : c.name);
    const res = __call("shape", { kind: "fluid", opts: o });
    const name = res.object;
    let rec = state.objects.find(x => x.name === name);
    if (!rec) rec = registerMesh(name);
    rec.shape = true;
    rec.smooth = true;
    rec.angle = 60 * Math.PI / 180;
    rec.material = __shapeCompileMat(__shapeMat(o.mat ?? "water"));
    changed();
    return res;
}

function __rigid(bodies, opts = {}) {
    __flush();
    const list = (Array.isArray(bodies) ? bodies : (opts.bodies ?? [])).map(b =>
        typeof b === "string" ? { name: b } : (b?.__shapePart ? { name: b.name } : { ...b, name: typeof b.name === "string" ? b.name : b.name?.name })
    );
    const res = __call("shape", { kind: "rigid", opts: { ...opts, bodies: list } });
    if (opts.apply !== false) {
        for (const b of list) {
            const rec = state.objects.find(x => x.name === b.name);
            if (rec) { rec.location = [0, 0, 0]; rec.rotation = [0, 0, 0]; delete rec.rotation_euler; rec.scale = [1, 1, 1]; }
        }
        changed();
    }
    return res;
}

function __physics(target, opts = {}) {
    const kind = opts.kind;
    if (!["rigid", "cloth", "fluid", "collider"].includes(kind))
        throw __shapeUnknown("BA301", "physics kind", String(kind), ["rigid", "cloth", "fluid", "collider"]);
    const name = typeof target === "string" ? target : target.name;
    const r = state.objects.find(o => o.name === name);
    if (!r) throw __shapeUnknown("BA202", "part", name, state.objects.map(o => o.name));
    if (!state.shapePhysics) state.shapePhysics = {};
    state.shapePhysics[name] = { ...opts, target: name, solved: false };
    changed();
    if (kind === "cloth" && opts.solve !== false && opts.frames) {
        state.shapePhysics[name].solved = true;
        return __cloth(name, opts);
    }
}

function __solvePhysics(opts = {}) {
    const entries = Object.values(state.shapePhysics ?? {}).filter(e => !e.solved);
    if (!entries.length) return [];
    const results = [];
    const colliders = Object.values(state.shapePhysics ?? {}).filter(e => e.kind === "collider").map(e => e.target);
    const rigids = [];
    for (const e of entries) {
        if (e.kind === "cloth") {
            e.solved = true;
            results.push(__cloth(e.target, { ...e, ...(colliders.length && !e.colliders ? { colliders } : {}), ...opts }));
        } else if (e.kind === "rigid") {
            e.solved = true;
            rigids.push({ name: e.target, ...e });
        }
    }
    if (rigids.length) results.push(__rigid(rigids, opts));
    return results;
}

function __rgbToHex(c) {
    const to = v => Math.round(__clamp(v, 0, 1) * 255).toString(16).padStart(2, "0");
    return "#" + to(c[0]) + to(c[1]) + to(c[2]);
}

function __import(path, opts = {}) {
    __flush();
    const res = __call("shape", { kind: "import", opts: { ...opts, path: String(path) } });
    const names = [];
    for (const item of res.parts) {
        let rec = state.objects.find(x => x.name === item.name);
        if (!rec) rec = registerMesh(item.name);
        rec.shape = true;
        if (!opts.keepStudioGround && /^Studio Ground(\.\d+)?$/.test(item.name)) rec.studioRig = true;
        rec.smooth = opts.smooth !== false;
        rec.angle = (opts.smoothAngle ?? 35) * Math.PI / 180;
        rec.location = [0, 0, 0]; rec.rotation = [0, 0, 0]; delete rec.rotation_euler; rec.scale = [1, 1, 1];
        const m = item.mat;
        if (m) {
            const spec = {
                color: __rgbToHex(m.base_color),
                metallic: __clamp(m.metallic ?? 0, 0, 1),
                roughness: __clamp(m.roughness ?? 0.5, 0.02, 1),
            };
            if ((m.transmission ?? 0) > 0.01) spec.transmission = __clamp(m.transmission, 0, 1);
            if ((m.emission_strength ?? 0) > 0.01) spec.emission = { color: __rgbToHex(m.emission ?? [1, 1, 1]), strength: m.emission_strength };
            rec.material = __shapeCompileMat(__shapeMat("matte_plastic", spec));
        }
        names.push(item.name);
    }
    changed();
    return { ...res, names };
}

function __compare(a, b) {
    __flush();
    return __call("shape", { kind: "compare", opts: { a: typeof a === "string" ? a : a.name, b: typeof b === "string" ? b : b.name } });
}

const __doc = {
    list(prefix = "") {
        return state.objects
            .filter(o => o.type === "MESH" && !o.studioRig && !o.isDecal && o.name.startsWith(prefix))
            .map(o => ({ name: o.name, kind: "part", mat: o.material, visible: o.linked !== false, bbox: __call("shape", { kind: "obj_bounds", name: o.name }) }));
    },
    has: name => state.objects.some(o => o.name === name) || !!__ensureGroups()[name],
    import: __import,
    skin: (part, rigObj, mode = "auto", opts = {}) => __skinPart(typeof part === "string" ? part : part.name, rigObj, mode, opts),
    get(name) {
        if (!state.objects.some(o => o.name === name)) {
            const names = state.objects.filter(o => o.type === "MESH" && !o.studioRig && !o.isDecal).map(o => o.name);
            throw __shapeUnknown("BA202", "part", name, names, h => `doc.get("${h}")`);
        }
        return __makePart(name);
    },
    update(name, patch = {}) {
        const groups = __ensureGroups();
        if (groups[name]) {
            const g = groups[name];
            const at = patch.at ?? (patch.move ? __vAdd(g.at, patch.move) : g.at);
            const rot = patch.rot ?? (patch.rotBy ? __vAdd(g.rot, patch.rotBy) : g.rot);
            __applyGroupDelta(name, at, rot);
            return groups[name];
        }
        const r = state.objects.find(o => o.name === name);
        if (!r) {
            const names = state.objects.filter(o => o.type === "MESH" && !o.studioRig && !o.isDecal).map(o => o.name);
            throw __shapeUnknown("BA202", "part", name, names, h => `doc.update("${h}", ${JSON.stringify(patch)})`);
        }
        if (patch.mat !== undefined) r.material = __shapeCompileMat(__shapeMat(patch.mat));
        if (patch.visible !== undefined) r.linked = !!patch.visible;
        if (patch.at || patch.move || patch.rot || patch.rotBy || patch.scale) {
            let sh = __doc.toShape(name);
            const pivot = patch.pivot ? __toPt(patch.pivot) : sh.center;
            if (patch.scale !== undefined) sh = Array.isArray(patch.scale) ? sh.scale(...patch.scale) : sh.scale(patch.scale);
            if (patch.rot) sh = sh.rot(...patch.rot, pivot);
            if (patch.rotBy) sh = sh.rot(...patch.rotBy, pivot);
            if (patch.at) { const d = __vSub(__toPt(patch.at), sh.center); sh = sh.move(d[0], d[1], d[2]); }
            if (patch.move) sh = sh.move(...patch.move);
            __call("shape", { kind: "commit", id: sh.id, name, replace: true });
            r.location = [0, 0, 0]; r.rotation = [0, 0, 0]; delete r.rotation_euler; r.scale = [1, 1, 1];
        }
        changed();
        return __makePart(name);
    },
    replace(name, newShape) {
        if (!__doc.has(name)) throw __shapeErr("BA202", `part '${name}' not found`);
        return newShape.put(name, { replace: true });
    },
    toShape(name) {
        __flush();
        const id = __call("shape", { kind: "from_object", name });
        const r = state.objects.find(o => o.name === name);
        return new __Shape(id, null, r?.smooth === false ? null : 35, r?.shapeAnchors ?? {});
    },
    cut(name, cutter) { return __doc.replace(name, __doc.toShape(name).cut(cutter)); },
    add(name, other) { return __doc.replace(name, __doc.toShape(name).add(other)); },
    remove(name) {
        const groups = __ensureGroups();
        if (groups[name]) { delete groups[name]; changed(); return true; }
        const r = state.objects.find(o => o.name === name);
        if (!r) return false;
        remove(r);
        return true;
    },
    rename(oldName, newName) {
        const r = state.objects.find(o => o.name === oldName);
        if (!r) throw __shapeErr("BA202", `part '${oldName}' not found`);
        if (state.objects.some(o => o.name === newName)) throw __shapeErr("BA201", `part '${newName}' already exists`);
        const sh = __doc.toShape(oldName);
        const matName = r.material;
        remove(r);
        const res = __call("shape", { kind: "commit", id: sh.id, name: newName, replace: false });
        const nr = registerMesh(res.object);
        nr.material = matName; nr.shape = true;
        return __makePart(newName);
    },
    ungroup(name) { const g = __ensureGroups(); if (!g[name]) return false; delete g[name]; changed(); return true; },
    clearKeys(target) {
        if (!target) { state.curves = []; changed(); return; }
        const n = typeof target === "string" ? target : target.name;
        state.curves = state.curves.filter(c => c.owner !== n);
        changed();
    },
    clear() {
        const res = call("session.reset", {});
        state = initial(); wrappers.clear(); dirty = false; __shapeReset();
        return res;
    },
    bounds(names) {
        __flush();
        if (typeof names === "string") names = [names];
        if (!names || !names.length) return __call("shape", { kind: "bounds" });
        let box = null;
        for (const n of names) {
            const b = __call("shape", { kind: "obj_bounds", name: n });
            if (!box) box = { min: b.min.slice(), max: b.max.slice() };
            else for (let i = 0; i < 3; i++) { box.min[i] = Math.min(box.min[i], b.min[i]); box.max[i] = Math.max(box.max[i], b.max[i]); }
        }
        return { ...box, size: __vSub(box.max, box.min), center: __vMul(__vAdd(box.min, box.max), 0.5) };
    },
    info() {
        return {
            engine: "ba-core",
            parts: state.objects.filter(o => o.type === "MESH" && !o.studioRig && !o.isDecal && o.linked !== false).length,
            groups: Object.keys(__ensureGroups()).length,
            lights: state.objects.filter(o => o.type === "LIGHT" && o.linked !== false).length,
            cameras: state.objects.filter(o => o.type === "CAMERA" && o.linked !== false).length,
            materials: state.materials.length,
            fps: state.scene.render.fps,
            frames: [state.scene.frame_start, state.scene.frame_end],
            camera: state.scene.camera,
        };
    },
};

const __qa = (opts = {}) => { __flush(); return __call("shape", { kind: "qa", opts }); };
const __clearance = (a, b) => { __flush(); return __call("shape", { kind: "exact_clearance", a: typeof a === "string" ? a : a.name, b: typeof b === "string" ? b : b.name }); };

// --- Declarative Cycles Shader Graph Builder (`mat.graph(fn, opts)` & `world.graph(fn, opts)`) ---
function __isSocket(v) { return !!(v && typeof v === "object" && v.__sock); }
function __toGraphVal(v, isColor = false) {
    if (typeof v === "string" && (isColor || v.startsWith("#"))) {
        const c = __parseColor(v, "color");
        return [c[0], c[1], c[2], 1];
    }
    if (v && typeof v === "object" && v.__linear) return [v.r, v.g, v.b, 1];
    if (Array.isArray(v) && isColor && v.length === 3) return [v[0], v[1], v[2], 1];
    return v;
}
function __makeGraphBuilder(tree) {
    const add = (catKey, props = {}) => {
        const def = catalog[catKey];
        if (!def) throw __shapeErr("BA104", `unknown shader node '${catKey}'`);
        const [nname, inputs, outputs, defProps] = def;
        const node = {
            id: tree.next++, name: nname, type: "ShaderNode" + catKey,
            props: { location: [tree.next * 180 - 600, 0], label: "", ...(defProps || {}), ...props },
            inputs: inputs.map(v => {
                const [iname, initial] = typeof v === "string" ? [v] : v;
                return initial === undefined ? { name: iname } : { name: iname, value: Array.isArray(initial) ? initial.slice() : initial };
            }),
            outputs: outputs.map(oname => ({ name: oname })),
        };
        tree.nodes.push(node);
        return node;
    };
    const wire = (src, dst, idx) => {
        const s = __isSocket(src) ? src : (src && src.__node ? src.__default : null);
        if (!s) return false;
        const inp = dst.inputs[idx];
        tree.links.push({ from: s.node.id, to: dst.id, out: s.name, out_index: s.index, input: inp.name, input_index: idx });
        return true;
    };
    const setAt = (dst, idx, val, isColor = false) => {
        if (val === undefined) return;
        if (idx < 0 || idx >= dst.inputs.length) return;
        if (wire(val, dst, idx)) return;
        dst.inputs[idx].value = __toGraphVal(val, isColor);
    };
    const findIdx = (dst, name) => {
        const norm = s => String(s).toLowerCase().replace(/[^a-z0-9]/g, "");
        const target = norm(name);
        return dst.inputs.findIndex(i => norm(i.name) === target);
    };
    const isColorSock = name => /color|mortar|tint/i.test(name);
    const applyOpts = (dst, opts, aliases = {}, propKeys = []) => {
        if (!opts || typeof opts !== "object" || __isSocket(opts) || opts.__node) return;
        const validInputs = dst.inputs.map(i => i.name).concat(Object.keys(aliases)).concat(propKeys);
        for (const [k, v] of Object.entries(opts)) {
            if (v === undefined) continue;
            if (propKeys.includes(k)) { dst.props[k] = v; continue; }
            const mapped = aliases[k];
            if (typeof mapped === "number") { setAt(dst, mapped, v, isColorSock(dst.inputs[mapped]?.name || "")); continue; }
            const sname = mapped ?? k;
            const idx = findIdx(dst, sname);
            if (idx >= 0) { setAt(dst, idx, v, isColorSock(dst.inputs[idx].name)); continue; }
            if (Object.hasOwn(dst.props, k)) { dst.props[k] = v; continue; }
            throw __shapeUnknown("BA103", `${dst.name} socket`, k, validInputs);
        }
    };
    const wrap = (node, defOut = 0) => {
        const socks = node.outputs.map((o, i) => Object.freeze({ __sock: true, node, name: o.name, index: i }));
        const norm = s => String(s).toLowerCase().replace(/[^a-z0-9]/g, "");
        const base = { __node: true, node, __default: socks[defOut] || socks[0], out: (name) => {
            const i = node.outputs.findIndex(o => norm(o.name) === norm(name));
            if (i < 0) throw __shapeUnknown("BA103", `${node.name} output`, name, node.outputs.map(o => o.name));
            return socks[i];
        }};
        for (let i = 0; i < node.outputs.length; i++) {
            const o = node.outputs[i].name;
            const camel = o.replace(/[^a-zA-Z0-9]+(.)/g, (_, c) => c.toUpperCase()).replace(/^([A-Z]+)(?=[A-Z][a-z]|$)/, m => m.toLowerCase()).replace(/^[A-Z]/, c => c.toLowerCase());
            base[camel] = socks[i];
            base[o] = socks[i];
            base[norm(o)] = socks[i];
        }
        return Object.freeze(base);
    };
    const simple = (cat, aliases = {}, propKeys = [], defOut = 0) => (opts = {}) => {
        const nd = add(cat);
        applyOpts(nd, opts, aliases, propKeys);
        return wrap(nd, defOut);
    };
    const raw = {
        principled: simple("BsdfPrincipled", { color: "Base Color", coat: "Coat Weight", coatRough: "Coat Roughness", transmission: "Transmission Weight", sss: "Subsurface Weight", sssScale: "Subsurface Scale", sheen: "Sheen Weight", aniso: "Anisotropic", anisoRot: "Anisotropic Rotation", thinFilm: "Thin Film Thickness", thinFilmIor: "Thin Film IOR", emission: "Emission Color", emissionStrength: "Emission Strength" }),
        diffuse: simple("BsdfDiffuse"),
        glossy: simple("BsdfGlossy", {}, ["distribution"]),
        glass: simple("BsdfGlass", { ior: "IOR", thinFilm: "Thin Film Thickness", thinFilmIor: "Thin Film IOR" }, ["distribution"]),
        refraction: simple("BsdfRefraction", { ior: "IOR" }, ["distribution"]),
        transparent: (optsOrCol = {}) => { const nd = add("BsdfTransparent"); if (typeof optsOrCol === "string" || Array.isArray(optsOrCol) || __isSocket(optsOrCol) || optsOrCol?.__node) setAt(nd, 0, optsOrCol, true); else applyOpts(nd, optsOrCol); return wrap(nd); },
        translucent: simple("BsdfTranslucent"),
        anisotropic: simple("BsdfAnisotropic", { aniso: "Anisotropy" }, ["distribution"]),
        toon: simple("BsdfToon", {}, ["component"]),
        hair: simple("BsdfHair", {}, ["component"]),
        holdout: () => wrap(add("Holdout")),
        emission: (optsOrCol = {}, strength) => { const nd = add("Emission"); if (typeof optsOrCol === "string" || Array.isArray(optsOrCol) || __isSocket(optsOrCol) || optsOrCol?.__node) { setAt(nd, 0, optsOrCol, true); if (strength !== undefined) setAt(nd, 1, strength); } else applyOpts(nd, optsOrCol); return wrap(nd); },
        mixShader: (a, b, fac = 0.5) => { const nd = add("MixShader"); if (a && !__isSocket(a) && !a.__node && typeof a === "object") { setAt(nd, 0, a.fac ?? 0.5); setAt(nd, 1, a.a ?? a.shader1); setAt(nd, 2, a.b ?? a.shader2); } else { setAt(nd, 0, fac); setAt(nd, 1, a); setAt(nd, 2, b); } return wrap(nd); },
        addShader: (a, b) => { const nd = add("AddShader"); setAt(nd, 0, a); setAt(nd, 1, b); return wrap(nd); },
        volumePrincipled: simple("VolumePrincipled", { color: "Color", density: "Density", anisotropy: "Anisotropy", absorption: "Absorption Color", emission: "Emission Color", emissionStrength: "Emission Strength" }),
        volumeAbsorption: simple("VolumeAbsorption"),
        volumeScatter: simple("VolumeScatter", {}, ["phase"]),
        texCoord: () => wrap(add("TexCoord"), 3),
        mapping: simple("Mapping", { rot: "Rotation", loc: "Location" }, ["vector_type"]),
        geometry: () => wrap(add("NewGeometry")),
        objectInfo: () => wrap(add("ObjectInfo")),
        lightPath: () => wrap(add("LightPath")),
        layerWeight: (blend = 0.5) => { const nd = add("LayerWeight"); if (typeof blend === "object" && !__isSocket(blend) && !blend.__node) applyOpts(nd, blend); else setAt(nd, 0, blend); return wrap(nd, 1); },
        fresnel: (ior = 1.45) => { const nd = add("Fresnel"); if (typeof ior === "object" && !__isSocket(ior) && !ior.__node) applyOpts(nd, ior); else setAt(nd, 0, ior); return wrap(nd); },
        ambientOcclusion: simple("AmbientOcclusion", { dist: "Distance", onlyLocal: "only_local" }, ["samples", "inside", "only_local"], 1),
        ao: simple("AmbientOcclusion", { dist: "Distance", onlyLocal: "only_local" }, ["samples", "inside", "only_local"], 1),
        bevel: (optsOrR = {}) => { const nd = add("Bevel"); if (typeof optsOrR === "number" || __isSocket(optsOrR) || optsOrR?.__node) setAt(nd, 0, optsOrR); else applyOpts(nd, optsOrR, {}, ["samples"]); return wrap(nd); },
        cameraData: () => wrap(add("CameraData")),
        attribute: (name) => wrap(add("Attribute", { attribute_name: String(typeof name === "object" ? name.name : name) })),
        uvMap: (name = "UVMap") => wrap(add("UVMap", { uv_map: String(typeof name === "object" ? name.name : name) })),
        vertexColor: (name = "Color") => wrap(add("VertexColor", { layer_name: String(typeof name === "object" ? name.name : name) })),
        noise: simple("TexNoise", { dims: "noise_dimensions" }, ["noise_dimensions", "normalize", "noise_type"]),
        voronoi: simple("TexVoronoi", {}, ["voronoi_dimensions", "feature", "distance", "normalize"]),
        wave: simple("TexWave", {}, ["wave_type", "bands_direction", "rings_direction", "wave_profile"]),
        brick: simple("TexBrick", {}, ["offset", "offset_frequency", "squash", "squash_frequency"]),
        checker: simple("TexChecker"),
        gradient: simple("TexGradient", { type: "gradient_type" }, ["gradient_type"]),
        image: (path, opts = {}) => { const nd = add("TexImage", opts); nd.image = __shapeLoadImage(String(typeof path === "object" ? path.path : path)); if (opts.vector) setAt(nd, 0, opts.vector); return wrap(nd); },
        sky: (opts = {}) => {
            const elev = (opts.sunElevation ?? 15) * Math.PI / 180;
            const rot = (opts.sunRotation ?? 0) * Math.PI / 180;
            const nd = add("TexSky", {
                sky_type: String(opts.model ?? "NISHITA").toUpperCase(),
                sun_disc: opts.sunDisc ?? true, sun_elevation: elev, sun_rotation: rot,
                sun_direction: [Math.sin(rot) * Math.cos(elev), -Math.cos(rot) * Math.cos(elev), Math.sin(elev)],
                air_density: opts.air ?? 1, dust_density: opts.dust ?? 1.2, aerosol_density: opts.dust ?? 1.2, ozone_density: opts.ozone ?? 1.2,
                sun_intensity: opts.sunIntensity ?? 1, altitude: opts.altitude ?? 0,
            });
            return wrap(nd);
        },
        colorRamp: (fac, stops = [[0, "#000000"], [1, "#ffffff"]], opts = {}) => {
            const nd = add("ValToRGB");
            setAt(nd, 0, fac);
            nd.ramp = {
                interpolation: String(opts.interpolation ?? "LINEAR").toUpperCase(),
                color_mode: "RGB",
                elements: stops.map(s => {
                    const pos = Array.isArray(s) ? s[0] : s.pos;
                    const col = __toGraphVal(Array.isArray(s) ? s[1] : s.color, true);
                    return { position: pos, color: col };
                }),
            };
            return wrap(nd);
        },
        mix: (a, b, fac = 0.5, opts = {}) => {
            const nd = add("MixRGB", { blend_type: String(opts.blend ?? opts.mode ?? "MIX").toUpperCase(), use_clamp: !!opts.clamp });
            if (a && !__isSocket(a) && !a.__node && !Array.isArray(a) && typeof a === "object") {
                if (a.blend || a.mode) nd.props.blend_type = String(a.blend ?? a.mode).toUpperCase();
                if (a.clamp) nd.props.use_clamp = true;
                setAt(nd, 0, a.fac ?? 0.5); setAt(nd, 1, a.a ?? a.color1, true); setAt(nd, 2, a.b ?? a.color2, true);
            } else {
                setAt(nd, 0, fac); setAt(nd, 1, a, true); setAt(nd, 2, b, true);
            }
            return wrap(nd);
        },
        math: (op, a, b, c, opts = {}) => {
            const nd = add("Math", { operation: String(op).toUpperCase(), use_clamp: !!opts.clamp });
            setAt(nd, 0, a); if (b !== undefined) setAt(nd, 1, b); if (c !== undefined) setAt(nd, 2, c);
            return wrap(nd);
        },
        vectorMath: (op, a, b, scale) => {
            const map = { dot: "DOT_PRODUCT", cross: "CROSS_PRODUCT", sub: "SUBTRACT", mul: "MULTIPLY", div: "DIVIDE", norm: "NORMALIZE", len: "LENGTH", dist: "DISTANCE" };
            const normOp = map[String(op).toLowerCase()] ?? String(op).toUpperCase();
            const nd = add("VectorMath", { operation: normOp });
            setAt(nd, 0, a); if (b !== undefined) setAt(nd, 1, b); if (scale !== undefined) setAt(nd, 3, scale);
            return wrap(nd, (normOp === "DOT_PRODUCT" || normOp === "LENGTH" || normOp === "DISTANCE") ? 1 : 0);
        },
        mapRange: (val, opts = {}) => { const nd = add("MapRange"); setAt(nd, 0, val); applyOpts(nd, opts, { fromMin: "From Min", fromMax: "From Max", toMin: "To Min", toMax: "To Max" }, ["clamp", "interpolation_type"]); return wrap(nd); },
        clamp: (val, min = 0, max = 1) => { const nd = add("Clamp"); setAt(nd, 0, val); setAt(nd, 1, min); setAt(nd, 2, max); return wrap(nd); },
        separateXYZ: (v) => { const nd = add("SeparateXYZ"); setAt(nd, 0, v); return wrap(nd); },
        combineXYZ: (x = 0, y = 0, z = 0) => { const nd = add("CombineXYZ"); setAt(nd, 0, x); setAt(nd, 1, y); setAt(nd, 2, z); return wrap(nd); },
        separateColor: (c, mode = "RGB") => { const nd = add("SeparateColor", { mode: String(mode).toUpperCase() }); setAt(nd, 0, c, true); return wrap(nd); },
        combineColor: (r = 0, g = 0, b = 0, mode = "RGB") => { const nd = add("CombineColor", { mode: String(mode).toUpperCase() }); setAt(nd, 0, r); setAt(nd, 1, g); setAt(nd, 2, b); return wrap(nd); },
        hueSat: (color, opts = {}) => { const nd = add("HueSaturation"); setAt(nd, 4, color, true); applyOpts(nd, opts); return wrap(nd); },
        brightContrast: (color, bright = 0, contrast = 0) => { const nd = add("BrightContrast"); setAt(nd, 0, color, true); setAt(nd, 1, bright); setAt(nd, 2, contrast); return wrap(nd); },
        gamma: (color, g = 1) => { const nd = add("Gamma"); setAt(nd, 0, color, true); setAt(nd, 1, g); return wrap(nd); },
        invert: (color, fac = 1) => { const nd = add("Invert"); setAt(nd, 0, fac); setAt(nd, 1, color, true); return wrap(nd); },
        blackbody: (temp = 2700) => { const nd = add("Blackbody"); setAt(nd, 0, temp); return wrap(nd); },
        bump: (height, opts = {}) => { const nd = add("Bump"); if (height && !__isSocket(height) && !height.__node && typeof height === "object") applyOpts(nd, height); else { setAt(nd, 3, height); applyOpts(nd, opts); } return wrap(nd); },
        normalMap: (color, opts = {}) => { const nd = add("NormalMap"); setAt(nd, 1, color, true); applyOpts(nd, opts, {}, ["space", "uv_map"]); return wrap(nd); },
        displacement: (height, opts = {}) => { const nd = add("Displacement"); if (height && !__isSocket(height) && !height.__node && typeof height === "object") applyOpts(nd, height); else { setAt(nd, 0, height); applyOpts(nd, opts, {}, ["space"]); } return wrap(nd); },
        rgb: (col) => wrap(add("RGB", { default_value: __toGraphVal(col, true) })),
        value: (v) => wrap(add("Value", { default_value: Number(v) })),
        background: (col, strength = 1) => { const nd = add("Background"); setAt(nd, 0, col, true); setAt(nd, 1, strength); return wrap(nd); },
        preset: (name, overrides = {}) => {
            const sp = __shapeMat(name, overrides);
            const p = __SHAPE_PRESETS[sp.preset];
            return raw.principled({ color: sp.color ?? p[0], metallic: sp.metallic ?? p[1], roughness: sp.roughness ?? p[2], coat: sp.coat ?? p[3], coatRough: sp.coatRough ?? p[4], transmission: sp.transmission ?? p[5], ior: sp.ior ?? p[6] });
        },
        _add: add, _wire: wire,
    };
    const keys = Object.keys(raw).filter(k => !k.startsWith("_"));
    raw.node = (name, ...args) => {
        if (typeof raw[name] !== "function") throw __shapeUnknown("BA104", "shader node", String(name), keys);
        return raw[name](...args);
    };
    raw.nodes = Object.freeze(keys);
    return Object.freeze(raw);
}

__shapeMat.graph = function(fn, opts = {}) {
    if (typeof fn !== "function") throw __shapeErr("BA104", "mat.graph(fn) expects a builder function (n => ...)");
    const tree = { nodes: [], links: [], next: 1 };
    const n = __makeGraphBuilder(tree);
    const res = fn(n);
    const out = n._add("OutputMaterial");
    if (__isSocket(res) || res?.__node) {
        n._wire(res, out, 0);
    } else if (res && typeof res === "object") {
        if (res.surface) n._wire(res.surface, out, 0);
        if (res.volume) n._wire(res.volume, out, 1);
        if (res.displacement) n._wire(res.displacement, out, 2);
    } else {
        throw __shapeErr("BA104", "mat.graph(fn) must return a shader node or { surface, volume?, displacement? }");
    }
    const baseName = opts.name ?? "GraphMat";
    const name = unique(state.materials, baseName);
    const rec = { ...materialDefaults(), name, use_nodes: true, tree, diffuse_color: [0.8, 0.8, 0.8, 1] };
    if (opts.displacement) rec.displacement_method = String(opts.displacement).toLowerCase();
    state.materials.push(rec);
    changed();
    return Object.freeze({ __shapeMat: true, __graphName: name, name, preset: "matte_plastic", raw: {} });
};

__shapeWorld.graph = function(fn, opts = {}) {
    __shapeWorldSet = true;
    const tree = { nodes: [], links: [], next: 1 };
    const n = __makeGraphBuilder(tree);
    const res = fn(n);
    const out = n._add("OutputWorld");
    if (__isSocket(res) || res?.__node) n._wire(res, out, 0);
    else if (res && typeof res === "object") {
        if (res.surface) n._wire(res.surface, out, 0);
        if (res.volume) n._wire(res.volume, out, 1);
    }
    const name = opts.name ?? "ShapeWorld";
    let w = state.worlds.find(x => x.name === name);
    if (!w) { w = { name, use_nodes: true, color: [0.05, 0.05, 0.05, 1] }; state.worlds.push(w); }
    w.use_nodes = true;
    w.tree = tree;
    state.scene.world = name;
    state.scene.view_settings.view_transform = "AgX";
    if (opts.exposure !== undefined) state.scene.view_settings.exposure = opts.exposure;
    changed();
};

// --- Declarative Skeletal Rig, Skinning & Pose Builder (`rig(name, bones, opts)`) ---
function __ensureEmpty(name, loc) {
    let r = state.objects.find(o => o.name === name);
    if (!r) r = recordFor(name, "EMPTY", name, { location: loc, rotation: [0, 0, 0], scale: [1, 1, 1] });
    else r.location = loc.slice();
    r.hide_render = true;
    r.studioRig = true;
    changed();
    return r.name;
}

function __skinPart(partName, rigObj, mode = "auto", opts = {}) {
    __flush();
    const rigName = typeof rigObj === "string" ? rigObj : rigObj?.name;
    const arm = (state.armatures ?? []).find(a => a.name === rigName);
    if (!arm) throw __shapeUnknown("BA202", "rig", String(rigName), (state.armatures ?? []).map(a => a.name));
    const res = __call("shape", { kind: "skin", opts: { part: partName, bones: arm.bones, mode, ...opts } });
    if (!state.skins) state.skins = {};
    state.skins[partName] = { armature: rigName, groups: res.groups, weights: res.weights };
    const rec = state.objects.find(o => o.name === partName);
    if (rec) rec.skinnedTo = rigName;
    changed();
    return res;
}

function __shapeRigCreate(name, bonesSpec, opts = {}) {
    if (!name || typeof name !== "string") throw __shapeErr("BA201", "rig(name, bones) requires a string name");
    const rawList = [];
    if (Array.isArray(bonesSpec)) {
        for (const item of bonesSpec) {
            if (Array.isArray(item)) rawList.push({ name: item[0], head: item[1], tail: item[2], parent: item[3] ?? null });
            else rawList.push({ ...item });
        }
    } else if (bonesSpec && typeof bonesSpec === "object") {
        for (const [bname, spec] of Object.entries(bonesSpec)) {
            rawList.push({ name: bname, ...spec });
        }
    } else {
        throw __shapeErr("BA301", "rig bones must be an object map or array");
    }
    // Resolve omitted head from parent.tail (and default connect: true)
    const byName = new Map(rawList.map(b => [b.name, b]));
    for (const b of rawList) {
        if (!b.head && b.parent && byName.has(b.parent)) {
            b.head = byName.get(b.parent).tail;
            if (b.connect === undefined) b.connect = true;
        }
        b.head = __toPt(b.head ?? [0, 0, 0]);
        b.tail = __toPt(b.tail ?? [b.head[0], b.head[1] + 0.2, b.head[2]]);
        b.roll = ((b.roll ?? 0) * Math.PI) / 180;
    }
    const validated = __call("shape", { kind: "rig_validate", opts: { bones: rawList } });
    if (!state.armatures) state.armatures = [];
    const exIdx = state.armatures.findIndex(a => a.name === name);
    const arm = { name, bones: validated.bones, pose: {}, constraints: [] };
    if (exIdx >= 0) state.armatures[exIdx] = arm; else state.armatures.push(arm);
    let ob = state.objects.find(o => o.name === name);
    const at = __toPt(opts.at ?? [0, 0, 0]);
    if (!ob) ob = recordFor(name, "ARMATURE", name, { location: at, rotation: [0, 0, 0], scale: [1, 1, 1] });
    else { ob.type = "ARMATURE"; ob.location = at; }
    changed();

    const boneNames = () => arm.bones.map(b => b.name);
    const checkBone = bn => { if (!boneNames().includes(bn)) throw __shapeUnknown("BA202", "bone", bn, boneNames()); };
    const handle = {
        __shapeRig: true,
        name,
        bones: arm.bones,
        ik(bone, ikOpts = {}) {
            checkBone(bone);
            let target = ikOpts.target;
            let subtarget = ikOpts.subtarget ?? "";
            if (Array.isArray(target) || target?.pos) target = __ensureEmpty(`${name}_IK_${bone}`, __toPt(target));
            else if (target?.name) target = target.name;
            let pole_target = ikOpts.pole ?? ikOpts.poleTarget ?? "";
            if (Array.isArray(pole_target) || pole_target?.pos) pole_target = __ensureEmpty(`${name}_Pole_${bone}`, __toPt(pole_target));
            else if (pole_target?.name) pole_target = pole_target.name;
            arm.constraints.push({
                bone, name: ikOpts.name ?? `IK_${bone}`, type: "IK",
                target: target ?? "", subtarget,
                pole_target, pole_subtarget: ikOpts.poleSubtarget ?? "",
                pole_angle: ((ikOpts.poleAngle ?? 0) * Math.PI) / 180,
                chain_length: ikOpts.chainLen ?? ikOpts.chain_length ?? 2,
                iterations: ikOpts.iterations ?? 500,
                influence: ikOpts.influence ?? 1.0,
            });
            changed();
            return handle;
        },
        constrain(bone, kind, cOpts = {}) {
            checkBone(bone);
            const t = String(kind).toUpperCase().replace(/[^A-Z]/g, "_");
            let target = cOpts.target ?? "";
            if (Array.isArray(target) || target?.pos) target = __ensureEmpty(`${name}_C_${bone}_${t}`, __toPt(target));
            else if (target?.name) target = target.name;
            const entry = { bone, name: cOpts.name ?? `${t}_${bone}`, type: t, target, subtarget: cOpts.subtarget ?? "", influence: cOpts.influence ?? 1.0 };
            if (t === "LIMIT_ROTATION") {
                const d2r = v => (v * Math.PI) / 180;
                let flag = 0;
                if (cOpts.x) { entry.xmin = d2r(cOpts.x[0]); entry.xmax = d2r(cOpts.x[1]); flag |= 1; }
                if (cOpts.y) { entry.ymin = d2r(cOpts.y[0]); entry.ymax = d2r(cOpts.y[1]); flag |= 2; }
                if (cOpts.z) { entry.zmin = d2r(cOpts.z[0]); entry.zmax = d2r(cOpts.z[1]); flag |= 4; }
                entry.flag = flag;
            }
            if (cOpts.trackAxis !== undefined) entry.track_axis = cOpts.trackAxis;
            if (cOpts.upAxis !== undefined) entry.up_axis = cOpts.upAxis;
            arm.constraints.push(entry);
            changed();
            return handle;
        },
        pose(poses = {}) {
            for (const [bn, bp] of Object.entries(poses)) {
                checkBone(bn);
                const pe = arm.pose[bn] || (arm.pose[bn] = { loc: [0, 0, 0], eul: [0, 0, 0], scale: [1, 1, 1] });
                if (bp.rot) pe.eul = bp.rot.map(v => (v * Math.PI) / 180);
                if (bp.loc || bp.at) pe.loc = __toPt(bp.loc ?? bp.at);
                if (bp.scale) pe.scale = Array.isArray(bp.scale) ? bp.scale.slice() : [bp.scale, bp.scale, bp.scale];
            }
            changed();
            return handle;
        },
        key(frame, poses, kOpts) { __key(handle, frame, poses, kOpts); return handle; },
        skin(part, mode = "auto", sOpts = {}) { __skinPart(typeof part === "string" ? part : part.name, handle, mode, sOpts); return handle; },
    };
    return handle;
}

const __exactClearance = (a, b) => { __flush(); return __call("shape", { kind: "exact_clearance", a: typeof a === "string" ? a : a.name, b: typeof b === "string" ? b : b.name }); };
const __exactOverlaps = (tol = 0) => { __flush(); return __call("shape", { kind: "exact_overlaps", tol }); };
const __shapeApi = Object.freeze({
    ...__builders,
    sketch: __sketch, spline: __spline, bezier: __bezier, path: __path, stack: __stack,
    V: __V, seq: __seq, lerp: __lerp, clamp: __clamp, smoothstep: __smoothstep,
    cm: __cm, mm: __mm, deg: __deg, rad: __rad, rgb: __rgb, linear: __linear,
    mat: __shapeMat, studio: __shapeStudio, rulers: __shapeRulers, world: __shapeWorld, sky: __shapeSky, light: __shapeLight,
    frame: __shapeFrame, camera: __shapeCamera,
    group: __shapeGroup, inst: __shapeInst, key: __key, turntable: __turntable,
    timeline: __timeline, physics: __physics, cloth: __cloth, fluid: __fluid, rigid: __rigid,
    solvePhysics: __solvePhysics, import: __import, compare: __compare,
    rig: __shapeRigCreate, doc: __doc, qa: __qa, clearance: __clearance, _exactClearance: __exactClearance, _exactOverlaps: __exactOverlaps,
    _surfaces: (names) => { __flush(); return __call("shape", { kind: "surfaces", names: names ?? null }); },
    _setRes: (w, h) => { __shapeTargetRes = [w, h]; state.scene.render.resolution_x = w; state.scene.render.resolution_y = h; },
    _evalFrame: (f) => {
        if (!state.curves || !state.curves.length) return false;
        const evalCurve = (c, frame) => {
            const ks = c.keys;
            if (!ks || !ks.length) return null;
            if (frame <= ks[0].frame) return ks[0].value;
            if (frame >= ks[ks.length - 1].frame) return ks[ks.length - 1].value;
            for (let i = 0; i < ks.length - 1; i++) {
                const a = ks[i], b = ks[i + 1];
                if (frame >= a.frame && frame <= b.frame) {
                    if (a.interpolation === "CONSTANT") return a.value;
                    let t = (frame - a.frame) / Math.max(1e-6, b.frame - a.frame);
                    if (a.interpolation === "BEZIER") t = t * t * (3 - 2 * t);
                    return a.value + (b.value - a.value) * t;
                }
            }
            return ks[ks.length - 1].value;
        };
        let touched = false;
        for (const c of state.curves) {
            const obj = state.objects.find(o => o.name === c.owner);
            if (!obj) continue;
            const v = evalCurve(c, f);
            if (v === null) continue;
            if (c.path === "location") { obj.location = obj.location || [0, 0, 0]; obj.location[c.index] = v; touched = true; }
            else if (c.path === "rotation_euler") { obj.rotation = obj.rotation || [0, 0, 0]; delete obj.rotation_euler; obj.rotation[c.index] = v; touched = true; }
            else if (c.path === "scale") { obj.scale = obj.scale || [1, 1, 1]; obj.scale[c.index] = v; touched = true; }
            else if (c.path.startsWith("pose.bones[") && state.armatures) {
                const m = /^pose\.bones\["([^"]+)"\]\.(rotation_euler|location|scale)$/.exec(c.path);
                const arm = m && state.armatures.find(a => a.name === c.owner);
                if (m && arm) {
                    if (!arm.pose) arm.pose = {};
                    const pe = arm.pose[m[1]] || (arm.pose[m[1]] = { loc: [0, 0, 0], eul: [0, 0, 0], scale: [1, 1, 1] });
                    const key = m[2] === "rotation_euler" ? "eul" : (m[2] === "location" ? "loc" : "scale");
                    pe[key][c.index] = v;
                    touched = true;
                }
            }
        }
        if (touched) { state.scene.frame_current = f; changed(); }
        return touched;
    },
});
const shapeFinish = __shapeFinish, shapeReset = __shapeReset, shapeMat = __shapeMat, shapeStudio = __shapeStudio, shapeFrame = __shapeFrame;
