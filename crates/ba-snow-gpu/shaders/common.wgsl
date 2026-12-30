// Positions are 32-bit fixed point in cells, so precision is the same
// everywhere in the domain and a block-local offset is exact in f32.
const FX: f32 = 262144.0;
const HALF_CELL: u32 = 131072u;
const BLOCK_SHIFT: u32 = 20u;
const NONE: u32 = 0xffffffffu;
const DEAD: u32 = 0xffffffffu;
const FRESH: u32 = 1u << 26u;
const FROZEN: u32 = 1u << 27u;
// Grid sums are integers: the result does not depend on scatter order.
// Room for 4096 full points and 512 point-cells of momentum on one node.
const MASS_FX: f32 = 524288.0;
const MOMENTUM_FX: f32 = 4194304.0;
const ROW: u32 = 65535u;

struct Frame {
  pages: vec4<u32>,     // page grid, collider count
  origin_dx: vec4<f32>, // world metres of cell 0, cell size
  gravity: vec4<f32>,   // cells per substep squared, drift allowed between sorts
  unit: vec4<f32>,      // dt, dx/dt, adhesion pressure to node impulse, reference mass
  control: vec4<u32>,   // frame, quiet frames, collider mask words, grid block capacity
  wake: vec4<f32>,      // rest speed m/s, frame seconds, collider reach (cells), substeps
  carry: vec4<f32>,     // stored grid velocity to this step length, waking speed m/s
};

struct Block {
  start: u32,
  count: u32,
  key: u32,
  awake: u32,
};

struct Material {
  elastic: vec4<f32>,  // bulk, twice shear, stiffening exponent, log compaction at ice density
  strength: vec4<f32>, // crush, crush hardening, tensile, cohesion
  flow: vec4<f32>,     // friction, tensile softening, shear softening, healing
  bond: vec4<f32>,     // strength exponent, sintering per substep, mass, stress factor
  extra: vec4<f32>,    // pore collapse share, damping per substep, strength spread, residual bond
  limits: vec4<f32>,   // log compaction at full stiffness, wetness
};

fn block_of(x: vec3<u32>) -> vec3<u32> {
  return (x - vec3(HALF_CELL)) >> vec3(BLOCK_SHIFT);
}
fn page_of(b: vec3<u32>, pages: vec3<u32>) -> u32 {
  return b.x + pages.x * (b.y + pages.y * b.z);
}
fn unpage(key: u32, pages: vec3<u32>) -> vec3<u32> {
  return vec3(key % pages.x, (key / pages.x) % pages.y, key / (pages.x * pages.y));
}
fn local_of(x: vec3<u32>, b: vec3<u32>) -> vec3<f32> {
  return vec3<f32>(bitcast<vec3<i32>>(x - (b << vec3(BLOCK_SHIFT)))) / FX;
}
// carry.w flags: force active, retain motion, liquid coupling.
fn coupled(f: Frame) -> bool { return (bitcast<u32>(f.carry.w) & 4u) != 0u; }
fn fill_of(attr: u32) -> f32 { return f32((attr >> 8u) & 1023u) / 1023.0; }
// Size of the crumb this point becomes once its bonds are gone.
fn crumb_of(attr: u32) -> f32 { return 0.5 + 0.7 * f32(attr >> 28u) / 15.0; }
fn noise_of(attr: u32) -> f32 { return f32((attr >> 18u) & 255u) / 255.0; }