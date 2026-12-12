// SPDX-FileCopyrightText: 2026 Baku contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Psychoscript Mantaflow kernel & object facade over __manta host bindings.

const FlagFluid = 1;
const FlagObstacle = 2;
const FlagEmpty = 4;
const FlagInflow = 8;
const FlagOutflow = 16;
const FlagStick = 64;
const FlagReserved = 256;

const IntEuler = 0;
const IntRK2 = 1;
const IntRK4 = 2;

const PcNone = 0;
const PcMIC = 1;
const PcMGDynamic = 2;
const PcMGStatic = 3;

const PtypeSpray = 2;
const PtypeBubble = 4;
const PtypeFoam = 8;
const PtypeTracer = 16;

const Compression_None = 0;
const Compression_Zip = 1;
const Compression_Blosc = 2;

const Precision_Full = 0;
const Precision_Half = 1;
const Precision_Mini = 2;

const NAMES = {
  CONFIG: "config",
  DATA: "fluid_data",
  NOISE: "fluid_noise",
  MESH: "fluid_mesh",
  PARTICLES: "fluid_particles",
  GUIDING: "fluid_guiding",

  FLAGS: "flags",
  VELOCITY: "velocity",
  VEL: "vel",
  VELOCITYTMP: "velocity_previous",
  VELOCITY_X: "x_vel",
  VELOCITY_Y: "y_vel",
  VELOCITY_Z: "z_vel",
  PRESSURE: "pressure",
  PHIOBS: "phi_obstacle",
  PHISIN: "phiSIn",
  PHIIN: "phi_inflow",
  PHIOUT: "phi_out",
  FORCES: "forces",
  FORCES_X: "x_force",
  FORCES_Y: "y_force",
  FORCES_Z: "z_force",
  NUMOBS: "numObs",
  PHIOBSSIN: "phiObsSIn",
  PHIOBSIN: "phi_obstacle_inflow",
  OBVEL: "obvel",
  OBVELC: "obvelC",
  OBVEL_X: "x_obvel",
  OBVEL_Y: "y_obvel",
  OBVEL_Z: "z_obvel",
  FRACTIONS: "fractions",
  INVELC: "invelC",
  INVEL_X: "x_invel",
  INVEL_Y: "y_invel",
  INVEL_Z: "z_invel",
  PHIOUTSIN: "phiOutSIn",
  PHIOUTIN: "phi_out_inflow",

  SHADOW: "shadow",
  EMISSION: "emission",
  EMISSIONIN: "emissionIn",
  DENSITY: "density",
  DENSITYIN: "density_inflow",
  TEMPERATURE: "temperature",
  TEMPERATUREIN: "temperature_inflow",
  COLORR: "color_r",
  COLORG: "color_g",
  COLORB: "color_b",
  COLORRIN: "color_r_inflow",
  COLORGIN: "color_g_inflow",
  COLORBIN: "color_b_inflow",
  FLAME: "flame",
  FUEL: "fuel",
  REACT: "react",
  FUELIN: "fuel_inflow",
  REACTIN: "react_inflow",

  PHIPARTS: "phi_particles",
  PHI: "phi",
  PHITMP: "phi_previous",
  VELOLD: "velOld",
  VELPARTS: "velParts",
  MAPWEIGHTS: "mapWeights",
  PARTS: "particles",
  PARTSVELOCITY: "particles_velocity",
  PINDEX: "pindex",
  GPI: "gpi",
  CURVATURE: "gpi",

  VELOCITY_NOISE: "velocity_noise",
  DENSITY_NOISE: "density_noise",
  PHIIN_NOISE: "phiIn_noise",
  PHIOUT_NOISE: "phiOut_noise",
  PHIOBS_NOISE: "phiObs_noise",
  FLAGS_NOISE: "flags_noise",
  TMPIN_NOISE: "tmpIn_noise",
  EMISSIONIN_NOISE: "emissionIn_noise",
  ENERGY: "energy",
  TMPFLAGS: "tmpFlags",
  TEXTURE_U: "textureU",
  TEXTURE_V: "textureV",
  TEXTURE_W: "textureW",
  TEXTURE_U2: "textureU2",
  TEXTURE_V2: "textureV2",
  TEXTURE_W2: "textureW2",
  UV0: "uv_grid_0",
  UV1: "uv_grid_1",
  COLORR_NOISE: "color_r_noise",
  COLORG_NOISE: "color_g_noise",
  COLORB_NOISE: "color_b_noise",
  FLAME_NOISE: "flame_noise",
  FUEL_NOISE: "fuel_noise",
  REACT_NOISE: "react_noise",

  PHIPARTS_MESH: "phiParts_mesh",
  PHI_MESH: "phi_mesh",
  PP_MESH: "pp_mesh",
  FLAGS_MESH: "flags_mesh",
  LMESH: "lMesh",
  VELOCITYVEC_MESH: "vertex_velocities_mesh",
  VELOCITY_MESH: "velocity_mesh",
  PINDEX_MESH: "pindex_mesh",
  GPI_MESH: "gpi_mesh",

  PARTS_PARTICLES: "particles_secondary",
  PARTSVEL_PARTICLES: "particles_velocity_secondary",
  PARTSFORCE_PARTICLES: "particles_force_secondary",
  PARTSLIFE_PARTICLES: "particles_life_secondary",
  VELOCITY_PARTICLES: "velocity_secondary",
  FLAGS_PARTICLES: "flags_secondary",
  PHI_PARTICLES: "phi_secondary",
  PHIOBS_PARTICLES: "phiObs_secondary",
  PHIOUT_PARTICLES: "phiOut_secondary",
  NORMAL_PARTICLES: "normal_secondary",
  NEIGHBORRATIO_PARTICLES: "neighbor_ratio_secondary",
  TRAPPEDAIR_PARTICLES: "trapped_air_secondary",
  WAVECREST_PARTICLES: "wave_crest_secondary",
  KINETICENERGY_PARTICLES: "kinetic_energy_secondary",

  VELT: "velT",
  WEIGHTGUIDE: "weightGuide",
  NUMGUIDES: "numGuides",
  PHIGUIDEIN: "phiGuideIn",
  GUIDEVELC: "guidevelC",
  GUIDEVEL_X: "x_guidevel",
  GUIDEVEL_Y: "y_guidevel",
  GUIDEVEL_Z: "z_guidevel",
  VELOCITY_GUIDE: "velocity_guide",
};

function vec3(x, y, z) {
  if (y === undefined && z === undefined) {
    return { __manta_vec3: true, x: x, y: x, z: x };
  }
  return { __manta_vec3: true, x: x, y: y, z: z };
}

function mantaType(name) {
  return { __manta_type: name };
}

const FlagGrid = mantaType("FlagGrid");
const RealGrid = mantaType("RealGrid");
const IntGrid = mantaType("IntGrid");
const VecGrid = mantaType("VecGrid");
const Vec3Grid = mantaType("Vec3Grid");
const MACGrid = mantaType("MACGrid");
const LevelsetGrid = mantaType("LevelsetGrid");
const NoiseField = mantaType("NoiseField");
const BasicParticleSystem = mantaType("BasicParticleSystem");
const ParticleIndexSystem = mantaType("ParticleIndexSystem");
const PdataVec3 = mantaType("PdataVec3");
const PdataReal = mantaType("PdataReal");
const Mesh = mantaType("Mesh");
const MdataVec3 = mantaType("MdataVec3");

function wrapHandle(handle) {
  if (!handle) return null;
  return new MantaObject(handle);
}

function unwrapReturn(v) {
  if (v && typeof v === "object" && v.__manta_handle !== undefined) {
    return wrapHandle(v.__manta_handle);
  }
  return v;
}

class MantaObject {
  constructor(handle) {
    this.__manta_handle = handle;
  }

  _call(method, pos, kw) {
    return unwrapReturn(__manta.callMethod(this.__manta_handle, method, pos || [], kw || null));
  }

  _get(prop) {
    return unwrapReturn(__manta.getProp(this.__manta_handle, prop));
  }

  _set(prop, val) {
    __manta.setProp(this.__manta_handle, prop, val);
  }

  release() {
    if (this.__manta_handle) {
      __manta.release(this.__manta_handle);
      this.__manta_handle = 0;
    }
  }

  dataPtr(kind) {
    if (!this.__manta_handle) return 0;
    return __manta.dataPtr(this.__manta_handle, kind || 0);
  }

  create(type, kw) {
    return this._call("create", [type], kw || null);
  }

  setName(name) { return this._call("setName", [name]); }
  setConst(v) { return this._call("setConst", [v]); }
  copyFrom(other) { return this._call("copyFrom", [other]); }
  multConst(v) { return this._call("multConst", [v]); }
  addConst(v) { return this._call("addConst", [v]); }
  clamp(min, max) { return this._call("clamp", [min, max]); }
  safeDivide(other) { return this._call("safeDivide", [other]); }
  getMax() { return this._call("getMax", []); }
  save(file) { return this._call("save", [file]); }
  load(file) { return this._call("load", [file]); }

  initDomain(kw) { return this._call("initDomain", [], kw); }
  fillGrid() { return this._call("fillGrid", []); }
  updateFromLevelset(phi) { return this._call("updateFromLevelset", [phi]); }

  initFromFlags(flags) { return this._call("initFromFlags", [flags]); }
  join(other) { return this._call("join", [other]); }
  subtract(kw) { return this._call("subtract", [], kw); }
  floodFill(kw) { return this._call("floodFill", [], kw); }
  setBound(kw) { return this._call("setBound", [], kw); }
  setBoundNeumann(bw) { return this._call("setBoundNeumann", [bw]); }
  createMesh(mesh) { return this._call("createMesh", [mesh]); }

  step() { return this._call("step", []); }
  adaptTimestep(maxVel) { return this._call("adaptTimestep", [maxVel]); }

  advectInGrid(kw) { return this._call("advectInGrid", [], kw); }
  readParticles(src) { return this._call("readParticles", [src]); }
  setSource(kw) { return this._call("setSource", [], kw); }

  get frame() { return this._get("frame"); }
  set frame(v) { this._set("frame", v); }
  get frameLength() { return this._get("frameLength"); }
  set frameLength(v) { this._set("frameLength", v); }
  get timestep() { return this._get("timestep"); }
  set timestep(v) { this._set("timestep", v); }
  get timestepMin() { return this._get("timestepMin"); }
  set timestepMin(v) { this._set("timestepMin", v); }
  get timestepMax() { return this._get("timestepMax"); }
  set timestepMax(v) { this._set("timestepMax", v); }
  get cfl() { return this._get("cfl"); }
  set cfl(v) { this._set("cfl", v); }
  get timePerFrame() { return this._get("timePerFrame"); }
  set timePerFrame(v) { this._set("timePerFrame", v); }
  get timeTotal() { return this._get("timeTotal"); }
  set timeTotal(v) { this._set("timeTotal", v); }
  get posScale() { return this._get("posScale"); }
  set posScale(v) { this._set("posScale", v); }
  get timeAnim() { return this._get("timeAnim"); }
  set timeAnim(v) { this._set("timeAnim", v); }
  get maxParticles() { return this._get("maxParticles"); }
  set maxParticles(v) { this._set("maxParticles", v); }
}

function createSolver(kw) {
  return wrapHandle(__manta.construct("Solver", [], kw));
}

function mantaFn(name, pos, kw) {
  return unwrapReturn(__manta.callFn(name, pos || [], kw || null));
}

function setDebugLevel(level) { return mantaFn("setDebugLevel", [], { level }); }
function mantaMsg(msg) { return mantaFn("mantaMsg", [String(msg)]); }
function releaseMG(solver) { return mantaFn("releaseMG", [solver]); }
function releaseBlurPrecomp() { return mantaFn("releaseBlurPrecomp", []); }
function mantaSave(kw) { return mantaFn("save", [], kw); }
function mantaLoad(kw) { return mantaFn("load", [], kw); }

function copyRealToVec3(kw) { return mantaFn("copyRealToVec3", [], kw); }
function copyVec3ToReal(kw) { return mantaFn("copyVec3ToReal", [], kw); }
function resampleVec3ToMac(kw) { return mantaFn("resampleVec3ToMac", [], kw); }
function interpolateGrid(kw) { return mantaFn("interpolateGrid", [], kw); }
function interpolateMACGrid(kw) { return mantaFn("interpolateMACGrid", [], kw); }
function setObstacleFlags(kw) { return mantaFn("setObstacleFlags", [], kw); }
function setInitialVelocity(kw) { return mantaFn("setInitialVelocity", [], kw); }
function setWallBcs(kw) { return mantaFn("setWallBcs", [], kw); }
function resetOutflow(kw) { return mantaFn("resetOutflow", [], kw); }
function resetInObstacle(kw) { return mantaFn("resetInObstacle", [], kw); }
function extrapolateLsSimple(kw) { return mantaFn("extrapolateLsSimple", [], kw); }
function extrapolateVec3Simple(kw) { return mantaFn("extrapolateVec3Simple", [], kw); }
function extrapolateMACSimple(kw) { return mantaFn("extrapolateMACSimple", [], kw); }
function extrapolateMACFromWeight(kw) { return mantaFn("extrapolateMACFromWeight", [], kw); }
function extrapolateSimpleFlags(kw) { return mantaFn("extrapolateSimpleFlags", [], kw); }
function advectSemiLagrange(kw) { return mantaFn("advectSemiLagrange", [], kw); }
function addForceField(kw) { return mantaFn("addForceField", [], kw); }
function addGravity(kw) { return mantaFn("addGravity", [], kw); }
function solvePressure(kw) { return mantaFn("solvePressure", [], kw); }
function PD_fluid_guiding(kw) { return mantaFn("PD_fluid_guiding", [], kw); }

function applyEmission(kw) { return mantaFn("applyEmission", [], kw); }
function dissolveSmoke(kw) { return mantaFn("dissolveSmoke", [], kw); }
function vorticityConfinement(kw) { return mantaFn("vorticityConfinement", [], kw); }
function addBuoyancy(kw) { return mantaFn("addBuoyancy", [], kw); }
function processBurn(kw) { return mantaFn("processBurn", [], kw); }
function updateFlame(kw) { return mantaFn("updateFlame", [], kw); }
function resetUvGrid(kw) { return mantaFn("resetUvGrid", [], kw); }
function updateUvWeight(kw) { return mantaFn("updateUvWeight", [], kw); }
function getUvWeight(uv) { return mantaFn("getUvWeight", [uv]); }
function computeEnergy(kw) { return mantaFn("computeEnergy", [], kw); }
function computeWaveletCoeffs(e) { return mantaFn("computeWaveletCoeffs", [e]); }
function applyNoiseVec3(kw) { return mantaFn("applyNoiseVec3", [], kw); }

function updateFractions(kw) { return mantaFn("updateFractions", [], kw); }
function sampleLevelsetWithParticles(kw) { return mantaFn("sampleLevelsetWithParticles", [], kw); }
function pushOutofObs(kw) { return mantaFn("pushOutofObs", [], kw); }
function gridParticleIndex(kw) { return mantaFn("gridParticleIndex", [], kw); }
function unionParticleLevelset(pos, kw) { return mantaFn("unionParticleLevelset", pos, kw); }
function improvedParticleLevelset(pos, kw) { return mantaFn("improvedParticleLevelset", pos, kw); }
function mapPartsToMAC(kw) { return mantaFn("mapPartsToMAC", [], kw); }
function apicMapPartsToMAC(kw) { return mantaFn("apicMapPartsToMAC", [], kw); }
function combineGridVel(kw) { return mantaFn("combineGridVel", [], kw); }
function cgSolveDiffusion(flags, vel, alphaV) { return mantaFn("cgSolveDiffusion", [flags, vel, alphaV]); }
function getLaplacian(kw) { return mantaFn("getLaplacian", [], kw); }
function applyViscosity(kw) { return mantaFn("applyViscosity", [], kw); }
function adjustNumber(kw) { return mantaFn("adjustNumber", [], kw); }
function flipVelocityUpdate(kw) { return mantaFn("flipVelocityUpdate", [], kw); }
function apicMapMACGridToParts(kw) { return mantaFn("apicMapMACGridToParts", [], kw); }
function flipComputeSecondaryParticlePotentials(kw) { return mantaFn("flipComputeSecondaryParticlePotentials", [], kw); }
function flipSampleSecondaryParticles(kw) { return mantaFn("flipSampleSecondaryParticles", [], kw); }
function flipUpdateSecondaryParticles(kw) { return mantaFn("flipUpdateSecondaryParticles", [], kw); }
function flipDeleteParticlesInObstacle(kw) { return mantaFn("flipDeleteParticlesInObstacle", [], kw); }