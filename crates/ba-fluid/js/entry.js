// SPDX-FileCopyrightText: 2026 Baku contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Psychoscript fluid solver session entrypoint.

let solver = null;

const COMP_DOMAIN = 0;
const COMP_NOISE = 1;
const COMP_SMOKE = 2;
const COMP_SMOKE_NOISE = 3;
const COMP_HEAT = 4;
const COMP_FIRE = 5;
const COMP_FIRE_HIGH = 6;
const COMP_COLORS = 7;
const COMP_COLORS_HIGH = 8;
const COMP_LIQUID = 9;
const COMP_MESH = 10;
const COMP_LIQUID_MESH = 11;
const COMP_LIQUID_VISCOSITY = 12;
const COMP_CURVATURE = 13;
const COMP_OBSTACLE = 14;
const COMP_GUIDING = 15;
const COMP_FRACTIONS = 16;
const COMP_INVEL = 17;
const COMP_OUTFLOW = 18;
const COMP_SNDPARTS = 19;
const COMP_LIQUID_SNDPARTS = 20;

const OP_DATA = 0;
const OP_NOISE = 1;
const OP_MESH = 2;
const OP_PARTICLES = 3;
const OP_GUIDING = 4;

return {
  create(solverId, cfgJson, debugLevel) {
    solver = new FluidDomainSolver(solverId, debugLevel);
    solver.cfg = JSON.parse(cfgJson);
    return true;
  },

  initComponent(comp, cfgJson) {
    const cfg = JSON.parse(cfgJson);
    switch (comp) {
      case COMP_DOMAIN: solver.initDomain(cfg); break;
      case COMP_NOISE: solver.initNoise(cfg); break;
      case COMP_SMOKE: solver.initSmoke(cfg); break;
      case COMP_SMOKE_NOISE: solver.initSmokeNoise(cfg); break;
      case COMP_HEAT: solver.initHeat(); break;
      case COMP_FIRE: solver.initFire(); break;
      case COMP_FIRE_HIGH: solver.initFireHigh(); break;
      case COMP_COLORS: solver.initColors(cfg); break;
      case COMP_COLORS_HIGH: solver.initColorsHigh(cfg); break;
      case COMP_LIQUID: solver.initLiquid(cfg); break;
      case COMP_MESH: solver.initMesh(cfg); break;
      case COMP_LIQUID_MESH: solver.initLiquidMesh(); break;
      case COMP_LIQUID_VISCOSITY: solver.initLiquidViscosity(cfg); break;
      case COMP_CURVATURE: solver.initCurvature(); break;
      case COMP_OBSTACLE: solver.initObstacle(); break;
      case COMP_GUIDING: solver.initGuiding(cfg); break;
      case COMP_FRACTIONS: solver.initFractions(); break;
      case COMP_INVEL: solver.initInVelocity(); break;
      case COMP_OUTFLOW: solver.initOutflow(); break;
      case COMP_SNDPARTS: solver.initSndParts(cfg); break;
      case COMP_LIQUID_SNDPARTS: solver.initLiquidSndParts(cfg); break;
      default: throw new Error("Unknown fluid component: " + comp);
    }
    return true;
  },

  updateVariables(cfgJson) {
    solver.updateVariables(JSON.parse(cfgJson));
    return true;
  },

  adaptTimestep() {
    solver.adaptTimestep();
    return true;
  },

  getFrame() {
    return solver && solver.s ? solver.s.frame : 0;
  },

  getTimestep() {
    return solver && solver.s ? solver.s.timestep : 0.1;
  },

  bake(opKind, dir, frame, volFmt, meshFmt, resumable) {
    switch (opKind) {
      case OP_DATA: solver.bakeData(dir, frame, volFmt); break;
      case OP_NOISE: solver.bakeNoise(dir, frame, volFmt); break;
      case OP_MESH: solver.bakeMesh(dir, frame, volFmt, meshFmt); break;
      case OP_PARTICLES: solver.bakeParticles(dir, frame, volFmt, !!resumable); break;
      case OP_GUIDING: solver.bakeGuiding(dir, frame, volFmt); break;
      default: throw new Error("Unknown bake op: " + opKind);
    }
    return true;
  },

  writeCache(opKind, dir, frame, volFmt, resumable) {
    switch (opKind) {
      case OP_DATA:
        if (solver.using_smoke) solver.smokeSaveData(dir, frame, volFmt, !!resumable);
        if (solver.using_liquid) solver.liquidSaveData(dir, frame, volFmt, !!resumable);
        break;
      case OP_NOISE:
        if (solver.using_smoke && solver.using_noise) {
          solver.smokeSaveNoise(dir, frame, volFmt, !!resumable);
        }
        break;
      default: throw new Error("Unknown writeCache op: " + opKind);
    }
    return true;
  },

  readCache(opKind, dir, frame, volFmt, meshFmt, resumable, sourceDomain) {
    switch (opKind) {
      case OP_DATA:
        if (solver.using_smoke) solver.smokeLoadData(dir, frame, volFmt, !!resumable);
        if (solver.using_liquid) solver.liquidLoadData(dir, frame, volFmt, !!resumable);
        break;
      case OP_NOISE:
        solver.smokeLoadNoise(dir, frame, volFmt, !!resumable);
        break;
      case OP_MESH:
        solver.liquidLoadMesh(dir, frame, meshFmt);
        if (solver.using_speedvectors) {
          solver.liquidLoadMeshVel(dir, frame, volFmt);
        }
        break;
      case OP_PARTICLES:
        solver.liquidLoadParticles(dir, frame, volFmt, !!resumable);
        break;
      case OP_GUIDING:
        if (sourceDomain) {
          solver.loadVel(dir, frame, volFmt);
        } else {
          solver.loadGuiding(dir, frame, volFmt);
        }
        break;
      default: throw new Error("Unknown readCache op: " + opKind);
    }
    return true;
  },

  getPointerHandles(cfgJson) {
    return solver.getPointerHandles(JSON.parse(cfgJson));
  },

  destroy() {
    if (solver) {
      solver.destroy();
      solver = null;
    }
    return true;
  },
};