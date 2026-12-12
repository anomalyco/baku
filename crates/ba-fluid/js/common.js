// SPDX-FileCopyrightText: 2026 Baku contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Core FluidDomainSolver: 1:1 port of intern/mantaflow/intern/strings/fluid_script.h.

function formatFrame(framenr) {
  if (framenr >= 0) {
    return String(framenr).padStart(4, "0");
  }
  return "-" + String(-framenr).padStart(4, "0");
}

function joinPath(dir, name) {
  if (!dir) return name;
  const sep = dir.endsWith("/") || dir.endsWith("\\") ? "" : "/";
  return dir + sep + name;
}

class FluidDomainSolver {
  constructor(solverId, debugLevel) {
    this.id = solverId;
    this.debugLevel = debugLevel || 0;
    this.cfg = null;

    // Solvers
    this.s = null;
    this.sn = null;
    this.sm = null;
    this.sp = null;
    this.sg = null;
    this.sv = null;

    // Fluid base grids
    this.flags = null;
    this.vel = null;
    this.velTmp = null;
    this.x_vel = null;
    this.y_vel = null;
    this.z_vel = null;
    this.pressure = null;
    this.phiObs = null;
    this.phiSIn = null;
    this.phiIn = null;
    this.phiOut = null;
    this.forces = null;
    this.x_force = null;
    this.y_force = null;
    this.z_force = null;

    // Obstacle grids
    this.numObs = null;
    this.phiObsSIn = null;
    this.phiObsIn = null;
    this.obvel = null;
    this.obvelC = null;
    this.x_obvel = null;
    this.y_obvel = null;
    this.z_obvel = null;

    // Guiding grids
    this.velT = null;
    this.weightGuide = null;
    this.numGuides = null;
    this.phiGuideIn = null;
    this.guidevelC = null;
    this.x_guidevel = null;
    this.y_guidevel = null;
    this.z_guidevel = null;
    this.guidevel_sg = null;

    // Fractions, invel, outflow
    this.fractions = null;
    this.invelC = null;
    this.x_invel = null;
    this.y_invel = null;
    this.z_invel = null;
    this.phiOutSIn = null;
    this.phiOutIn = null;

    // Smoke grids
    this.shadow = null;
    this.emission = null;
    this.emissionIn = null;
    this.density = null;
    this.densityIn = null;
    this.heat = null;
    this.heatIn = null;
    this.flame = null;
    this.fuel = null;
    this.react = null;
    this.fuelIn = null;
    this.reactIn = null;
    this.color_r = null;
    this.color_g = null;
    this.color_b = null;
    this.color_r_in = null;
    this.color_g_in = null;
    this.color_b_in = null;

    // Smoke noise grids
    this.vel_sn = null;
    this.density_sn = null;
    this.phiIn_sn = null;
    this.phiOut_sn = null;
    this.phiObs_sn = null;
    this.flags_sn = null;
    this.tmpIn_sn = null;
    this.emissionIn_sn = null;
    this.energy = null;
    this.tmpFlags = null;
    this.texture_u = null;
    this.texture_v = null;
    this.texture_w = null;
    this.texture_u2 = null;
    this.texture_v2 = null;
    this.texture_w2 = null;
    this.flame_sn = null;
    this.fuel_sn = null;
    this.react_sn = null;
    this.color_r_sn = null;
    this.color_g_sn = null;
    this.color_b_sn = null;
    this.wltnoise_sn = null;
    this.uvGrid0 = null;
    this.uvGrid1 = null;

    // Liquid grids & particles
    this.phiParts = null;
    this.phi = null;
    this.phiTmp = null;
    this.velOld = null;
    this.velParts = null;
    this.mapWeights = null;
    this.curvature = null;
    this.pp = null;
    this.pVel = null;
    this.pCx = null;
    this.pCy = null;
    this.pCz = null;
    this.pindex = null;
    this.gpi = null;

    // Liquid mesh
    this.phiParts_sm = null;
    this.phi_sm = null;
    this.pp_sm = null;
    this.flags_sm = null;
    this.mesh_sm = null;
    this.mVel_mesh = null;
    this.vel_sm = null;
    this.pindex_sm = null;
    this.gpi_sm = null;

    // Liquid viscosity
    this.volumes = null;
    this.viscosity = null;

    // Liquid secondary particles
    this.ppSnd_sp = null;
    this.pVelSnd_pp = null;
    this.pForceSnd_pp = null;
    this.pLifeSnd_pp = null;
    this.vel_sp = null;
    this.flags_sp = null;
    this.phi_sp = null;
    this.phiObs_sp = null;
    this.phiOut_sp = null;
    this.normal_sp = null;
    this.neighborRatio_sp = null;
    this.trappedAir_sp = null;
    this.waveCrest_sp = null;
    this.kineticEnergy_sp = null;

    // Cache dictionaries (matching Python dict insertion order)
    this.fluid_data_dict_final = {};
    this.fluid_data_dict_resume = {};
    this.fluid_guiding_dict = {};
    this.smoke_data_dict_final = {};
    this.smoke_data_dict_resume = {};
    this.smoke_noise_dict_final = {};
    this.smoke_noise_dict_resume = {};
    this.liquid_data_dict_final = {};
    this.liquid_data_dict_resume = {};
    this.liquid_mesh_dict = {};
    this.liquid_meshvel_dict = {};
    this.liquid_particles_dict_final = {};
    this.liquid_particles_dict_resume = {};

    // Runtime feature flags (mirroring using_*_s$ID$ Python globals)
    this.using_smoke = false;
    this.using_liquid = false;
    this.using_noise = false;
    this.using_adaptTime = false;
    this.using_obstacle = false;
    this.using_guiding = false;
    this.using_fractions = false;
    this.using_invel = false;
    this.using_outflow = false;
    this.using_sndparts = false;
    this.using_speedvectors = false;
    this.using_diffusion = false;
    this.using_colors = false;
    this.using_heat = false;
    this.using_fire = false;
    this.using_mesh = false;
    this.using_final_mesh = false;
    this.using_apic = false;
    this.using_viscosity = false;

    this.preconditioner = PcMGStatic;
    this.maxVel = 0;

    // Track all allocated handles by tier for deterministic teardown
    this._childHandles = [];  // pdata, mdata
    this._gridHandles = [];   // grids, particles, meshes, noise fields
    this._solverHandles = []; // solvers
  }

  _trackChild(obj) {
    if (obj) this._childHandles.push(obj);
    return obj;
  }

  _trackGrid(obj) {
    if (obj) this._gridHandles.push(obj);
    return obj;
  }

  _trackSolver(obj) {
    if (obj) this._solverHandles.push(obj);
    return obj;
  }

  _releaseOne(obj) {
    if (!obj) return;
    obj.release();
  }

  applyFluidVars(cfg) {
    this.cfg = cfg;
    this.dim = cfg.solver_dim;
    this.res = cfg.res;
    this.gs = vec3(cfg.res_x, cfg.res_y, cfg.res_z);
    this.domainClosed = cfg.domain_closed;
    this.boundConditions = cfg.bound_conditions;
    this.boundaryWidth = cfg.boundary_width;
    this.deleteInObstacle = cfg.delete_in_obstacle;

    this.using_smoke = cfg.using_smoke;
    this.using_liquid = cfg.using_liquid;
    this.using_noise = cfg.using_noise;
    this.using_adaptTime = cfg.using_adaptive_time;
    this.using_obstacle = cfg.using_obstacle;
    this.using_guiding = cfg.using_guiding;
    this.using_fractions = cfg.using_fractions;
    this.using_invel = cfg.using_invel;
    this.using_outflow = cfg.using_outflow;
    this.using_sndparts = cfg.using_sndparts;
    this.using_speedvectors = cfg.using_speedvectors;
    this.using_diffusion = cfg.using_diffusion;

    this.timeScale = cfg.time_scale;
    this.timeTotal = cfg.time_total;
    this.timePerFrame = cfg.time_per_frame;
    this.frameLength = cfg.frame_length;
    this.frameLengthUnscaled = this.frameLength / this.timeScale;
    this.frameLengthRaw = 0.1 * 25.0;

    this.dt0 = cfg.dt;
    this.cflCond = cfg.cfl;
    this.timestepsMin = cfg.timesteps_min;
    this.timestepsMax = cfg.timesteps_max;

    this.current_frame = cfg.current_frame;
    this.start_frame = cfg.start_frame;
    this.end_frame = cfg.end_frame;

    this.domainSize = cfg.domain_size;
    this.kinViscosity = cfg.fluid_viscosity / (this.domainSize * this.domainSize);

    this.ratioMetersToRes = this.domainSize / this.res;
    this.ratioResToBLength = this.res / this.domainSize;
    this.ratioBTimeToTimestep = 1.0 / this.frameLengthRaw;
    this.ratioFrameToFramelength = 1.0 / this.frameLengthUnscaled;
    this.scaleAcceleration = this.ratioResToBLength * (this.ratioBTimeToTimestep * this.ratioBTimeToTimestep);
    this.scaleSpeedFrames = this.ratioResToBLength * this.ratioFrameToFramelength;

    const sa = Math.fround(this.scaleAcceleration);
    this.gravity = vec3(
      Math.fround(Math.fround(cfg.gravity_x) * sa),
      Math.fround(Math.fround(cfg.gravity_y) * sa),
      Math.fround(Math.fround(cfg.gravity_z) * sa)
    );

    this.vdbCompression = cfg.vdb_compression;
    this.vdbPrecision = cfg.vdb_precision;
    this.vdbClip = cfg.vdb_clip;

    this.file_data = cfg.name_data;
    this.file_noise = cfg.name_noise;
    this.file_mesh = cfg.name_mesh;
    this.file_meshvel = cfg.name_mesh;
    this.file_particles = cfg.name_particles;
    this.file_guiding = cfg.name_guiding;
  }

  initDomain(cfg) {
    setDebugLevel(this.debugLevel);
    this.applyFluidVars(cfg);

    this.s = this._trackSolver(createSolver({
      name: "solver_base" + this.id,
      gridSize: this.gs,
      dim: this.dim,
    }));

    this.flags = this._trackGrid(this.s.create(FlagGrid, { name: NAMES.FLAGS }));
    this.vel = this._trackGrid(this.s.create(MACGrid, { name: NAMES.VELOCITY, sparse: true }));
    this.velTmp = this._trackGrid(this.s.create(MACGrid, { name: NAMES.VELOCITYTMP, sparse: true }));
    this.x_vel = this._trackGrid(this.s.create(RealGrid, { name: NAMES.VELOCITY_X }));
    this.y_vel = this._trackGrid(this.s.create(RealGrid, { name: NAMES.VELOCITY_Y }));
    this.z_vel = this._trackGrid(this.s.create(RealGrid, { name: NAMES.VELOCITY_Z }));
    this.pressure = this._trackGrid(this.s.create(RealGrid, { name: NAMES.PRESSURE }));
    this.phiObs = this._trackGrid(this.s.create(LevelsetGrid, { name: NAMES.PHIOBS }));
    this.phiSIn = this._trackGrid(this.s.create(LevelsetGrid, { name: NAMES.PHISIN }));
    this.phiIn = this._trackGrid(this.s.create(LevelsetGrid, { name: NAMES.PHIIN }));
    this.phiOut = this._trackGrid(this.s.create(LevelsetGrid, { name: NAMES.PHIOUT }));
    this.forces = this._trackGrid(this.s.create(Vec3Grid, { name: NAMES.FORCES }));
    this.x_force = this._trackGrid(this.s.create(RealGrid, { name: NAMES.FORCES_X }));
    this.y_force = this._trackGrid(this.s.create(RealGrid, { name: NAMES.FORCES_Y }));
    this.z_force = this._trackGrid(this.s.create(RealGrid, { name: NAMES.FORCES_Z }));

    this.phiObs.setConst(9999);
    this.phiSIn.setConst(9999);
    this.phiIn.setConst(9999);
    this.phiOut.setConst(9999);

    this.fluid_data_dict_final = { vel: this.vel };
    this.fluid_data_dict_resume = {
      phiObs: this.phiObs,
      phiIn: this.phiIn,
      phiOut: this.phiOut,
      flags: this.flags,
      velTmp: this.velTmp,
    };

    // fluid_time_stepping
    this.s.frameLength = this.frameLength;
    this.s.timestepMin = this.frameLength / Math.max(1, this.timestepsMax);
    this.s.timestepMax = this.frameLength / Math.max(1, this.timestepsMin);
    this.s.cfl = this.cflCond;
    this.s.timePerFrame = this.timePerFrame;
    this.s.timestep = this.dt0;
    this.s.timeTotal = this.timeTotal;
  }

  initObstacle() {
    this.numObs = this._trackGrid(this.s.create(RealGrid, { name: NAMES.NUMOBS }));
    this.phiObsSIn = this._trackGrid(this.s.create(LevelsetGrid, { name: NAMES.PHIOBSSIN }));
    this.phiObsIn = this._trackGrid(this.s.create(LevelsetGrid, { name: NAMES.PHIOBSIN }));
    this.obvel = this._trackGrid(this.s.create(MACGrid, { name: NAMES.OBVEL }));
    this.obvelC = this._trackGrid(this.s.create(Vec3Grid, { name: NAMES.OBVELC }));
    this.x_obvel = this._trackGrid(this.s.create(RealGrid, { name: NAMES.OBVEL_X }));
    this.y_obvel = this._trackGrid(this.s.create(RealGrid, { name: NAMES.OBVEL_Y }));
    this.z_obvel = this._trackGrid(this.s.create(RealGrid, { name: NAMES.OBVEL_Z }));

    this.phiObsSIn.setConst(9999);
    this.phiObsIn.setConst(9999);
    this.fluid_data_dict_resume.phiObsIn = this.phiObsIn;
    this.using_obstacle = true;
  }

  applyGuidingVars(cfg) {
    this.gs_sg = vec3(cfg.guiding_res_x, cfg.guiding_res_y, cfg.guiding_res_z);
    this.alpha_sg = cfg.guide_alpha;
    this.beta_sg = cfg.guide_beta;
    this.gamma_sg = cfg.guide_factor;
    this.tau_sg = 1.0;
    this.sigma_sg = 0.99 / this.tau_sg;
    this.theta_sg = 1.0;
  }

  initGuiding(cfg) {
    this.applyGuidingVars(cfg);
    this.sg = this._trackSolver(createSolver({
      name: "solver_guiding" + this.id,
      gridSize: this.gs_sg,
    }));
    this.velT = this._trackGrid(this.s.create(MACGrid, { name: NAMES.VELT }));
    this.weightGuide = this._trackGrid(this.s.create(RealGrid, { name: NAMES.WEIGHTGUIDE }));
    this.numGuides = this._trackGrid(this.s.create(RealGrid, { name: NAMES.NUMGUIDES }));
    this.phiGuideIn = this._trackGrid(this.s.create(LevelsetGrid, { name: NAMES.PHIGUIDEIN }));
    this.guidevelC = this._trackGrid(this.s.create(Vec3Grid, { name: NAMES.GUIDEVELC }));
    this.x_guidevel = this._trackGrid(this.s.create(RealGrid, { name: NAMES.GUIDEVEL_X }));
    this.y_guidevel = this._trackGrid(this.s.create(RealGrid, { name: NAMES.GUIDEVEL_Y }));
    this.z_guidevel = this._trackGrid(this.s.create(RealGrid, { name: NAMES.GUIDEVEL_Z }));
    this.guidevel_sg = this._trackGrid(this.sg.create(MACGrid, { name: NAMES.VELOCITY_GUIDE }));
    this.fluid_guiding_dict = { guidevel: this.guidevel_sg };
    this.using_guiding = true;
  }

  initFractions() {
    this.fractions = this._trackGrid(this.s.create(MACGrid, { name: NAMES.FRACTIONS }));
    this.using_fractions = true;
  }

  initInVelocity() {
    this.invelC = this._trackGrid(this.s.create(VecGrid, { name: NAMES.INVELC }));
    this.x_invel = this._trackGrid(this.s.create(RealGrid, { name: NAMES.INVEL_X }));
    this.y_invel = this._trackGrid(this.s.create(RealGrid, { name: NAMES.INVEL_Y }));
    this.z_invel = this._trackGrid(this.s.create(RealGrid, { name: NAMES.INVEL_Z }));
    this.using_invel = true;
  }

  initOutflow() {
    this.phiOutSIn = this._trackGrid(this.s.create(LevelsetGrid, { name: NAMES.PHIOUTSIN }));
    this.phiOutIn = this._trackGrid(this.s.create(LevelsetGrid, { name: NAMES.PHIOUTIN }));
    this.phiOutSIn.setConst(9999);
    this.phiOutIn.setConst(9999);
    this.fluid_data_dict_resume.phiOutIn = this.phiOutIn;
    this.using_outflow = true;
  }

  adaptTimestep() {
    this.s.frameLength = this.frameLength;
    this.s.cfl = this.cflCond;
    this.s.timestepMin = this.frameLength / Math.max(1, this.timestepsMax);
    this.s.timestepMax = this.frameLength / Math.max(1, this.timestepsMin);
    copyRealToVec3({
      sourceX: this.x_vel,
      sourceY: this.y_vel,
      sourceZ: this.z_vel,
      target: this.vel,
    });
    this.maxVel = this.vel ? this.vel.getMax() : 0;
    if (this.using_adaptTime) {
      this.s.adaptTimestep(this.maxVel);
    }
  }

  preStep() {
    this.phiObs.setConst(9999);
    this.phiOut.setConst(9999);

    if (this.using_obstacle) {
      this.x_obvel.safeDivide(this.numObs);
      this.y_obvel.safeDivide(this.numObs);
      this.z_obvel.safeDivide(this.numObs);
      copyRealToVec3({
        sourceX: this.x_obvel,
        sourceY: this.y_obvel,
        sourceZ: this.z_obvel,
        target: this.obvelC,
      });
    }

    if (this.using_invel) {
      copyRealToVec3({
        sourceX: this.x_invel,
        sourceY: this.y_invel,
        sourceZ: this.z_invel,
        target: this.invelC,
      });
    }

    if (this.using_guiding) {
      this.weightGuide.multConst(0);
      this.weightGuide.addConst(this.alpha_sg);
      interpolateMACGrid({ source: this.guidevel_sg, target: this.velT });
      this.velT.multConst(vec3(this.gamma_sg));
    }

    this.x_force.multConst(this.scaleSpeedFrames);
    this.y_force.multConst(this.scaleSpeedFrames);
    this.z_force.multConst(this.scaleSpeedFrames);
    copyRealToVec3({
      sourceX: this.x_force,
      sourceY: this.y_force,
      sourceZ: this.z_force,
      target: this.forces,
    });

    if (this.using_smoke && this.using_obstacle && this.obvelC.getMax() > 0) {
      this.preconditioner = PcMGDynamic;
    } else {
      this.preconditioner = PcMGStatic;
    }
  }

  postStep() {
    copyVec3ToReal({
      source: this.vel,
      targetX: this.x_vel,
      targetY: this.y_vel,
      targetZ: this.z_vel,
    });
    if (this.using_guiding) {
      copyVec3ToReal({
        source: this.guidevel_sg,
        targetX: this.x_guidevel,
        targetY: this.y_guidevel,
        targetZ: this.z_guidevel,
      });
    }
  }

  fileImport(dict, path, framenr, fileFormat, fileName) {
    try {
      const fstr = formatFrame(framenr);
      let loadCombined = 0;
      const entries = Object.entries(dict);
      if (fileName) {
        const file = joinPath(path, fileName + "_" + fstr + fileFormat);
        if (__fs.exists(file)) {
          if (fileFormat === ".vdb") {
            const objs = entries.map((e) => e[1]);
            loadCombined = mantaLoad({ name: file, objects: objs, worldSize: this.domainSize });
          } else if (fileFormat === ".bobj.gz" || fileFormat === ".obj") {
            for (const [, obj] of entries) {
              if (__fs.exists(file)) {
                loadCombined = obj.load(file);
              }
            }
          }
        }
      }
      if (!loadCombined) {
        for (const [name, obj] of entries) {
          const file = joinPath(path, name + "_" + fstr + fileFormat);
          if (__fs.exists(file)) {
            loadCombined = obj.load(file);
          }
        }
      }
    } catch (_e) {
      // Matches stock fluid_file_import_s: skip load errors.
    }
  }

  fileExport(framenr, fileFormat, path, dict, fileName, modeOverride, skipSubframes, clipGrid) {
    const doSkip = skipSubframes === undefined ? true : skipSubframes;
    const doOverride = modeOverride === undefined ? true : modeOverride;
    if (doSkip && (this.timePerFrame + this.dt0) < this.frameLength) {
      return;
    }
    try {
      const fstr = formatFrame(framenr);
      __fs.mkdirAll(path);
      let saveCombined = 0;
      const entries = Object.entries(dict);
      if (fileName) {
        const file = joinPath(path, fileName + "_" + fstr + fileFormat);
        if (!__fs.exists(file) || doOverride) {
          if (fileFormat === ".vdb") {
            const objs = entries.map((e) => e[1]);
            saveCombined = mantaSave({
              name: file,
              objects: objs,
              worldSize: this.domainSize,
              skipDeletedParts: true,
              compression: this.vdbCompression,
              precision: this.vdbPrecision,
              clip: this.vdbClip,
              clipGrid: clipGrid || null,
              meta: true,
            });
          } else if (fileFormat === ".bobj.gz" || fileFormat === ".obj") {
            for (const [, obj] of entries) {
              if (!__fs.exists(file) || doOverride) {
                saveCombined = obj.save(file);
              }
            }
          }
        }
      }
      if (!saveCombined) {
        for (const [name, obj] of entries) {
          const file = joinPath(path, name + "_" + fstr + fileFormat);
          if (!__fs.exists(file) || doOverride) {
            obj.save(file);
          }
        }
      }
    } catch (_e) {
      // Matches stock fluid_file_export_s: skip save errors.
    }
  }

  loadGuiding(path, framenr, fileFormat) {
    this.guidevel_sg.setName(NAMES.VELOCITY_GUIDE);
    this.fileImport(this.fluid_guiding_dict, path, framenr, fileFormat, this.file_guiding);
    copyVec3ToReal({
      source: this.guidevel_sg,
      targetX: this.x_guidevel,
      targetY: this.y_guidevel,
      targetZ: this.z_guidevel,
    });
  }

  loadVel(path, framenr, fileFormat) {
    this.guidevel_sg.setName(NAMES.VELOCITY);
    const velDict = { vel: this.guidevel_sg };
    this.fileImport(velDict, path, framenr, fileFormat, this.file_data);
  }

  saveGuiding(path, framenr, fileFormat) {
    this.fileExport(framenr, fileFormat, path, this.fluid_guiding_dict, this.file_guiding);
  }

  bakeData(dir, framenr, _volFmt) {
    this.s.frame = framenr;
    this.s.frameLength = this.frameLength;
    this.s.timeTotal = this.timeTotal;
    if (this.using_smoke) {
      this.smokeAdaptiveStep(framenr);
    }
    if (this.using_liquid) {
      this.liquidAdaptiveStep(framenr);
    }
  }

  bakeNoise(dir, framenr, _volFmt) {
    this.sn.frame = framenr;
    this.sn.frameLength = this.frameLength;
    this.sn.timeTotal = this.timeTotal;
    this.sn.timestep = this.frameLength;
    this.smokeStepNoise(framenr);
  }

  bakeMesh(dir, framenr, volFmt, meshFmt) {
    this.sm.frame = framenr;
    this.sm.frameLength = this.frameLength;
    this.sm.timeTotal = this.timeTotal;
    this.sm.timestep = this.frameLength;
    if (this.using_liquid) {
      this.liquidStepMesh();
      this.liquidSaveMesh(dir, framenr, meshFmt);
      if (this.using_speedvectors) {
        this.liquidSaveMeshVel(dir, framenr, volFmt);
      }
    }
  }

  bakeParticles(dir, framenr, volFmt, resumable) {
    this.sp.frame = framenr;
    this.sp.frameLength = this.frameLength;
    this.sp.timeTotal = this.timeTotal;
    this.sp.timestep = this.frameLength;
    if (this.using_liquid) {
      this.liquidStepParticles();
      this.liquidSaveParticles(dir, framenr, volFmt, resumable);
    }
  }

  bakeGuiding(dir, framenr, volFmt) {
    this.x_guidevel.safeDivide(this.numGuides);
    this.y_guidevel.safeDivide(this.numGuides);
    this.z_guidevel.safeDivide(this.numGuides);
    copyRealToVec3({
      sourceX: this.x_guidevel,
      sourceY: this.y_guidevel,
      sourceZ: this.z_guidevel,
      target: this.guidevelC,
    });
    extrapolateVec3Simple({ vel: this.guidevelC, phi: this.phiGuideIn, distance: 6, inside: true });
    extrapolateVec3Simple({ vel: this.guidevelC, phi: this.phiGuideIn, distance: 3, inside: false });
    resampleVec3ToMac({ source: this.guidevelC, target: this.guidevel_sg });
    this.saveGuiding(dir, framenr, volFmt);
  }

  updateVariables(cfg) {
    this.applyFluidVars(cfg);
    if (this.using_smoke) {
      this.applySmokeVars(cfg);
    }
    if (this.using_liquid) {
      this.applyLiquidVars(cfg);
    }
    if (this.using_guiding) {
      this.applyGuidingVars(cfg);
    }
    if (this.using_noise && this.using_smoke) {
      this.applyNoiseVars(cfg);
      this.applySmokeNoiseVars(cfg);
      this.applyWaveletNoiseParams(cfg);
    }
    if (this.using_sndparts && this.using_liquid) {
      this.applyParticleVars(cfg);
      this.applyLiquidParticleVars(cfg);
    }
    if (this.using_mesh && this.using_liquid) {
      this.applyMeshVars(cfg);
    }
  }

  getPointerHandles(cfg) {
    const liquid = cfg.using_liquid;
    const smoke = cfg.using_smoke;
    const noise = smoke && cfg.using_noise;
    const heat = smoke && cfg.using_heat;
    const colors = smoke && cfg.using_colors;
    const fire = smoke && cfg.using_fire;
    const obstacle = cfg.using_obstacle;
    const guiding = cfg.using_guiding;
    const invel = cfg.using_invel;
    const outflow = cfg.using_outflow;
    const parts = liquid && (cfg.active_drops || cfg.active_bubbles || cfg.active_floats || cfg.active_tracers);
    const mesh = liquid && cfg.using_mesh;
    const meshvel = liquid && mesh && cfg.using_speedvectors;

    const p = (cond, obj) => (cond && obj && obj.__manta_handle ? obj.__manta_handle : 0);

    return {
      flags: p(smoke || liquid, this.flags),
      phi_in: p(smoke || liquid, this.phiIn),
      phi_static_in: p(smoke || liquid, this.phiSIn),
      velocity_x: p(smoke || liquid, this.x_vel),
      velocity_y: p(smoke || liquid, this.y_vel),
      velocity_z: p(smoke || liquid, this.z_vel),
      force_x: p(smoke || liquid, this.x_force),
      force_y: p(smoke || liquid, this.y_force),
      force_z: p(smoke || liquid, this.z_force),
      pressure: p(smoke || liquid, this.pressure),

      phi_out_in: p(outflow, this.phiOutIn),
      phi_out_static_in: p(outflow, this.phiOutSIn),

      phi_obs_in: p(obstacle, this.phiObsIn),
      phi_obs_static_in: p(obstacle, this.phiObsSIn),
      ob_velocity_x: p(obstacle, this.x_obvel),
      ob_velocity_y: p(obstacle, this.y_obvel),
      ob_velocity_z: p(obstacle, this.z_obvel),
      num_obstacle: p(obstacle, this.numObs),

      phi_guide_in: p(guiding, this.phiGuideIn),
      guide_velocity_x: p(guiding, this.x_guidevel),
      guide_velocity_y: p(guiding, this.y_guidevel),
      guide_velocity_z: p(guiding, this.z_guidevel),
      num_guide: p(guiding, this.numGuides),

      in_velocity_x: p(invel, this.x_invel),
      in_velocity_y: p(invel, this.y_invel),
      in_velocity_z: p(invel, this.z_invel),

      density: p(smoke, this.density),
      density_in: p(smoke, this.densityIn),
      shadow: p(smoke, this.shadow),
      emission_in: p(smoke, this.emissionIn),

      heat: p(heat, this.heat),
      heat_in: p(heat, this.heatIn),

      flame: p(fire, this.flame),
      fuel: p(fire, this.fuel),
      react: p(fire, this.react),
      fuel_in: p(fire, this.fuelIn),
      react_in: p(fire, this.reactIn),

      color_r: p(colors, this.color_r),
      color_g: p(colors, this.color_g),
      color_b: p(colors, this.color_b),
      color_r_in: p(colors, this.color_r_in),
      color_g_in: p(colors, this.color_g_in),
      color_b_in: p(colors, this.color_b_in),

      density_high: p(noise, this.density_sn),
      texture_u: p(noise, this.texture_u),
      texture_v: p(noise, this.texture_v),
      texture_w: p(noise, this.texture_w),
      texture_u2: p(noise, this.texture_u2),
      texture_v2: p(noise, this.texture_v2),
      texture_w2: p(noise, this.texture_w2),

      flame_high: p(noise && fire, this.flame_sn),
      fuel_high: p(noise && fire, this.fuel_sn),
      react_high: p(noise && fire, this.react_sn),

      color_r_high: p(noise && colors, this.color_r_sn),
      color_g_high: p(noise && colors, this.color_g_sn),
      color_b_high: p(noise && colors, this.color_b_sn),

      phi: p(liquid, this.phi),
      flip_particle_data: p(liquid, this.pp),
      flip_particle_velocity: p(liquid, this.pVel),

      mesh_nodes: p(mesh, this.mesh_sm),
      mesh_triangles: p(mesh, this.mesh_sm),
      mesh_velocities: p(meshvel, this.mVel_mesh),

      particle_data: p(parts, this.ppSnd_sp),
      particle_velocity: p(parts, this.pVelSnd_pp),
      particle_life: p(parts, this.pLifeSnd_pp),
    };
  }

  destroy() {
    // Clear dicts first
    this.fluid_data_dict_final = {};
    this.fluid_data_dict_resume = {};
    this.fluid_guiding_dict = {};
    this.smoke_data_dict_final = {};
    this.smoke_data_dict_resume = {};
    this.smoke_noise_dict_final = {};
    this.smoke_noise_dict_resume = {};
    this.liquid_data_dict_final = {};
    this.liquid_data_dict_resume = {};
    this.liquid_mesh_dict = {};
    this.liquid_meshvel_dict = {};
    this.liquid_particles_dict_final = {};
    this.liquid_particles_dict_resume = {};

    // 1. Release particle/mesh data children first
    for (let i = this._childHandles.length - 1; i >= 0; i--) {
      this._childHandles[i].release();
    }
    this._childHandles = [];

    // 2. Release grids / particle systems / meshes / noise fields
    for (let i = this._gridHandles.length - 1; i >= 0; i--) {
      this._gridHandles[i].release();
    }
    this._gridHandles = [];

    // 3. Release multigrid & blur precomp while solvers still exist
    if (this.s) {
      try { releaseMG(this.s); } catch (_e) {}
    }
    if (this.sn) {
      try { releaseMG(this.sn); } catch (_e) {}
    }
    try { releaseBlurPrecomp(); } catch (_e) {}

    // 4. Release solvers last
    for (let i = this._solverHandles.length - 1; i >= 0; i--) {
      this._solverHandles[i].release();
    }
    this._solverHandles = [];
    this.s = this.sn = this.sm = this.sp = this.sg = this.sv = null;
  }
}