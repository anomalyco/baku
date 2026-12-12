// SPDX-FileCopyrightText: 2026 Baku contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Smoke, fire, heat, color, and wavelet-turbulence noise methods on FluidDomainSolver:
// 1:1 port of intern/mantaflow/intern/strings/smoke_script.h.

FluidDomainSolver.prototype.applySmokeVars = function (cfg) {
  this.preconditioner = PcMGStatic;
  this.using_colors = cfg.using_colors;
  this.using_heat = cfg.using_heat;
  this.using_fire = cfg.using_fire;
  this.using_noise = cfg.using_noise;
  this.vorticity = cfg.vorticity;
  this.buoyancy_dens = cfg.buoyancy_alpha / cfg.domain_size;
  this.buoyancy_heat = cfg.buoyancy_beta / cfg.domain_size;
  this.dissolveSpeed = cfg.dissolve_speed;
  this.using_logdissolve = cfg.using_log_dissolve;
  this.using_dissolve = cfg.using_dissolve;
  this.flameVorticity = cfg.flame_vorticity;
  this.burningRate = cfg.burning_rate;
  this.flameSmoke = cfg.flame_smoke;
  this.ignitionTemp = cfg.ignition_temp;
  this.maxTemp = cfg.max_temp;
  this.flameSmokeColor = vec3(
    cfg.flame_smoke_color_x,
    cfg.flame_smoke_color_y,
    cfg.flame_smoke_color_z
  );
};

FluidDomainSolver.prototype.applyNoiseVars = function (cfg) {
  this.upres_sn = cfg.noise_scale;
  this.gs_sn = vec3(
    this.upres_sn * this.gs.x,
    this.upres_sn * this.gs.y,
    this.upres_sn * this.gs.z
  );
};

FluidDomainSolver.prototype.applySmokeNoiseVars = function (cfg) {
  this.wltStrength = cfg.wlt_str;
  this.uvs = 2;
  this.uvs_offset = vec3(cfg.min_res_x, cfg.min_res_y, cfg.min_res_z);
  this.octaves = this.upres_sn > 1
    ? Math.trunc(Math.log(this.upres_sn) / Math.log(2.0) + 0.5)
    : 1;
};

FluidDomainSolver.prototype.applyWaveletNoiseParams = function (cfg) {
  if (!this.wltnoise_sn) return;
  const inv = 1.0 / cfg.noise_pos_scale;
  this.wltnoise_sn.posScale = vec3(
    Math.trunc(cfg.base_res_x) * inv,
    Math.trunc(cfg.base_res_y) * inv,
    Math.trunc(cfg.base_res_z) * inv
  );
  this.wltnoise_sn.timeAnim = cfg.noise_time_anim;
};

FluidDomainSolver.prototype.initSmoke = function (cfg) {
  this.applySmokeVars(cfg);
  this.shadow = this._trackGrid(this.s.create(RealGrid, { name: NAMES.SHADOW, sparse: false }));
  this.emission = this._trackGrid(this.s.create(RealGrid, { name: NAMES.EMISSION, sparse: true }));
  this.emissionIn = this._trackGrid(this.s.create(RealGrid, { name: NAMES.EMISSIONIN }));
  this.density = this._trackGrid(this.s.create(RealGrid, { name: NAMES.DENSITY, sparse: true }));
  this.densityIn = this._trackGrid(this.s.create(RealGrid, { name: NAMES.DENSITYIN, sparse: true }));
  this.shadow.setConst(-1);
  this.smoke_data_dict_final = { density: this.density, shadow: this.shadow };
  this.smoke_data_dict_resume = { densityIn: this.densityIn, emission: this.emission };
};

FluidDomainSolver.prototype.initNoise = function (cfg) {
  this.applyNoiseVars(cfg);
  this.sn = this._trackSolver(createSolver({
    name: "solver_noise" + this.id,
    gridSize: this.gs_sn,
  }));
};

FluidDomainSolver.prototype.initSmokeNoise = function (cfg) {
  this.applySmokeNoiseVars(cfg);
  this.vel_sn = this._trackGrid(this.sn.create(MACGrid, { name: NAMES.VELOCITY_NOISE }));
  this.density_sn = this._trackGrid(this.sn.create(RealGrid, { name: NAMES.DENSITY_NOISE, sparse: true }));
  this.phiIn_sn = this._trackGrid(this.sn.create(LevelsetGrid, { name: NAMES.PHIIN_NOISE }));
  this.phiOut_sn = this._trackGrid(this.sn.create(LevelsetGrid, { name: NAMES.PHIOUT_NOISE }));
  this.phiObs_sn = this._trackGrid(this.sn.create(LevelsetGrid, { name: NAMES.PHIOBS_NOISE }));
  this.flags_sn = this._trackGrid(this.sn.create(FlagGrid, { name: NAMES.FLAGS_NOISE }));
  this.tmpIn_sn = this._trackGrid(this.sn.create(RealGrid, { name: NAMES.TMPIN_NOISE }));
  this.emissionIn_sn = this._trackGrid(this.sn.create(RealGrid, { name: NAMES.EMISSIONIN_NOISE }));
  this.energy = this._trackGrid(this.s.create(RealGrid, { name: NAMES.ENERGY }));
  this.tmpFlags = this._trackGrid(this.s.create(FlagGrid, { name: NAMES.TMPFLAGS }));
  this.texture_u = this._trackGrid(this.s.create(RealGrid, { name: NAMES.TEXTURE_U }));
  this.texture_v = this._trackGrid(this.s.create(RealGrid, { name: NAMES.TEXTURE_V }));
  this.texture_w = this._trackGrid(this.s.create(RealGrid, { name: NAMES.TEXTURE_W }));
  this.texture_u2 = this._trackGrid(this.s.create(RealGrid, { name: NAMES.TEXTURE_U2 }));
  this.texture_v2 = this._trackGrid(this.s.create(RealGrid, { name: NAMES.TEXTURE_V2 }));
  this.texture_w2 = this._trackGrid(this.s.create(RealGrid, { name: NAMES.TEXTURE_W2 }));
  this.wltnoise_sn = this._trackGrid(this.sn.create(NoiseField, { fixedSeed: 265, loadFromFile: true }));

  this.uvGrid0 = this._trackGrid(this.s.create(VecGrid, { name: NAMES.UV0, sparse: false }));
  this.uvGrid1 = this._trackGrid(this.s.create(VecGrid, { name: NAMES.UV1, sparse: false }));
  resetUvGrid({ target: this.uvGrid0, offset: this.uvs_offset });
  resetUvGrid({ target: this.uvGrid1, offset: this.uvs_offset });

  copyVec3ToReal({
    source: this.uvGrid0,
    targetX: this.texture_u,
    targetY: this.texture_v,
    targetZ: this.texture_w,
  });
  copyVec3ToReal({
    source: this.uvGrid1,
    targetX: this.texture_u2,
    targetY: this.texture_v2,
    targetZ: this.texture_w2,
  });

  this.smoke_noise_dict_final = { density_noise: this.density_sn };
  this.smoke_noise_dict_resume = { uv0_noise: this.uvGrid0, uv1_noise: this.uvGrid1 };

  this.applyWaveletNoiseParams(cfg);
  this.using_noise = true;
};

FluidDomainSolver.prototype.initHeat = function () {
  this._releaseOne(this.heat);
  this._releaseOne(this.heatIn);
  this.heat = this._trackGrid(this.s.create(RealGrid, { name: NAMES.TEMPERATURE, sparse: true }));
  this.heatIn = this._trackGrid(this.s.create(RealGrid, { name: NAMES.TEMPERATUREIN, sparse: true }));
  this.smoke_data_dict_final.heat = this.heat;
  this.smoke_data_dict_resume.heatIn = this.heatIn;
  this.using_heat = true;
};

FluidDomainSolver.prototype.initFire = function () {
  this._releaseOne(this.flame);
  this._releaseOne(this.fuel);
  this._releaseOne(this.react);
  this._releaseOne(this.fuelIn);
  this._releaseOne(this.reactIn);
  this.flame = this._trackGrid(this.s.create(RealGrid, { name: NAMES.FLAME, sparse: true }));
  this.fuel = this._trackGrid(this.s.create(RealGrid, { name: NAMES.FUEL, sparse: true }));
  this.react = this._trackGrid(this.s.create(RealGrid, { name: NAMES.REACT, sparse: true }));
  this.fuelIn = this._trackGrid(this.s.create(RealGrid, { name: NAMES.FUELIN, sparse: true }));
  this.reactIn = this._trackGrid(this.s.create(RealGrid, { name: NAMES.REACTIN, sparse: true }));
  this.smoke_data_dict_final.flame = this.flame;
  this.smoke_data_dict_resume.fuel = this.fuel;
  this.smoke_data_dict_resume.react = this.react;
  this.smoke_data_dict_resume.fuelIn = this.fuelIn;
  this.smoke_data_dict_resume.reactIn = this.reactIn;
  this.using_fire = true;
};

FluidDomainSolver.prototype.initFireHigh = function () {
  this._releaseOne(this.flame_sn);
  this._releaseOne(this.fuel_sn);
  this._releaseOne(this.react_sn);
  this.flame_sn = this._trackGrid(this.sn.create(RealGrid, { name: NAMES.FLAME_NOISE, sparse: true }));
  this.fuel_sn = this._trackGrid(this.sn.create(RealGrid, { name: NAMES.FUEL_NOISE, sparse: true }));
  this.react_sn = this._trackGrid(this.sn.create(RealGrid, { name: NAMES.REACT_NOISE, sparse: true }));
  this.smoke_noise_dict_final.flame_noise = this.flame_sn;
  this.smoke_noise_dict_resume.fuel_noise = this.fuel_sn;
  this.smoke_noise_dict_resume.react_noise = this.react_sn;
  this.using_fire = true;
};

FluidDomainSolver.prototype.initColors = function (cfg) {
  this._releaseOne(this.color_r);
  this._releaseOne(this.color_g);
  this._releaseOne(this.color_b);
  this.color_r = this._trackGrid(this.s.create(RealGrid, { name: NAMES.COLORR, sparse: true }));
  this.color_g = this._trackGrid(this.s.create(RealGrid, { name: NAMES.COLORG, sparse: true }));
  this.color_b = this._trackGrid(this.s.create(RealGrid, { name: NAMES.COLORB, sparse: true }));
  this.color_r_in = this._trackGrid(this.s.create(RealGrid, { name: NAMES.COLORRIN, sparse: true }));
  this.color_g_in = this._trackGrid(this.s.create(RealGrid, { name: NAMES.COLORGIN, sparse: true }));
  this.color_b_in = this._trackGrid(this.s.create(RealGrid, { name: NAMES.COLORBIN, sparse: true }));
  this.smoke_data_dict_final.color_r = this.color_r;
  this.smoke_data_dict_final.color_g = this.color_g;
  this.smoke_data_dict_final.color_b = this.color_b;
  this.smoke_data_dict_resume.color_r_in = this.color_r_in;
  this.smoke_data_dict_resume.color_g_in = this.color_g_in;
  this.smoke_data_dict_resume.color_b_in = this.color_b_in;

  this.color_r.copyFrom(this.density);
  this.color_r.multConst(cfg.color_r);
  this.color_g.copyFrom(this.density);
  this.color_g.multConst(cfg.color_g);
  this.color_b.copyFrom(this.density);
  this.color_b.multConst(cfg.color_b);
  this.using_colors = true;
};

FluidDomainSolver.prototype.initColorsHigh = function (cfg) {
  this._releaseOne(this.color_r_sn);
  this._releaseOne(this.color_g_sn);
  this._releaseOne(this.color_b_sn);
  this.color_r_sn = this._trackGrid(this.sn.create(RealGrid, { name: NAMES.COLORR_NOISE, sparse: true }));
  this.color_g_sn = this._trackGrid(this.sn.create(RealGrid, { name: NAMES.COLORG_NOISE, sparse: true }));
  this.color_b_sn = this._trackGrid(this.sn.create(RealGrid, { name: NAMES.COLORB_NOISE, sparse: true }));
  this.smoke_noise_dict_final.color_r_noise = this.color_r_sn;
  this.smoke_noise_dict_final.color_g_noise = this.color_g_sn;
  this.smoke_noise_dict_final.color_b_noise = this.color_b_sn;

  this.color_r_sn.copyFrom(this.density_sn);
  this.color_r_sn.multConst(cfg.color_r);
  this.color_g_sn.copyFrom(this.density_sn);
  this.color_g_sn.multConst(cfg.color_g);
  this.color_b_sn.copyFrom(this.density_sn);
  this.color_b_sn.multConst(cfg.color_b);
  this.using_colors = true;
};

FluidDomainSolver.prototype.smokeAdaptiveStep = function (framenr) {
  this.s.frame = framenr;
  this.preStep();

  this.flags.initDomain({
    boundaryWidth: 0,
    phiWalls: this.phiObs,
    outflow: this.boundConditions,
  });

  if (this.using_obstacle) {
    extrapolateVec3Simple({ vel: this.obvelC, phi: this.phiObsIn, distance: 6, inside: true });
    extrapolateVec3Simple({ vel: this.obvelC, phi: this.phiObsIn, distance: 3, inside: false });
    resampleVec3ToMac({ source: this.obvelC, target: this.obvel });

    this.phiObsIn.join(this.phiObsSIn);
    this.phiObsIn.floodFill({ boundaryWidth: 1 });
    extrapolateLsSimple({ phi: this.phiObsIn, distance: 6, inside: true });
    extrapolateLsSimple({ phi: this.phiObsIn, distance: 3, inside: false });
    this.phiObs.join(this.phiObsIn);

    this.phiObs.floodFill({ boundaryWidth: 1 });
    extrapolateLsSimple({ phi: this.phiObs, distance: 6, inside: true });
    extrapolateLsSimple({ phi: this.phiObs, distance: 3, inside: false });
  }

  this.phiIn.join(this.phiSIn);
  extrapolateLsSimple({ phi: this.phiIn, distance: 6, inside: true });
  extrapolateLsSimple({ phi: this.phiIn, distance: 3, inside: false });

  if (this.using_outflow) {
    this.phiOutIn.join(this.phiOutSIn);
    this.phiOut.join(this.phiOutIn);
  }

  setObstacleFlags({
    flags: this.flags,
    phiObs: this.phiObs,
    phiOut: this.phiOut,
    phiIn: this.phiIn,
    boundaryWidth: 1,
  });
  this.flags.fillGrid();

  if (!this.s.timePerFrame) {
    this.emission.setConst(0.0);
  }
  this.emission.join(this.emissionIn);

  const emitType = FlagInflow | FlagOutflow;
  applyEmission({ flags: this.flags, target: this.density, source: this.densityIn, emissionTexture: this.emissionIn, type: emitType });

  if (this.using_heat) {
    applyEmission({ flags: this.flags, target: this.heat, source: this.heatIn, emissionTexture: this.emissionIn, type: emitType });
  }
  if (this.using_colors) {
    applyEmission({ flags: this.flags, target: this.color_r, source: this.color_r_in, emissionTexture: this.emissionIn, type: emitType });
    applyEmission({ flags: this.flags, target: this.color_g, source: this.color_g_in, emissionTexture: this.emissionIn, type: emitType });
    applyEmission({ flags: this.flags, target: this.color_b, source: this.color_b_in, emissionTexture: this.emissionIn, type: emitType });
  }
  if (this.using_fire) {
    applyEmission({ flags: this.flags, target: this.fuel, source: this.fuelIn, emissionTexture: this.emissionIn, type: emitType });
    applyEmission({ flags: this.flags, target: this.react, source: this.reactIn, emissionTexture: this.emissionIn, type: emitType });
  }

  if (this.using_fire) {
    this.processBurnStep();
  }
  this.smokeStep();
  if (this.using_fire) {
    this.updateFlameStep();
  }

  this.s.step();
  this.postStep();
};

FluidDomainSolver.prototype.smokeStep = function () {
  this.velTmp.copyFrom(this.vel);
  const dtRatio = this.s.timestep / this.frameLengthUnscaled;

  if (this.using_dissolve) {
    dissolveSmoke({
      flags: this.flags,
      density: this.density,
      heat: this.heat,
      red: this.color_r,
      green: this.color_g,
      blue: this.color_b,
      speed: this.dissolveSpeed,
      logFalloff: this.using_logdissolve,
      dissolveScale: dtRatio,
    });
  }

  advectSemiLagrange({ flags: this.flags, vel: this.vel, grid: this.density, order: 2 });

  if (this.using_heat) {
    advectSemiLagrange({ flags: this.flags, vel: this.vel, grid: this.heat, order: 2 });
  }
  if (this.using_fire) {
    advectSemiLagrange({ flags: this.flags, vel: this.vel, grid: this.fuel, order: 2 });
    advectSemiLagrange({ flags: this.flags, vel: this.vel, grid: this.react, order: 2 });
  }
  if (this.using_colors) {
    advectSemiLagrange({ flags: this.flags, vel: this.vel, grid: this.color_r, order: 2 });
    advectSemiLagrange({ flags: this.flags, vel: this.vel, grid: this.color_g, order: 2 });
    advectSemiLagrange({ flags: this.flags, vel: this.vel, grid: this.color_b, order: 2 });
  }

  advectSemiLagrange({ flags: this.flags, vel: this.vel, grid: this.vel, order: 2 });

  if (!this.domainClosed || this.using_outflow) {
    resetOutflow({ flags: this.flags, real: this.density });
  }

  if (this.using_fire) {
    this.flame.copyFrom(this.fuel);
    this.flame.multConst(this.flameVorticity * dtRatio);
  }
  vorticityConfinement({
    vel: this.vel,
    flags: this.flags,
    strength: this.vorticity * dtRatio,
    strengthCell: this.using_fire ? this.flame : null,
  });

  if (this.using_heat) {
    addBuoyancy({
      flags: this.flags,
      density: this.heat,
      vel: this.vel,
      gravity: this.gravity,
      coefficient: this.buoyancy_heat,
      scale: false,
    });
  }
  addBuoyancy({
    flags: this.flags,
    density: this.density,
    vel: this.vel,
    gravity: this.gravity,
    coefficient: this.buoyancy_dens,
    scale: false,
  });

  addForceField({ flags: this.flags, vel: this.vel, force: this.forces });

  if (this.deleteInObstacle) {
    resetInObstacle({
      flags: this.flags,
      density: this.density,
      vel: this.vel,
      heat: this.heat,
      fuel: this.fuel,
      flame: this.flame,
      red: this.color_r,
      green: this.color_g,
      blue: this.color_b,
    });
  }

  if (this.using_invel) {
    setInitialVelocity({ flags: this.flags, vel: this.vel, invel: this.invelC });
  }

  setWallBcs({
    flags: this.flags,
    vel: this.vel,
    obvel: this.using_obstacle ? this.obvel : null,
  });

  this.preconditioner = (this.using_obstacle && this.obvel.getMax() > 0) ? PcMGDynamic : PcMGStatic;

  if (this.using_guiding) {
    PD_fluid_guiding({
      vel: this.vel,
      velT: this.velT,
      flags: this.flags,
      weight: this.weightGuide,
      blurRadius: this.beta_sg,
      pressure: this.pressure,
      tau: this.tau_sg,
      sigma: this.sigma_sg,
      theta: this.theta_sg,
      preconditioner: this.preconditioner,
      zeroPressureFixing: this.domainClosed,
    });
  } else {
    solvePressure({
      flags: this.flags,
      vel: this.vel,
      pressure: this.pressure,
      preconditioner: this.preconditioner,
      zeroPressureFixing: this.domainClosed,
    });
  }
};

FluidDomainSolver.prototype.processBurnStep = function () {
  processBurn({
    fuel: this.fuel,
    density: this.density,
    react: this.react,
    red: this.color_r,
    green: this.color_g,
    blue: this.color_b,
    heat: this.heat,
    burningRate: this.burningRate,
    flameSmoke: this.flameSmoke,
    ignitionTemp: this.ignitionTemp,
    maxTemp: this.maxTemp,
    flameSmokeColor: this.flameSmokeColor,
  });
};

FluidDomainSolver.prototype.updateFlameStep = function () {
  updateFlame({ react: this.react, flame: this.flame });
};

FluidDomainSolver.prototype.smokeStepNoise = function (framenr) {
  this.sn.frame = framenr;

  copyRealToVec3({ sourceX: this.texture_u, sourceY: this.texture_v, sourceZ: this.texture_w, target: this.uvGrid0 });
  copyRealToVec3({ sourceX: this.texture_u2, sourceY: this.texture_v2, sourceZ: this.texture_w2, target: this.uvGrid1 });

  this.flags_sn.initDomain({ boundaryWidth: 0, phiWalls: this.phiObs_sn, outflow: this.boundConditions });

  const copyOrInterp = (dst, src) => {
    if (this.upres_sn <= 1) dst.copyFrom(src);
    else interpolateGrid({ target: dst, source: src });
  };

  if (this.using_obstacle) {
    copyOrInterp(this.phiIn_sn, this.phiObsIn);
    this.phiObs_sn.join(this.phiIn_sn);
  }
  if (this.using_outflow) {
    copyOrInterp(this.phiOut_sn, this.phiOut);
  }
  copyOrInterp(this.phiIn_sn, this.phiIn);
  if (this.upres_sn <= 1) {
    this.vel_sn.copyFrom(this.velTmp);
  } else {
    interpolateMACGrid({ target: this.vel_sn, source: this.velTmp });
  }

  setObstacleFlags({
    flags: this.flags_sn,
    phiObs: this.phiObs_sn,
    phiOut: this.phiOut_sn,
    phiIn: this.phiIn_sn,
    boundaryWidth: 1,
  });
  this.flags_sn.fillGrid();

  copyOrInterp(this.tmpIn_sn, this.densityIn);
  copyOrInterp(this.emissionIn_sn, this.emission);
  this.tmpIn_sn.multConst(this.upres_sn);
  const emitType = FlagInflow | FlagOutflow;
  applyEmission({ flags: this.flags_sn, target: this.density_sn, source: this.tmpIn_sn, emissionTexture: this.emissionIn_sn, type: emitType });

  if (this.using_colors) {
    copyOrInterp(this.tmpIn_sn, this.color_r_in);
    applyEmission({ flags: this.flags_sn, target: this.color_r_sn, source: this.tmpIn_sn, emissionTexture: this.emissionIn_sn, type: emitType });
    copyOrInterp(this.tmpIn_sn, this.color_g_in);
    applyEmission({ flags: this.flags_sn, target: this.color_g_sn, source: this.tmpIn_sn, emissionTexture: this.emissionIn_sn, type: emitType });
    copyOrInterp(this.tmpIn_sn, this.color_b_in);
    applyEmission({ flags: this.flags_sn, target: this.color_b_sn, source: this.tmpIn_sn, emissionTexture: this.emissionIn_sn, type: emitType });
  }

  if (this.using_fire) {
    copyOrInterp(this.tmpIn_sn, this.fuelIn);
    applyEmission({ flags: this.flags_sn, target: this.fuel_sn, source: this.tmpIn_sn, emissionTexture: this.emissionIn_sn, type: emitType });
    copyOrInterp(this.tmpIn_sn, this.reactIn);
    applyEmission({ flags: this.flags_sn, target: this.react_sn, source: this.tmpIn_sn, emissionTexture: this.emissionIn_sn, type: emitType });
  }

  if (this.using_fire) {
    this.processBurnNoiseStep();
  }
  this.stepNoise();
  if (this.using_fire) {
    this.updateFlameNoiseStep();
  }

  this.sn.step();

  copyVec3ToReal({ source: this.uvGrid0, targetX: this.texture_u, targetY: this.texture_v, targetZ: this.texture_w });
  copyVec3ToReal({ source: this.uvGrid1, targetX: this.texture_u2, targetY: this.texture_v2, targetZ: this.texture_w2 });
};

FluidDomainSolver.prototype.stepNoise = function () {
  if (this.using_dissolve) {
    dissolveSmoke({
      flags: this.flags_sn,
      density: this.density_sn,
      heat: null,
      red: this.color_r_sn,
      green: this.color_g_sn,
      blue: this.color_b_sn,
      speed: this.dissolveSpeed,
      logFalloff: this.using_logdissolve,
      dissolveScale: this.s.timestep / this.frameLengthUnscaled,
    });
  }

  const resetTime = this.sn.timestep * 10.0;
  advectSemiLagrange({ flags: this.flags, vel: this.vel, grid: this.uvGrid0, order: 2 });
  updateUvWeight({ resetTime, index: 0, numUvs: this.uvs, uv: this.uvGrid0, offset: this.uvs_offset });
  advectSemiLagrange({ flags: this.flags, vel: this.vel, grid: this.uvGrid1, order: 2 });
  updateUvWeight({ resetTime, index: 1, numUvs: this.uvs, uv: this.uvGrid1, offset: this.uvs_offset });

  if (!this.domainClosed || this.using_outflow) {
    resetOutflow({ flags: this.flags_sn, real: this.density_sn });
  }

  computeEnergy({ flags: this.flags, vel: this.vel, energy: this.energy });
  this.tmpFlags.copyFrom(this.flags);
  extrapolateSimpleFlags({ flags: this.flags, val: this.tmpFlags, distance: 2, flagFrom: FlagObstacle, flagTo: FlagFluid });
  extrapolateSimpleFlags({ flags: this.tmpFlags, val: this.energy, distance: 6, flagFrom: FlagFluid, flagTo: FlagObstacle });
  computeWaveletCoeffs(this.energy);

  let sStr = 1.0 * this.wltStrength;
  let sPos = 2.0;
  for (let o = 0; o < this.octaves; o++) {
    let uvWeight = getUvWeight(this.uvGrid0);
    applyNoiseVec3({
      flags: this.flags_sn,
      target: this.vel_sn,
      noise: this.wltnoise_sn,
      scale: sStr * uvWeight,
      scaleSpatial: sPos,
      weight: this.energy,
      uv: this.uvGrid0,
    });
    uvWeight = getUvWeight(this.uvGrid1);
    applyNoiseVec3({
      flags: this.flags_sn,
      target: this.vel_sn,
      noise: this.wltnoise_sn,
      scale: sStr * uvWeight,
      scaleSpatial: sPos,
      weight: this.energy,
      uv: this.uvGrid1,
    });
    sStr *= 0.06;
    sPos *= 2.0;
  }

  const substeps = Math.trunc(this.upres_sn);
  for (let substep = 0; substep < substeps; substep++) {
    if (this.using_colors) {
      advectSemiLagrange({ flags: this.flags_sn, vel: this.vel_sn, grid: this.color_r_sn, order: 2 });
      advectSemiLagrange({ flags: this.flags_sn, vel: this.vel_sn, grid: this.color_g_sn, order: 2 });
      advectSemiLagrange({ flags: this.flags_sn, vel: this.vel_sn, grid: this.color_b_sn, order: 2 });
    }
    if (this.using_fire) {
      advectSemiLagrange({ flags: this.flags_sn, vel: this.vel_sn, grid: this.fuel_sn, order: 2 });
      advectSemiLagrange({ flags: this.flags_sn, vel: this.vel_sn, grid: this.react_sn, order: 2 });
    }
    advectSemiLagrange({ flags: this.flags_sn, vel: this.vel_sn, grid: this.density_sn, order: 2 });
  }
};

FluidDomainSolver.prototype.processBurnNoiseStep = function () {
  processBurn({
    fuel: this.fuel_sn,
    density: this.density_sn,
    react: this.react_sn,
    red: this.color_r_sn,
    green: this.color_g_sn,
    blue: this.color_b_sn,
    burningRate: this.burningRate,
    flameSmoke: this.flameSmoke,
    ignitionTemp: this.ignitionTemp,
    maxTemp: this.maxTemp,
    flameSmokeColor: this.flameSmokeColor,
  });
};

FluidDomainSolver.prototype.updateFlameNoiseStep = function () {
  updateFlame({ react: this.react_sn, flame: this.flame_sn });
};

FluidDomainSolver.prototype.smokeLoadData = function (path, framenr, fileFormat, resumable) {
  const dict = resumable
    ? Object.assign({}, this.fluid_data_dict_final, this.fluid_data_dict_resume, this.smoke_data_dict_final, this.smoke_data_dict_resume)
    : Object.assign({}, this.fluid_data_dict_final, this.smoke_data_dict_final);
  this.fileImport(dict, path, framenr, fileFormat, this.file_data);
  copyVec3ToReal({ source: this.vel, targetX: this.x_vel, targetY: this.y_vel, targetZ: this.z_vel });
};

FluidDomainSolver.prototype.smokeLoadNoise = function (path, framenr, fileFormat, resumable) {
  const dict = resumable
    ? Object.assign({}, this.smoke_noise_dict_final, this.smoke_noise_dict_resume)
    : Object.assign({}, this.smoke_noise_dict_final);
  this.fileImport(dict, path, framenr, fileFormat, this.file_noise);
  if (resumable) {
    copyVec3ToReal({ source: this.uvGrid0, targetX: this.texture_u, targetY: this.texture_v, targetZ: this.texture_w });
    copyVec3ToReal({ source: this.uvGrid1, targetX: this.texture_u2, targetY: this.texture_v2, targetZ: this.texture_w2 });
  }
};

FluidDomainSolver.prototype.smokeSaveData = function (path, framenr, fileFormat, resumable) {
  const dict = resumable
    ? Object.assign({}, this.fluid_data_dict_final, this.fluid_data_dict_resume, this.smoke_data_dict_final, this.smoke_data_dict_resume)
    : Object.assign({}, this.fluid_data_dict_final, this.smoke_data_dict_final);
  this.fileExport(framenr, fileFormat, path, dict, this.file_data, true, true, this.density);
};

FluidDomainSolver.prototype.smokeSaveNoise = function (path, framenr, fileFormat, resumable) {
  const dict = resumable
    ? Object.assign({}, this.smoke_noise_dict_final, this.smoke_noise_dict_resume)
    : Object.assign({}, this.smoke_noise_dict_final);
  this.fileExport(framenr, fileFormat, path, dict, this.file_noise, true, true, this.density_sn);
};