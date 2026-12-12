// SPDX-FileCopyrightText: 2026 Baku contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Liquid FLIP/APIC, viscosity, curvature, meshing, and secondary particle methods
// on FluidDomainSolver: 1:1 port of intern/mantaflow/intern/strings/liquid_script.h.

FluidDomainSolver.prototype.applyLiquidVars = function (cfg) {
  this.narrowBandWidth = 3;
  this.combineBandWidth = this.narrowBandWidth - 1;
  this.adjustedNarrowBandWidth = cfg.particle_band_width;
  this.particleNumber = cfg.particle_number;
  this.minParticles = cfg.particle_minimum;
  this.maxParticles = cfg.particle_maximum;
  this.radiusFactor = cfg.particle_radius;
  this.using_mesh = cfg.using_mesh;
  this.using_final_mesh = cfg.using_improved_mesh;
  this.using_fractions = cfg.using_fractions;
  this.using_apic = cfg.using_apic;
  this.using_viscosity = cfg.using_viscosity;
  this.fracThreshold = cfg.fractions_threshold;
  this.fracDistance = cfg.fractions_distance;
  this.flipRatio = cfg.flip_ratio;
  this.concaveUpper = cfg.mesh_concave_upper;
  this.concaveLower = cfg.mesh_concave_lower;
  this.meshRadiusFactor = cfg.mesh_particle_radius;
  this.smoothenPos = cfg.mesh_smoothen_pos;
  this.smoothenNeg = cfg.mesh_smoothen_neg;
  this.randomness = cfg.particle_randomness;
  this.surfaceTension = cfg.surface_tension;
  this.maxSysParticles = cfg.pp_particle_maximum;
  this.viscosityValue = cfg.viscosity_value;
};

FluidDomainSolver.prototype.applyMeshVars = function (cfg) {
  this.upres_sm = cfg.mesh_scale;
  this.gs_sm = vec3(
    this.upres_sm * this.gs.x,
    this.upres_sm * this.gs.y,
    this.upres_sm * this.gs.z
  );
};

FluidDomainSolver.prototype.applyParticleVars = function (cfg) {
  this.upres_sp = cfg.particle_scale;
  this.gs_sp = vec3(
    this.upres_sp * this.gs.x,
    this.upres_sp * this.gs.y,
    this.upres_sp * this.gs.z
  );
};

FluidDomainSolver.prototype.applyLiquidParticleVars = function (cfg) {
  this.tauMin_wc_sp = cfg.sndparticle_tau_min_wc;
  this.tauMax_wc_sp = cfg.sndparticle_tau_max_wc;
  this.tauMin_ta_sp = cfg.sndparticle_tau_min_ta;
  this.tauMax_ta_sp = cfg.sndparticle_tau_max_ta;
  this.tauMin_k_sp = cfg.sndparticle_tau_min_k;
  this.tauMax_k_sp = cfg.sndparticle_tau_max_k;
  this.k_wc_sp = cfg.sndparticle_k_wc;
  this.k_ta_sp = cfg.sndparticle_k_ta;
  this.k_b_sp = cfg.sndparticle_k_b;
  this.k_d_sp = cfg.sndparticle_k_d;
  this.lMin_sp = cfg.sndparticle_l_min;
  this.lMax_sp = cfg.sndparticle_l_max;
  this.c_s_sp = 0.4;
  this.c_b_sp = 0.77;
  this.pot_radius_sp = cfg.sndparticle_potential_radius;
  this.update_radius_sp = cfg.sndparticle_update_radius;
  this.using_snd_pushout_sp = cfg.sndparticle_boundary_pushout;
};

FluidDomainSolver.prototype.initLiquid = function (cfg) {
  this.applyLiquidVars(cfg);

  this.phiParts = this._trackGrid(this.s.create(LevelsetGrid, { name: NAMES.PHIPARTS }));
  this.phi = this._trackGrid(this.s.create(LevelsetGrid, { name: NAMES.PHI }));
  this.phiTmp = this._trackGrid(this.s.create(LevelsetGrid, { name: NAMES.PHITMP }));
  this.velOld = this._trackGrid(this.s.create(MACGrid, { name: NAMES.VELOLD }));
  this.velParts = this._trackGrid(this.s.create(MACGrid, { name: NAMES.VELPARTS }));
  this.mapWeights = this._trackGrid(this.s.create(MACGrid, { name: NAMES.MAPWEIGHTS }));

  this.pp = this._trackGrid(this.s.create(BasicParticleSystem, { name: NAMES.PARTS }));
  this.pVel = this._trackChild(this.pp.create(PdataVec3, { name: NAMES.PARTSVELOCITY }));

  if (this.using_apic) {
    this.pCx = this._trackChild(this.pp.create(PdataVec3));
    this.pCy = this._trackChild(this.pp.create(PdataVec3));
    this.pCz = this._trackChild(this.pp.create(PdataVec3));
  }

  this.pindex = this._trackGrid(this.s.create(ParticleIndexSystem, { name: NAMES.PINDEX }));
  this.gpi = this._trackGrid(this.s.create(IntGrid, { name: NAMES.GPI }));

  this.liquid_data_dict_final = { pVel: this.pVel, pp: this.pp };
  this.liquid_data_dict_resume = { phiParts: this.phiParts, phi: this.phi, phiTmp: this.phiTmp };

  // liquid_init_phi
  this.phi.initFromFlags(this.flags);
  this.phiIn.initFromFlags(this.flags);
  this.using_liquid = true;
};

FluidDomainSolver.prototype.initMesh = function (cfg) {
  this.applyMeshVars(cfg);
  this.sm = this._trackSolver(createSolver({
    name: "solver_mesh" + this.id,
    gridSize: this.gs_sm,
  }));
  this.using_mesh = true;
};

FluidDomainSolver.prototype.initLiquidMesh = function () {
  this.phiParts_sm = this._trackGrid(this.sm.create(LevelsetGrid, { name: NAMES.PHIPARTS_MESH }));
  this.phi_sm = this._trackGrid(this.sm.create(LevelsetGrid, { name: NAMES.PHI_MESH }));
  this.pp_sm = this._trackGrid(this.sm.create(BasicParticleSystem, { name: NAMES.PP_MESH }));
  this.flags_sm = this._trackGrid(this.sm.create(FlagGrid, { name: NAMES.FLAGS_MESH }));
  this.mesh_sm = this._trackGrid(this.sm.create(Mesh, { name: NAMES.MESH }));

  if (this.using_speedvectors) {
    this.mVel_mesh = this._trackChild(this.mesh_sm.create(MdataVec3, { name: NAMES.VELOCITYVEC_MESH }));
    this.vel_sm = this._trackGrid(this.sm.create(MACGrid, { name: NAMES.VELOCITY_MESH }));
  }

  this.pindex_sm = this._trackGrid(this.sm.create(ParticleIndexSystem, { name: NAMES.PINDEX_MESH }));
  this.gpi_sm = this._trackGrid(this.sm.create(IntGrid, { name: NAMES.GPI_MESH }));

  this.phiParts_sm.setConst(9999);
  this.phi_sm.setConst(9999);

  this.liquid_mesh_dict = { lMesh: this.mesh_sm };
  if (this.using_speedvectors) {
    this.liquid_meshvel_dict = { lVelMesh: this.mVel_mesh };
  }
  this.using_mesh = true;
};

FluidDomainSolver.prototype.initLiquidViscosity = function (cfg) {
  this.gs_sv = vec3(cfg.res_x * 2, cfg.res_y * 2, cfg.res_z * 2);
  this.sv = this._trackSolver(createSolver({
    name: "solver_viscosity" + this.id,
    gridSize: this.gs_sv,
    dim: this.dim,
  }));
  this.volumes = this._trackGrid(this.sv.create(RealGrid));
  this.viscosity = this._trackGrid(this.s.create(RealGrid));
  this.viscosity.setConst(this.viscosityValue);
  this.using_viscosity = true;
};

FluidDomainSolver.prototype.initCurvature = function () {
  this.curvature = this._trackGrid(this.s.create(RealGrid, { name: NAMES.CURVATURE }));
  this.using_diffusion = true;
};

FluidDomainSolver.prototype.initSndParts = function (cfg) {
  this.applyParticleVars(cfg);
  this.sp = this._trackSolver(createSolver({
    name: "solver_particles" + this.id,
    gridSize: this.gs_sp,
  }));
};

FluidDomainSolver.prototype.initLiquidSndParts = function (cfg) {
  this.applyLiquidParticleVars(cfg);

  this.ppSnd_sp = this._trackGrid(this.sp.create(BasicParticleSystem, { name: NAMES.PARTS_PARTICLES }));
  this.pVelSnd_pp = this._trackChild(this.ppSnd_sp.create(PdataVec3, { name: NAMES.PARTSVEL_PARTICLES }));
  this.pForceSnd_pp = this._trackChild(this.ppSnd_sp.create(PdataVec3, { name: NAMES.PARTSFORCE_PARTICLES }));
  this.pLifeSnd_pp = this._trackChild(this.ppSnd_sp.create(PdataReal, { name: NAMES.PARTSLIFE_PARTICLES }));
  this.vel_sp = this._trackGrid(this.sp.create(MACGrid, { name: NAMES.VELOCITY_PARTICLES }));
  this.flags_sp = this._trackGrid(this.sp.create(FlagGrid, { name: NAMES.FLAGS_PARTICLES }));
  this.phi_sp = this._trackGrid(this.sp.create(LevelsetGrid, { name: NAMES.PHI_PARTICLES }));
  this.phiObs_sp = this._trackGrid(this.sp.create(LevelsetGrid, { name: NAMES.PHIOBS_PARTICLES }));
  this.phiOut_sp = this._trackGrid(this.sp.create(LevelsetGrid, { name: NAMES.PHIOUT_PARTICLES }));
  this.normal_sp = this._trackGrid(this.sp.create(VecGrid, { name: NAMES.NORMAL_PARTICLES }));
  this.neighborRatio_sp = this._trackGrid(this.sp.create(RealGrid, { name: NAMES.NEIGHBORRATIO_PARTICLES }));
  this.trappedAir_sp = this._trackGrid(this.sp.create(RealGrid, { name: NAMES.TRAPPEDAIR_PARTICLES }));
  this.waveCrest_sp = this._trackGrid(this.sp.create(RealGrid, { name: NAMES.WAVECREST_PARTICLES }));
  this.kineticEnergy_sp = this._trackGrid(this.sp.create(RealGrid, { name: NAMES.KINETICENERGY_PARTICLES }));

  this.phi_sp.setConst(9999);
  this.phiObs_sp.setConst(9999);
  this.phiOut_sp.setConst(9999);

  this.liquid_particles_dict_final = {
    pVelSnd: this.pVelSnd_pp,
    pLifeSnd: this.pLifeSnd_pp,
    ppSnd: this.ppSnd_sp,
  };
  this.liquid_particles_dict_resume = {
    trappedAir: this.trappedAir_sp,
    waveCrest: this.waveCrest_sp,
    kineticEnergy: this.kineticEnergy_sp,
  };
  this.using_sndparts = true;
};

FluidDomainSolver.prototype.liquidAdaptiveStep = function (framenr) {
  this.s.frame = framenr;
  this.preStep();

  this.flags.initDomain({
    boundaryWidth: this.using_fractions ? 1 : 0,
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

    this.phiObs.floodFill({ boundaryWidth: this.using_fractions ? 2 : 1 });
    extrapolateLsSimple({ phi: this.phiObs, distance: 6, inside: true });
    extrapolateLsSimple({ phi: this.phiObs, distance: 3 });
  }

  this.phiIn.join(this.phiSIn);
  extrapolateLsSimple({ phi: this.phiIn, distance: 6, inside: true });
  extrapolateLsSimple({ phi: this.phiIn, distance: 3 });
  this.phi.join(this.phiIn);

  if (this.using_outflow) {
    this.phiOutIn.join(this.phiOutSIn);
    this.phiOut.join(this.phiOutIn);
  }

  if (this.using_fractions && this.fractions) {
    updateFractions({
      flags: this.flags,
      phiObs: this.phiObs,
      fractions: this.fractions,
      boundaryWidth: this.boundaryWidth,
      fracThreshold: this.fracThreshold,
    });
  }
  setObstacleFlags({
    flags: this.flags,
    phiObs: this.phiObs,
    phiOut: this.phiOut,
    fractions: this.fractions,
    phiIn: this.phiIn,
  });

  if (this.using_obstacle) {
    this.phi.subtract({ o: this.phiObsIn });
  }

  if (this.using_invel) {
    extrapolateVec3Simple({ vel: this.invelC, phi: this.phiIn, distance: 6, inside: true });
    this.pVel.setSource({ grid: this.invelC, isMAC: false });
  } else {
    this.pVel.setSource({ grid: null, isMAC: false });
  }

  this.pp.maxParticles = this.maxSysParticles;
  sampleLevelsetWithParticles({
    phi: this.phiIn,
    flags: this.flags,
    parts: this.pp,
    discretization: this.particleNumber,
    randomness: this.randomness,
  });
  this.flags.updateFromLevelset(this.phi);

  this.liquidStep();

  this.s.step();
  this.postStep();
};

FluidDomainSolver.prototype.liquidStep = function () {
  this.pp.advectInGrid({
    flags: this.flags,
    vel: this.vel,
    integrationMode: IntRK4,
    deleteInObstacle: this.deleteInObstacle,
    stopInObstacle: false,
    skipNew: true,
  });

  if (this.using_obstacle && this.using_fractions && this.fracDistance > 0) {
    pushOutofObs({ parts: this.pp, flags: this.flags, phiObs: this.phiObsIn, thresh: this.fracDistance });
  }
  pushOutofObs({ parts: this.pp, flags: this.flags, phiObs: this.phiObs });

  if (!this.s.timePerFrame) {
    this.phiTmp.copyFrom(this.phi);
    this.velTmp.copyFrom(this.vel);
  }

  advectSemiLagrange({ flags: this.flags, vel: this.vel, grid: this.phi, order: 1 });
  advectSemiLagrange({ flags: this.flags, vel: this.vel, grid: this.vel, order: 2 });

  gridParticleIndex({ parts: this.pp, flags: this.flags, indexSys: this.pindex, index: this.gpi });
  unionParticleLevelset([], {
    parts: this.pp,
    indexSys: this.pindex,
    flags: this.flags,
    index: this.gpi,
    phi: this.phiParts,
    radiusFactor: this.radiusFactor,
  });

  this.phi.addConst(1.0);
  this.phi.join(this.phiParts);
  extrapolateLsSimple({ phi: this.phi, distance: this.narrowBandWidth + 2, inside: true });
  extrapolateLsSimple({ phi: this.phi, distance: 3 });
  this.phi.setBoundNeumann(0);

  if (!this.domainClosed || this.using_outflow) {
    resetOutflow({ flags: this.flags, phi: this.phi, parts: this.pp, index: this.gpi, indexSys: this.pindex });
  }
  this.flags.updateFromLevelset(this.phi);

  if (this.using_apic) {
    apicMapPartsToMAC({
      flags: this.flags,
      vel: this.vel,
      parts: this.pp,
      partVel: this.pVel,
      cpx: this.pCx,
      cpy: this.pCy,
      cpz: this.pCz,
    });
  } else {
    mapPartsToMAC({
      vel: this.velParts,
      flags: this.flags,
      velOld: this.velOld,
      parts: this.pp,
      partVel: this.pVel,
      weight: this.mapWeights,
    });
  }

  extrapolateMACFromWeight({ vel: this.velParts, distance: 2, weight: this.mapWeights });
  combineGridVel({
    vel: this.velParts,
    weight: this.mapWeights,
    combineVel: this.vel,
    phi: this.phi,
    narrowBand: this.combineBandWidth,
    thresh: 0,
  });
  this.velOld.copyFrom(this.vel);

  addGravity({ flags: this.flags, vel: this.vel, gravity: this.gravity, scale: false });
  addForceField({ flags: this.flags, vel: this.vel, force: this.forces });

  extrapolateMACSimple({ flags: this.flags, vel: this.vel, distance: 2, intoObs: this.using_fractions });

  if (this.using_diffusion && this.curvature) {
    const alphaV = this.kinViscosity * this.s.timestep * (this.res * this.res);
    setWallBcs({
      flags: this.flags,
      vel: this.vel,
      obvel: this.using_fractions ? null : this.obvel,
      phiObs: this.phiObs,
      fractions: this.fractions,
    });
    cgSolveDiffusion(this.flags, this.vel, alphaV);
    getLaplacian({ laplacian: this.curvature, grid: this.phi });
    this.curvature.clamp(-1.0, 1.0);
  }

  setWallBcs({
    flags: this.flags,
    vel: this.vel,
    obvel: this.using_fractions ? null : this.obvel,
    phiObs: this.phiObs,
    fractions: this.fractions,
  });
  if (this.using_viscosity && this.viscosity && this.volumes) {
    this.viscosity.setConst(this.viscosityValue);
    applyViscosity({
      flags: this.flags,
      phi: this.phi,
      vel: this.vel,
      volumes: this.volumes,
      viscosity: this.viscosity,
    });
  }

  setWallBcs({
    flags: this.flags,
    vel: this.vel,
    obvel: this.using_fractions ? null : this.obvel,
    phiObs: this.phiObs,
    fractions: this.fractions,
  });

  if (this.using_guiding) {
    PD_fluid_guiding({
      vel: this.vel,
      velT: this.velT,
      flags: this.flags,
      phi: this.phi,
      curv: this.curvature,
      surfTens: this.surfaceTension,
      fractions: this.fractions,
      weight: this.weightGuide,
      blurRadius: this.beta_sg,
      pressure: this.pressure,
      tau: this.tau_sg,
      sigma: this.sigma_sg,
      theta: this.theta_sg,
      zeroPressureFixing: this.domainClosed,
    });
  } else {
    solvePressure({
      flags: this.flags,
      vel: this.vel,
      pressure: this.pressure,
      curv: this.curvature,
      surfTens: this.surfaceTension,
      fractions: this.fractions,
      obvel: this.using_fractions ? this.obvel : null,
      zeroPressureFixing: this.domainClosed,
    });
  }

  extrapolateMACSimple({ flags: this.flags, vel: this.vel, distance: 4, intoObs: this.using_fractions });
  setWallBcs({
    flags: this.flags,
    vel: this.vel,
    obvel: this.using_fractions ? null : this.obvel,
    phiObs: this.phiObs,
    fractions: this.fractions,
  });

  if (!this.using_fractions) {
    extrapolateMACSimple({ flags: this.flags, vel: this.vel });
  }

  this.pVel.setSource({ grid: this.vel, isMAC: true });
  adjustNumber({
    parts: this.pp,
    vel: this.vel,
    flags: this.flags,
    minParticles: this.minParticles,
    maxParticles: this.maxParticles,
    phi: this.phi,
    exclude: this.phiObs,
    radiusFactor: this.radiusFactor,
    narrowBand: this.adjustedNarrowBandWidth,
  });

  if (this.using_apic) {
    apicMapMACGridToParts({
      partVel: this.pVel,
      cpx: this.pCx,
      cpy: this.pCy,
      cpz: this.pCz,
      parts: this.pp,
      vel: this.vel,
      flags: this.flags,
    });
  } else {
    flipVelocityUpdate({
      vel: this.vel,
      velOld: this.velOld,
      flags: this.flags,
      parts: this.pp,
      partVel: this.pVel,
      flipRatio: this.flipRatio,
    });
  }
};

FluidDomainSolver.prototype.liquidStepMesh = function () {
  if (this.upres_sm <= 1) {
    this.phi_sm.copyFrom(this.phi);
  } else {
    interpolateGrid({ target: this.phi_sm, source: this.phi });
  }

  this.pp_sm.readParticles(this.pp);
  gridParticleIndex({ parts: this.pp_sm, flags: this.flags_sm, indexSys: this.pindex_sm, index: this.gpi_sm });

  if (this.using_final_mesh) {
    improvedParticleLevelset([
      this.pp_sm,
      this.pindex_sm,
      this.flags_sm,
      this.gpi_sm,
      this.phiParts_sm,
      this.meshRadiusFactor,
      this.smoothenPos,
      this.smoothenNeg,
      this.concaveLower,
      this.concaveUpper,
    ]);
  } else {
    unionParticleLevelset([
      this.pp_sm,
      this.pindex_sm,
      this.flags_sm,
      this.gpi_sm,
      this.phiParts_sm,
      this.meshRadiusFactor,
    ]);
  }

  this.phi_sm.addConst(1.0);
  this.phi_sm.join(this.phiParts_sm);
  extrapolateLsSimple({ phi: this.phi_sm, distance: this.narrowBandWidth + 2, inside: true });
  extrapolateLsSimple({ phi: this.phi_sm, distance: 3 });
  this.phi_sm.setBoundNeumann(0);

  if (this.using_speedvectors) {
    interpolateMACGrid({ target: this.vel_sm, source: this.vel });
    this.mVel_mesh.setSource({ grid: this.vel_sm, isMAC: true });
  }

  this.phi_sm.setBound({
    value: 0.5,
    boundaryWidth: this.using_fractions ? (this.upres_sm * 2) - 2 : this.upres_sm - 1,
  });
  this.phi_sm.createMesh(this.mesh_sm);
};

FluidDomainSolver.prototype.liquidStepParticles = function () {
  if (this.upres_sp <= 1) {
    this.vel_sp.copyFrom(this.velTmp);
    this.phiObs_sp.copyFrom(this.phiObs);
    this.phi_sp.copyFrom(this.phiTmp);
    this.phiOut_sp.copyFrom(this.phiOut);
  } else {
    interpolateMACGrid({ target: this.vel_sp, source: this.velTmp });
    interpolateGrid({ target: this.phiObs_sp, source: this.phiObs });
    interpolateGrid({ target: this.phi_sp, source: this.phiTmp });
    interpolateGrid({ target: this.phiOut_sp, source: this.phiOut });
  }

  setObstacleFlags({
    flags: this.flags_sp,
    phiObs: this.phiObs_sp,
    phiOut: this.phiOut_sp,
    phiIn: null,
    boundaryWidth: 0,
  });
  this.flags_sp.updateFromLevelset(this.phi_sp);

  flipComputeSecondaryParticlePotentials({
    potTA: this.trappedAir_sp,
    potWC: this.waveCrest_sp,
    potKE: this.kineticEnergy_sp,
    neighborRatio: this.neighborRatio_sp,
    flags: this.flags_sp,
    v: this.vel_sp,
    normal: this.normal_sp,
    phi: this.phi_sp,
    radius: this.pot_radius_sp,
    tauMinTA: this.tauMin_ta_sp,
    tauMaxTA: this.tauMax_ta_sp,
    tauMinWC: this.tauMin_wc_sp,
    tauMaxWC: this.tauMax_wc_sp,
    tauMinKE: this.tauMin_k_sp,
    tauMaxKE: this.tauMax_k_sp,
    scaleFromManta: this.ratioMetersToRes,
  });

  flipSampleSecondaryParticles({
    mode: "single",
    flags: this.flags_sp,
    v: this.vel_sp,
    pts_sec: this.ppSnd_sp,
    v_sec: this.pVelSnd_pp,
    l_sec: this.pLifeSnd_pp,
    lMin: this.lMin_sp,
    lMax: this.lMax_sp,
    potTA: this.trappedAir_sp,
    potWC: this.waveCrest_sp,
    potKE: this.kineticEnergy_sp,
    neighborRatio: this.neighborRatio_sp,
    c_s: this.c_s_sp,
    c_b: this.c_b_sp,
    k_ta: this.k_ta_sp,
    k_wc: this.k_wc_sp,
  });

  flipUpdateSecondaryParticles({
    mode: "linear",
    pts_sec: this.ppSnd_sp,
    v_sec: this.pVelSnd_pp,
    l_sec: this.pLifeSnd_pp,
    f_sec: this.pForceSnd_pp,
    flags: this.flags_sp,
    v: this.vel_sp,
    neighborRatio: this.neighborRatio_sp,
    radius: this.update_radius_sp,
    gravity: this.gravity,
    scale: false,
    k_b: this.k_b_sp,
    k_d: this.k_d_sp,
    c_s: this.c_s_sp,
    c_b: this.c_b_sp,
  });

  if (this.using_snd_pushout_sp) {
    pushOutofObs({ parts: this.ppSnd_sp, flags: this.flags_sp, phiObs: this.phiObs_sp, shift: 1.0 });
  }
  flipDeleteParticlesInObstacle({ pts: this.ppSnd_sp, flags: this.flags_sp });
};

FluidDomainSolver.prototype.liquidLoadData = function (path, framenr, fileFormat, resumable) {
  const dict = resumable
    ? Object.assign({}, this.fluid_data_dict_final, this.fluid_data_dict_resume, this.liquid_data_dict_final, this.liquid_data_dict_resume)
    : Object.assign({}, this.fluid_data_dict_final, this.liquid_data_dict_final);
  this.fileImport(dict, path, framenr, fileFormat, this.file_data);
  copyVec3ToReal({ source: this.vel, targetX: this.x_vel, targetY: this.y_vel, targetZ: this.z_vel });
};

FluidDomainSolver.prototype.liquidLoadMesh = function (path, framenr, fileFormat) {
  this.fileImport(this.liquid_mesh_dict, path, framenr, fileFormat, this.file_mesh);
};

FluidDomainSolver.prototype.liquidLoadMeshVel = function (path, framenr, fileFormat) {
  this.fileImport(this.liquid_meshvel_dict, path, framenr, fileFormat, this.file_meshvel);
};

FluidDomainSolver.prototype.liquidLoadParticles = function (path, framenr, fileFormat, resumable) {
  const dict = resumable
    ? Object.assign({}, this.liquid_particles_dict_final, this.liquid_particles_dict_resume)
    : Object.assign({}, this.liquid_particles_dict_final);
  this.fileImport(dict, path, framenr, fileFormat, this.file_particles);
};

FluidDomainSolver.prototype.liquidSaveData = function (path, framenr, fileFormat, resumable) {
  const dict = resumable
    ? Object.assign({}, this.fluid_data_dict_final, this.fluid_data_dict_resume, this.liquid_data_dict_final, this.liquid_data_dict_resume)
    : Object.assign({}, this.fluid_data_dict_final, this.liquid_data_dict_final);
  this.fileExport(framenr, fileFormat, path, dict, this.file_data);
};

FluidDomainSolver.prototype.liquidSaveMesh = function (path, framenr, fileFormat) {
  this.fileExport(framenr, fileFormat, path, this.liquid_mesh_dict, this.file_mesh);
};

FluidDomainSolver.prototype.liquidSaveMeshVel = function (path, framenr, fileFormat) {
  // Note: stock liquid_save_meshvel intentionally omits file_name so lVelMesh saves per-object.
  this.fileExport(framenr, fileFormat, path, this.liquid_meshvel_dict, null);
};

FluidDomainSolver.prototype.liquidSaveParticles = function (path, framenr, fileFormat, resumable) {
  const dict = resumable
    ? Object.assign({}, this.liquid_particles_dict_final, this.liquid_particles_dict_resume)
    : Object.assign({}, this.liquid_particles_dict_final);
  this.fileExport(framenr, fileFormat, path, dict, this.file_particles);
};