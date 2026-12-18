// Carreau–Yasuda (a = 2). Use the true strain invariant, not the
// regularized yield rate. Guard the square against overflow.
fn carreau_mu(rate: f32, zero: f32, inf_mu: f32, seconds: f32, n: f32) -> f32 {
  let x = min(rate, 1e19 / max(seconds, 1.0)) * seconds;
  return clamp(inf_mu + (zero - inf_mu) * pow(1.0 + x*x, (n - 1.0)*0.5), inf_mu, zero);
}

// Evaluate before blending: a single active phase must never turn a
// neighbouring Newtonian phase into a shear-thinning fluid. Plastic
// stress is separate from the bounded viscosity.
fn phase_stress(rate: f32, regular: f32, weights: vec4<f32>, mu: vec4<f32>,
                n: vec4<f32>, plastic: vec4<f32>, zero: vec4<f32>,
                inf_mu: vec4<f32>, seconds: vec4<f32>) -> f32 {
  var result = 0.0;
  for (var i = 0u; i < 4u; i++) {
    if (weights[i] > 0.0) {
      var value = 0.0;
      if (seconds[i] > 0.0) {
        value = carreau_mu(rate, zero[i], inf_mu[i], seconds[i], n[i]) + plastic[i]/regular;
      } else {
        value = clamp(mu[i]*pow(regular,n[i]-1.0)+plastic[i]/regular,
                      0.1*mu[i],min(64.0*mu[i]+10.0*plastic[i],1e5));
      }
      result += weights[i]*value;
    }
  }
  return result;
}
