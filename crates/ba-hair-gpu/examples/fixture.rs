//! Self-contained perturbations. Use a calibrated actor export for filming.
use anyhow::{Result, ensure};
use ba_hair_gpu::{POINTS, SEGMENTS};
use serde_json::json;
use std::{
    f32::consts::{PI, TAU},
    io::BufWriter,
};
fn smooth(t: f32) -> f32 {
    let x = t.clamp(0., 1.);
    x * x * (3. - 2. * x)
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let case = args.next().unwrap_or("gust".into());
    let count = args.next().as_deref().unwrap_or("500").parse::<usize>()?;
    ensure!(count >= 1, "invalid guide count");
    ensure!(
        matches!(
            case.as_str(),
            "whip" | "spin" | "coils" | "gust" | "collar" | "hang" | "tie"
        ),
        "expected whip, spin, coils, gust, collar, hang or tie"
    );
    let tied = matches!(case.as_str(), "whip" | "spin" | "tie");
    let coil = case == "coils";
    let hang = case == "hang";
    let mut points = Vec::with_capacity(count * POINTS);
    for i in 0..count {
        let a = i as f32 * 2.399963;
        let r = 0.0101 * ((i as f32 + 0.5) / count as f32).sqrt();
        let length = 0.30 + 0.022 * a.sin();
        for j in 0..POINTS {
            let u = j as f32 / SEGMENTS as f32;
            let p = if coil {
                let phi = a + TAU * 3. * u;
                let radius = 0.0065 + 0.0015 * (a * 2.).sin();
                [
                    0.110 * a.cos() + radius * phi.cos(),
                    0.23 + 0.039 * a.sin() + radius * phi.sin(),
                    0.075 - 0.202 * u,
                ]
            } else if tied {
                let arc = if j <= 15 {
                    0.002 * j as f32
                } else {
                    0.03 + (length - 0.03) * (j - 15) as f32 / 17.
                };
                [r * a.cos(), 0.188 + r * a.sin(), 0.046 - arc]
            } else if hang {
                [0.32 * u, 0., 0.]
            } else {
                let b = (i % 64) as f32 / 31.5 - 1.;
                [0.112 * b, 0.189 + 0.007 * a.sin(), 0.003 - length * u]
            };
            points.push(p);
        }
    }
    let frames:Vec<_>=(0..120).map(|i|{
  let t=i as f32;
  let yaw=match case.as_str(){
   "whip"=>PI*smooth((t-12.)/8.),
   "spin"=>6.*PI*((t-12.)/24.).clamp(0.,1.),
   "collar"=>0.2*(TAU*t/56.).sin(),
   "coils"=>0.38*(t*0.073).sin(),
   _=>0.
  };
  let wind=if case=="gust"{14.*smooth((t-10.)/15.)*(1.-smooth((t-60.)/10.))+2.*smooth((t-60.)/10.)}else{0.};
  let mut spheres=vec![];
  if case=="collar"{
   for sign in [-1.,1.]{
    spheres.push([sign*0.09,0.086+0.0296*(t*0.094).sin(),-0.216+0.038*(1.+(t*0.16).sin()),0.090]);
   }
  }
  json!({"origin":[0.,0.,0.],"rotation":[0.,0.,(yaw*0.5).sin(),(yaw*0.5).cos()],"wind":[wind,0.,0.],"spheres":spheres})
 }).collect();
    let mut packet = json!({"points":points,"frames":frames,"segments":SEGMENTS,"fps":24,"pre":120,"substeps":if tied{36}else{10},"iterations":if tied{26}else{9},"settle":tied,"straight":!coil,"margin":0.0018,"population":50000./count as f32,"viscosity":3.5,"exposure":if hang{0.}else{0.08}});
    if tied {
        packet["tie"] = json!({"center":[0.,0.188,0.046],"radius":0.01055,"angle":65});
    }
    if coil {
        packet["roll"] = json!(0.072);
    }
    serde_json::to_writer(BufWriter::new(std::io::stdout().lock()), &packet)?;
    Ok(())
}
