// Mushroom A, in 512-box coordinates. The swept foot and liquid dome are
// closed meshes, generated at build time. The cap ink is a second isosurface.
// Colour, blink and the entrance to the tunnel all live on the cap surface.
import { THREE, T, PAL, finish, worldNormal } from './tsl.js';
const { Fn, uniform, vec2, vec3, vec4, float, positionLocal, positionGeometry,
  normalLocal, normalize, mix, smoothstep, length, abs, dot, fwidth, texture } = T;

export const EYE_Y = (256 - 180) / 128;
export const EYE_Z = 0.86 * Math.sqrt(200 ** 2 - (266 - 180) ** 2) / 128;
const TAU = Math.PI * 2;
const sat = n => Math.min(1, Math.max(0, n));
const smooth = x => x*x*(3-2*x);

export function makeMushroom({cap, ink, stem}, spots, portalTexture, idleTexture) {
  const group = new THREE.Group();
  group.name = 'mushroom';
  const contours = [];
  const landing = uniform(0);
  const melt = uniform(new THREE.Vector2());
  const pupil = uniform(new THREE.Vector3(0,0,25));
  const open = uniform(1), opening = uniform(0), shade = uniform(1);
  const view = texture(idleTexture, T.screenUV);

  // The pendant ends translate as a whole so the bulbs stay round. Only
  // their necks stretch. The surrounding cap keeps its printed silhouette.
  const deform = Fn(() => {
    const p = positionLocal;
    const y = float(256).sub(p.y.mul(128));
    const a = smoothstep(285, 381, y).mul(melt.x);
    const b = smoothstep(285, 333, y).mul(melt.y);
    return p.add(vec3(0, T.select(p.x.lessThan(0), a, b).div(128), 0));
  });
  function part(geo, name, fragment, order) {
    const capPart = geo === cap;
    const material = new THREE.MeshBasicNodeMaterial();
    material.fog = false;
    if (capPart) material.positionNode = deform();
    material.fragmentNode = fragment;
    const skin = new THREE.Mesh(geo, material);
    skin.name = name;
    skin.renderOrder = order + 1;
    const outline = new THREE.MeshBasicNodeMaterial();
    outline.fog = false;
    outline.side = THREE.BackSide;
    // Ink around the rim also occludes the top of the stalk.
    outline.depthWrite = true;
    if (capPart) {
      // The necks shorten as the drops retract. Keep the outer contour
      // behind the moving bead even at the shortest point of the cycle.
      outline.depthFunc = THREE.AlwaysDepth;
      outline.depthNode = float(0.9998);
    }
    outline.positionNode = capPart ? deform() : positionLocal.add(normalize(normalLocal).mul(24/128));
    outline.fragmentNode = vec4(PAL.INK, 1);
    const line = new THREE.Mesh(capPart ? ink : geo, outline);
    line.name = name + '_ink';
    line.renderOrder = order;
    contours.push(line);
    group.add(line, skin);
  }

  const key = normalize(vec3(-0.46, 0.50, 0.79));
  // Broad soft light, a warm, narrow edge and a small enamel catchlight.
  function glaze(base, n, strength) {
    const facing = dot(n, key);
    const diffuse = smoothstep(-0.52, 0.91, facing).mul(0.36).add(0.70);
    const gloss = smoothstep(0.84, 1, facing).mul(strength)
      .add(smoothstep(0.987,1,facing).mul(0.20));
    const edge = float(1).sub(smoothstep(0,0.48,n.z)).mul(0.20);
    return mix(base.mul(diffuse), PAL.CREAM, gloss.add(edge));
  }
  part(stem, 'stem', Fn(() => {
    const y = float(256).sub(positionGeometry.y.mul(128));
    const base = mix(PAL.CYAN_A, PAL.CYAN_B, smoothstep(292,450,y));
    const shadow = smoothstep(289,356,y).mul(0.33).add(0.67);
    const color = glaze(base,worldNormal(),0.19).mul(mix(shadow,1,landing.mul(0.78)));
    return vec4(finish(color.mul(shade)),1);
  })(), 1);

  part(cap, 'cap', Fn(() => {
    const p = positionGeometry.xy.mul(vec2(128,-128)).add(256);
    const y = p.y, n = worldNormal();
    const berry = mix(PAL.MAG_A, PAL.MAG_B, smoothstep(150,458,y));
    const enamel = glaze(berry, n, 0.27);
    const print = texture(spots, p.div(512)).a;
    const front = smoothstep(-0.01,0.09,positionGeometry.z);
    const capColor = mix(enamel, PAL.CREAM, print.mul(front));

    // The outer almond is the intersection of two circular arcs spanning
    // x=140..372. Contract the lids towards a single curved seam to blink.
    const e = p.sub(vec2(256,180));
    const aa = fwidth(e.x).add(fwidth(e.y)).mul(0.48).max(0.02);
    const mask = dist => float(1).sub(smoothstep(aa.negate(),aa,dist));
    const seam = float(1).sub(e.x.mul(e.x).div(112*112)).mul(16);
    const v = e.y.sub(seam.mul(float(1).sub(open)));
    const arc = (radius, depth) => length(vec2(e.x, abs(v).add(radius).sub(depth))).sub(radius);
    const outer = mask(arc(140, open.mul(52).add(10)));
    const inner = mask(arc(121, open.mul(43))).mul(smoothstep(0.02,0.11,open));
    const gaze = e.sub(pupil.xy);
    const iris = mask(length(e.sub(pupil.xy.mul(0.35))).sub(47));
    const black = mask(length(gaze).sub(pupil.z));
    const gleam = mask(length(gaze.sub(vec2(13,-13))).sub(9.5));
    const eye = mix(mix(mix(PAL.CREAM,PAL.IRIS,iris),PAL.INK,black),PAL.CREAM,gleam);
    const face = mix(capColor, mix(PAL.INK,eye,inner), outer.mul(front));
    const aperture = mask(length(gaze).sub(pupil.z.mul(opening)))
      .mul(smoothstep(0,0.06,opening)).mul(front).mul(inner);
    return vec4(finish(mix(face.mul(shade),view.rgb,aperture)),1);
  })(), 3);

  // Copy releases one bead, then lets the long neck spring back into shape.
  const dropMat = new THREE.MeshBasicNodeMaterial();
  dropMat.fragmentNode = Fn(() => {
    const n = worldNormal();
    return vec4(mix(PAL.INK,glaze(PAL.MAG_B,n,0.38),smoothstep(0.59,0.69,n.z)),1);
  })();
  const drop = new THREE.Mesh(new THREE.SphereGeometry(0.185,20,14),dropMat);
  drop.visible = false;
  drop.renderOrder = 6;
  group.add(drop);
  let age = 0, hover = 0, blinkAt = 2.5 + Math.random()*2;
  let release = -1, from = 0, recoil = 0;
  const wave = phase => {
    const f = phase - Math.floor(phase);
    return smooth(f < 0.45 ? f / 0.45 : (1-f)/0.55);
  };

  function update(dt, t, state) {
    // Follow the dark-background master: colour right to the edge. The
    // expanded cap ink otherwise paints a dark stripe over the stem joint.
    landing.value = state.landing ? 1 : 0;
    for (const contour of contours) contour.visible = !state.landing;
    const still = state.reduced;
    const idle = still ? 0 : 1-state.still;
    hover += (Number(state.hover)-hover)*Math.min(1,dt*5);
    age += dt*(1+0.6*hover);
    const phase = age/7;
    recoil *= Math.exp(-dt*2.8);
    const amplitude = still ? 0 : state.landing ? 0.12 : 1;
    melt.value.set((46*(1-wave(phase)) + 12*recoil)*amplitude,
                   21*(1-wave(phase+0.37))*amplitude);
    const b = t-blinkAt;
    let lid = 1;
    if (b >= 0) {
      lid = b < 0.10 ? 1-smooth(b/0.10) : smooth(sat((b-0.14)/0.21));
      if (b > 0.35) blinkAt = t+5+Math.random()*2;
    }
    open.value = 1-(1-lid)*idle;
    const follow = idle*Math.min(1, 1/Math.max(0.01,state.pointer.length()));
    const radius = 25 + 8*hover*idle + 8*state.dilate;
    const travel = (41-radius)*follow;
    pupil.value.set(state.pointer.x*travel, -state.pointer.y*travel, radius);
    view.value = state.opening > 0 ? portalTexture : idleTexture;
    opening.value = state.opening;
    shade.value = state.shade;
    if (release >= 0) {
      const f = release += dt;
      const s = (0.72+0.28*smooth(sat(f/0.14))) * (1-smooth(sat((f-0.32)/0.24)));
      drop.visible = !state.landing && f < 0.56;
      drop.position.set(-148/128,from - 0.42*f - 3.1*f*f,47/128);
      drop.scale.set(s,s*(1+0.64*f),s);
      if (!drop.visible) release=-1;
    }
    return 1 + 0.022*Math.sin(TAU*t*115/60/8)*idle;
  }
  function dripFall() {
    if (release >= 0) return;
    from = (256-403+melt.value.x)/128;
    release = 0; recoil = 1;
  }
  function dispose() {
    cap.dispose(); ink.dispose(); stem.dispose(); drop.geometry.dispose();
    for (const mesh of group.children) mesh.material.dispose();
  }
  return { group, update, dripFall, dispose };
}
