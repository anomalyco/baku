ba.session.reset();

// Hollow mug body: outer closed cylinder minus an open-top cavity,
// leaving a 0.12-unit solid bottom and 0.08-unit side walls.
const body = ba.mesh.boolean({
  operation: "difference",
  name: "MugBody",
  base: {
    type: "cylinder",
    radius: 0.45,
    height: 1.0,
    center: [0, 0, 0.5],
    segments: 96
  },
  cutters: [{
    type: "cylinder",
    radius: 0.37,
    height: 1.20,
    center: [0, 0, 0.72],
    segments: 96
  }]
});

// Rounded handle in the XZ plane, overlapping the outer wall by 0.06
// without reaching the cavity (innermost surface x = 0.39 > 0.37).
const handlePrimitive = ba.mesh.torus({
  name: "HandleSource",
  major_radius: 0.18,
  minor_radius: 0.055,
  major_segments: 64,
  minor_segments: 24,
  rotation: [Math.PI / 2, 0, 0],
  location: [0.625, 0, 0.5]
});

const mug = ba.mesh.boolean({
  operation: "union",
  name: "Mug",
  base: "MugBody",
  cutters: ["HandleSource"]
});

// Remove all construction objects so the exported scene contains one mesh.
for (const name of ["HandleSource", "MugBody"]) {
  const obj = D.objects.get(name);
  if (obj) ba.object.remove({ object: name });
}

ba.material.create({
  name: "Stoneware",
  base_color: [0.32, 0.48, 0.44, 1],
  roughness: 0.62,
  metallic: 0.0,
  noise_scale: 18,
  bump_strength: 0.08
});
ba.object.transform({ object: "Mug", material: "Stoneware" });

ba.camera.add({ location: [2.3, -3.0, 1.6], rotation: [1.22, 0, 0.65], lens: 50 });
ba.light.add({ type: "SUN", energy: 3.0, rotation: [0.55, 0.25, -0.4] });

const finalInspect = ba.mesh.inspect({ object: "Mug" });
ba.session.save({ path: "mug.blend" });
ba.export.glb({ path: "mug.glb" });

return { body: body, handle: handlePrimitive, mug: mug, finalInspect: finalInspect };
