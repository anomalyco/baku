const sc = C.scene;

// Base mesh: one small triangle with UVs.
const me = D.meshes.new('TriMesh');
const tri = D.objects.new('Tri', me);
sc.collection.objects.link(tri);
await bulk.mesh_upload({
  object: 'Tri',
  positions: new Float32Array([-0.9, -0.6, 0.0, 0.9, -0.6, 0.0, 0.0, 0.8, 0.0]),
  face_sizes: new Int32Array([3]),
  face_vertices: new Int32Array([0, 1, 2]),
  uvs: new Float32Array([0.0, 0.0, 1.0, 0.0, 0.5, 1.0]),
  uv_name: 'UVMap',
  smooth: false,
});

// Material: Principled BSDF.
const mat = D.materials.new('OracleMat');
mat.use_nodes = true;
const bsdf = mat.node_tree.nodes.get('Principled BSDF');
bsdf.inputs.get('Base Color').default_value = [0.75, 0.30, 0.12, 1.0];
bsdf.inputs.get('Roughness').default_value = 0.35;
bsdf.inputs.get('Metallic').default_value = 0.0;
bsdf.inputs.get('IOR').default_value = 1.5;
if (bsdf.inputs.get('Alpha')) bsdf.inputs.get('Alpha').default_value = 1.0;
if (bsdf.inputs.get('Coat Weight')) bsdf.inputs.get('Coat Weight').default_value = 0.0;
if (bsdf.inputs.get('Transmission Weight')) bsdf.inputs.get('Transmission Weight').default_value = 0.0;
if (bsdf.inputs.get('Emission Strength')) bsdf.inputs.get('Emission Strength').default_value = 0.0;
if (bsdf.inputs.get('Emission Color')) bsdf.inputs.get('Emission Color').default_value = [0, 0, 0, 1];
me.materials.append(mat);

// Camera.
const cam = D.objects.new('Camera', D.cameras.new('Camera'));
sc.collection.objects.link(cam);
cam.location = [0.0, 0.0, 3.0];
cam.rotation_euler = [0,0,0];
cam.data.type = 'PERSP';
cam.data.lens = 40.0;
cam.data.sensor_width = 36.0;
cam.data.sensor_fit = 'AUTO';
cam.data.clip_start = 0.1;
cam.data.clip_end = 1000.0;
sc.camera = cam;

// Point light.
const light = D.objects.new('KeyLight', D.lights.new('KeyLight', 'POINT'));
sc.collection.objects.link(light);
light.location = [1.8, -1.6, 2.8];
light.data.energy = 450.0;
light.data.color = [1.0, 1.0, 1.0];
light.data.shadow_soft_size = 0.0;

// World.
const world = D.worlds.new('OracleWorld');
world.use_nodes = true;
sc.world = world;
const wt = world.node_tree;
const wbg = wt.nodes.get('Background');
wbg.inputs.get('Color').default_value = [0.05, 0.05, 0.05, 1.0];
wbg.inputs.get('Strength').default_value = 1.0;

// Cycles CPU, 64x64, 4 spp, AgX, settings matching ba-cycles-worker.
sc.render.engine = 'CYCLES';
sc.cycles.device = 'CPU';
sc.render.resolution_x = 256;
sc.render.resolution_y = 256;
sc.render.resolution_percentage = 100;
sc.render.dither_intensity = 0.0;
sc.render.film_transparent = false;
sc.render.use_file_extension = false;
sc.cycles.samples = 4;
sc.cycles.seed = 0;
sc.cycles.sampling_pattern = 'BLUE_NOISE';
sc.cycles.use_adaptive_sampling = false;
sc.cycles.use_denoising = false;
sc.cycles.pixel_filter_type = 'BLACKMAN_HARRIS';
sc.cycles.filter_width = 1.5;
sc.cycles.max_bounces = 12;
sc.cycles.diffuse_bounces = 4;
sc.cycles.glossy_bounces = 4;
sc.cycles.transmission_bounces = 12;
sc.cycles.transparent_max_bounces = 8;
sc.cycles.volume_bounces = 0;
sc.cycles.light_sampling_threshold = 0.01;
sc.view_settings.view_transform = 'AgX';
sc.view_settings.look = 'None';
sc.view_settings.exposure = 0.0;
sc.view_settings.gamma = 1.0;
sc.display_settings.display_device = 'sRGB';
sc.render.image_settings.file_format = 'PNG';
sc.render.image_settings.color_mode = 'RGBA';
sc.render.image_settings.color_depth = '8';
sc.render.image_settings.compression = 15;
