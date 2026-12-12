// Validate containers, then compare the data a reader sees. Khronos doesn't
// decode either compression extension, so use the upstream WASM decoders too.
const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const validator = require("gltf-validator");
const { decode } = require("fast-png");
const meshopt = require("meshoptimizer/decoder.cjs");
const dir = process.argv[2];
const read = (uri) => fs.readFileSync(path.join(dir, decodeURIComponent(uri)));
const hash = (data) => createHash("sha256").update(data).digest("hex");
const width = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
const types = { 5121: Uint8Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };

async function load(file) {
  const bytes = read(file);
  const { issues } = await validator.validateBytes(new Uint8Array(bytes), {
    uri: file,
    externalResourceFunction: async (uri) => new Uint8Array(read(uri)),
  });
  console.log(`${file}: ${issues.numErrors} errors, ${issues.numWarnings} warnings`);
  assert.equal(issues.numErrors, 0, JSON.stringify(issues.messages.filter((m) => !m.severity)));
  const glb = file.endsWith(".glb");
  const end = glb ? 20 + bytes.readUInt32LE(12) : bytes.length;
  const doc = JSON.parse(bytes.subarray(glb ? 20 : 0, end));
  const bin = glb ? bytes.subarray(end + 8) : read(doc.buffers[0].uri);
  const slice = (v) => bin.subarray(v.byteOffset || 0, (v.byteOffset || 0) + v.byteLength);
  const views = doc.bufferViews.map((v) => {
    const e = v.extensions?.EXT_meshopt_compression;
    if (!e) return slice(v);
    const data = Buffer.alloc(v.byteLength);
    meshopt.decodeGltfBuffer(data, e.count, e.byteStride, slice(e), e.mode, e.filter);
    return data;
  });
  const data = (a, Type, size) => {
    if (a.bufferView === undefined) return new Type(size);
    const v = views[a.bufferView];
    return new Type(v.buffer, v.byteOffset + (a.byteOffset || 0), size);
  };
  const accessors = doc.accessors.map((a) => {
    const Type = types[a.componentType],
      n = width[a.type];
    const array = data(a, Type, n * a.count);
    if (a.sparse) {
      const { indices, values, count } = a.sparse;
      const ids = data(indices, types[indices.componentType], count);
      const delta = data(values, Type, count * n);
      ids.forEach((id, i) => array.set(delta.subarray(i * n, (i + 1) * n), id * n));
    }
    return Array.from({ length: a.count }, (_, i) =>
      Array.from(array.subarray(i * n, (i + 1) * n), (x) =>
        a.normalized ? x / (2 ** (8 * Type.BYTES_PER_ELEMENT) - 1) : x,
      ),
    );
  });
  return { doc, views, accessors };
}

function decodeDraco({ doc, views, accessors }, d) {
  for (const mesh of doc.meshes)
    for (const p of mesh.primitives) {
      const ext = p.extensions?.KHR_draco_mesh_compression;
      assert(ext);
      const input = new d.DecoderBuffer(),
        decoder = new d.Decoder(),
        output = new d.Mesh();
      const bytes = views[ext.bufferView];
      input.Init(new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length), bytes.length);
      const status = decoder.DecodeBufferToMesh(input, output);
      assert(status.ok(), status.error_msg());
      assert.equal(output.num_faces() * 3, doc.accessors[p.indices].count);
      const indices = [],
        face = new d.DracoInt32Array();
      for (let i = 0; i < output.num_faces(); i++) {
        assert(decoder.GetFaceFromMesh(output, i, face));
        for (let j = 0; j < 3; j++) indices.push([face.GetValue(j)]);
      }
      accessors[p.indices] = indices;
      for (const [key, id] of Object.entries(ext.attributes)) {
        const attr = decoder.GetAttributeByUniqueId(output, id),
          data = new d.DracoFloat32Array();
        assert(decoder.GetAttributeFloatForAllPoints(output, attr, data));
        const n = attr.num_components();
        assert.equal(output.num_points(), doc.accessors[p.attributes[key]].count);
        accessors[p.attributes[key]] = Array.from({ length: output.num_points() }, (_, i) =>
          Array.from({ length: n }, (_, j) => data.GetValue(i * n + j)),
        );
        d.destroy(data);
      }
      for (const o of [face, output, decoder, input]) d.destroy(o);
    }
}

function compare(a, b, label, eps = 1e-5) {
  if (typeof a === "number") {
    assert(Math.abs(a - b) <= eps * (1 + Math.abs(b)), `${label}: ${a} vs ${b}`);
  } else if (a && typeof a === "object") {
    assert.deepEqual(Object.keys(a).sort(), Object.keys(b).sort(), label);
    for (const k in a) compare(a[k], b[k], `${label}.${k}`, eps);
  } else assert.equal(a, b, label);
}

// Canonicalize cyclic rotations but not changes in winding. Resolve indices
// before hashing so vertex splitting and primitive order do not affect it.
function triangles({ doc, accessors }, positionsOnly = false) {
  const rows = [];
  for (const node of doc.nodes.filter((n) => n.mesh !== undefined)) {
    for (const p of doc.meshes[node.mesh].primitives) {
      const attrs = positionsOnly ? { POSITION: p.attributes.POSITION } : { ...p.attributes };
      if (!positionsOnly)
        (p.targets || []).forEach((t, i) => {
          for (const [k, v] of Object.entries(t)) attrs[`${i}:${k}`] = v;
        });
      const keys = Object.keys(attrs).sort();
      const vertex = (i) =>
        keys.flatMap((k) => {
          const value = accessors[attrs[k]][i];
          if (k === "COLOR_0" && value.length === 3) return [...value, 1];
          return value;
        });
      const indices = accessors[p.indices].flat();
      for (let i = 0; i < indices.length; i += 3) {
        const tri = indices.slice(i, i + 3).map(vertex);
        const cycle = [0, 1, 2].map((j) => tri.slice(j).concat(tri.slice(0, j)).flat());
        rows.push([node.name, doc.materials?.[p.material]?.name || "", keys, cycle.sort(lex)[0]]);
      }
    }
  }
  return rows.sort((a, b) => String(a.slice(0, 3)).localeCompare(String(b.slice(0, 3))) || lex(a[3], b[3]));
}

function lex(a, b) {
  for (let i = 0; i < a.length; i++)
    if (Math.round(a[i] * 1e4) !== Math.round(b[i] * 1e4)) return a[i] - b[i];
  return 0;
}

const quat = (q) => (q[3] < 0 ? q.map((x) => -x) : q);
function scene({ doc, accessors, views }) {
  const nodes = {},
    materials = {},
    animations = {};
  for (const [id, node] of doc.nodes.entries()) {
    const parent = doc.nodes.find((n) => n.children?.includes(id));
    const skin = doc.skins?.[node.skin],
      light = node.extensions?.KHR_lights_punctual?.light;
    nodes[node.name] = {
      parent: parent?.name,
      translation: node.translation || [0, 0, 0],
      rotation: quat(node.rotation || [0, 0, 0, 1]),
      scale: node.scale || [1, 1, 1],
      camera: doc.cameras?.[node.camera],
      light: doc.extensions?.KHR_lights_punctual?.lights[light],
      joints: skin?.joints.map((i) => doc.nodes[i].name),
      bind: skin && accessors[skin.inverseBindMatrices],
      weights: doc.meshes[node.mesh]?.weights,
      targets: doc.meshes[node.mesh]?.extras?.targetNames,
    };
  }
  for (const m of doc.materials || []) {
    const resolve = (k, v) => {
      if (!k.endsWith("Texture") || v.index === undefined) return v;
      const t = doc.textures[v.index],
        image = doc.images[t.source];
      const png = decode(image.uri ? read(image.uri) : views[image.bufferView]);
      return {
        ...v,
        index: hash(
          png.channels === 3
            ? Buffer.from(Array.from(png.data).flatMap((x, i) => (i % 3 === 2 ? [x, 255] : [x])))
            : png.data,
        ),
        width: png.width,
        height: png.height,
        sampler: doc.samplers?.[t.sampler],
      };
    };
    materials[m.name] = JSON.parse(JSON.stringify(m, resolve));
  }
  for (const clip of doc.animations || [])
    for (const c of clip.channels) {
      const s = clip.samplers[c.sampler],
        name = doc.nodes[c.target.node].name;
      animations[`${clip.name}/${name}/${c.target.path}`] = {
        times: accessors[s.input],
        samples: c.target.path === "rotation" ? accessors[s.output].map(quat) : accessors[s.output],
        interpolation: s.interpolation || "LINEAR",
      };
    }
  return { nodes, materials, animations };
}

async function main() {
  await meshopt.ready;
  for(const file of fs.readdirSync(dir).filter(f=>f.endsWith(".roundtrip.glb"))){
    await load(file);
  }
  const draco = await require("draco3d").createDecoderModule({});
  const files = fs.readdirSync(dir).filter((f) => /\.native\.gl(tf|b)$/.test(f));
  assert(files.length > 0, "no glTF pairs");
  for (const file of files) {
    const a = await load(file),
      b = await load(file.replace(".native.", ".python."));
    const counts = (x) => x.doc.accessors.map((v) => v.count).sort((a, b) => a - b);
    assert.deepEqual(counts(a), counts(b), `${file} accessor counts`);
    compare(scene(a), scene(b), file);
    const ta = triangles(a),
      tb = triangles(b);
    const digest = (rows) =>
      hash(JSON.stringify(rows, (_, v) => (typeof v === "number" ? Math.round(v * 10000) : v)));
    compare(ta, tb, file);
    assert.equal(digest(ta), digest(tb), file);
    console.log(`  ${ta.length} triangles, ${counts(a).length} accessors, hash ${digest(ta)}`);
    if (file.startsWith("selected.")) continue;
    for (const mode of ["meshopt", "draco"]) {
      const coded = await load(file.replace(".native.", `.${mode}.`));
      compare(scene(coded), scene(a), mode);
      if (mode === "draco") {
        decodeDraco(coded, draco);
        // Quantization perturbs the positions. Match each decoded vertex to
        // the nearest source point, then compare the oriented triangles.
        for (const mesh of coded.doc.meshes)
          for (const p of mesh.primitives) {
            const source = a.accessors[p.attributes.POSITION];
            const vertices = coded.accessors[p.attributes.POSITION];
            for (const [i, v] of vertices.entries()) {
              const orig = source.find((q) => q.every((n, j) => Math.abs(n - v[j]) < 0.0002));
              assert(orig, `Draco position ${v} not present in source`);
              if (p.targets) compare(v, source[i], "Draco morph point order", 0.0002);
              v.splice(0, 3, ...orig);
            }
          }
        compare(triangles(coded, true), triangles(a, true), mode);
      } else compare(triangles(coded), ta, mode);
    }
  }
}
main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
