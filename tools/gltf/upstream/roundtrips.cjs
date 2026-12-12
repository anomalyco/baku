// Additional, independent validator gate. Keep the reference suites' flags and
// expectations untouched; exercise both containers with asset.export tangents.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { spawnSync } = require("node:child_process");
const validator = require("gltf-validator");

function assets(dir) {
  return fs.readdirSync(dir, { recursive: true })
    .filter((file) => /\.gl(tf|b)$/i.test(file))
    .sort().map((file) => path.join(dir, file));
}

function options(file, suffix) {
  const settings = file.replace(/\.gltf$/, suffix);
  return fs.existsSync(settings) ? JSON.parse(fs.readFileSync(settings, "utf8")) : {};
}

function blender(out) {
  const data = path.resolve(process.env.BLENDER_SRC, "tests/files/io_tests");
  const files = assets(path.join(data, "gltf/roundtrip"));
  assert.equal(files.length, 10);
  const requests = [];
  const outputs = [];
  for (const file of files) {
    for (const [ext, format] of [[".glb", "GLB"], [".gltf", "GLTF_SEPARATE"]]) {
      const name = path.basename(file, ".gltf");
      const dir = path.join(out, name, format);
      fs.mkdirSync(dir, { recursive: true });
      const filepath = path.join(dir, name + ext);
      requests.push(JSON.stringify({
        scene: path.join(data, "empty.blend"),
        import: file,
        options: options(file, ".json"),
        export: { ...options(file, ".export.json"), filepath, export_format: format, export_tangents: true },
      }));
      outputs.push(filepath);
    }
  }
  const result = spawnSync(process.env.BA_GLTF_WRITER, [], {
    input: requests.join("\n") + "\n", encoding: "utf8", maxBuffer: 16 * 1024 * 1024,
  });
  if (result.error) throw result.error;
  assert.equal(result.status, 0, result.stderr);
  return outputs;
}

async function check(label, files) {
  let errors = 0, warnings = 0;
  for (const file of files) {
    const { issues } = await validator.validateBytes(new Uint8Array(fs.readFileSync(file)), {
      uri: path.basename(file),
      externalResourceFunction: async (uri) => {
        const dir = path.dirname(file);
        const resource = path.resolve(dir, decodeURIComponent(uri));
        assert.ok(resource.startsWith(dir + path.sep), `External resource outside ${dir}`);
        return new Uint8Array(fs.readFileSync(resource));
      },
    });
    errors += issues.numErrors;
    warnings += issues.numWarnings;
    if (issues.numErrors) console.error(file, issues.messages.filter((m) => m.severity === 0));
  }
  console.log(`${label}: ${files.length} files, ${errors} errors, ${warnings} warnings`);
  assert.equal(errors, 0);
}

async function main() {
  const [gate, dest] = process.argv.slice(2);
  assert.ok(gate && dest, "Usage: node roundtrips.cjs <upstream-results> <new-directory>");
  const outputs = assets(path.resolve(gate, "addon/roundtrip"));
  for (const ext of [".glb", ".gltf"]) {
    assert.equal(outputs.filter((file) => file.endsWith(ext)).length, 66);
  }
  await check("Khronos roundtrips", outputs);
  const dir = path.resolve(dest);
  fs.mkdirSync(dir);
  await check("Blender roundtrips with tangents", blender(dir));
}
main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
