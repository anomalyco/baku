// The shot review loop of code-mode-shots.js through the harness shell instead of MCP tools:
// ba runs one command per tools.shell call with its params as one JSON line on a quoted
// heredoc (nothing in them is shell-expanded), and baMany runs many in one ba script call.
async function ba(cmd, params = {}) {
  const r = await tools.shell({ command: `ba ${cmd} --json - <<'BA_JSON'\n${JSON.stringify(params)}\nBA_JSON` })
  if (r.outputPath) throw new Error(`${cmd}: output truncated; ask for less (limit, one object)`)
  const reply = JSON.parse(r.output.trim().split("\n").pop())
  if (r.exitCode !== 0) throw Object.assign(new Error(), reply.error, { message: `${reply.error.code}: ${reply.error.message} Fix: ${reply.error.fix_hint}` })
  return reply
}
async function baMany(calls) {
  const rows = calls.map(([cmd, params]) => `rows.push(await ba.${cmd}(${JSON.stringify(params)}))`).join("\n")
  const code = `const rows = []\n${rows}\nreturn rows`
  const r = await tools.shell({ command: `ba script - <<'BA_JS'\n${code}\nBA_JS` })
  if (r.outputPath) throw new Error("script output truncated; ask for less")
  const reply = JSON.parse(r.output.trim().split("\n").pop())
  if (r.exitCode !== 0) throw Object.assign(new Error(), reply.error, { message: `${reply.error.code}: ${reply.error.message} Fix: ${reply.error.fix_hint}` })
  if (!reply.result_file) return reply.result
  // Past 32 KiB the result is in a file.
  const f = await tools.shell({ command: `cat '${reply.result_file}'` })
  if (f.outputPath) throw new Error("result file over the shell's output limit; ask for less")
  return JSON.parse(f.output)
}

const subject = ["Hero"]
await ba("session.reset", {})
// Scene: Cycles on the CPU at 320x180, 4 samples, frames 1-24.
await ba("script.run", { code: `const sc = C.scene
sc.render.engine = 'CYCLES'
sc.cycles.samples = 4
sc.cycles.device = 'CPU'
sc.render.resolution_x = 320
sc.render.resolution_y = 180
sc.render.resolution_percentage = 100
sc.frame_start = 1
sc.frame_end = 24
return true` })
// Ground, Hero and a sun light.
await ba("script.run", { code: `bpy.ops.mesh.primitive_plane_add({size: 20})
C.active_object.name = 'Ground'
bpy.ops.mesh.primitive_cube_add({size: 2, location: [0, 0, 1]})
C.active_object.name = 'Hero'
const sun = D.objects.new('Sun', D.lights.new('Sun', 'SUN'))
C.scene.collection.objects.link(sun)
sun.data.energy = 3
sun.rotation_euler = [40 * Math.PI / 180, 0, 30 * Math.PI / 180]
return true` })
// CamWide frames the move; CamClose starts too close, so the cube leaves its frame.
await ba("script.run", { code: `const wide = D.objects.new('CamWide', D.cameras.new('CamWide'))
C.scene.collection.objects.link(wide)
wide.location = [0, -12, 4]
wide.rotation_euler = Vector([1.5, 0, 1]).sub(wide.location).to_track_quat('-Z', 'Y').to_euler()
const close = D.objects.new('CamClose', D.cameras.new('CamClose'))
C.scene.collection.objects.link(close)
close.location = [0, -4, 1.5]
close.data.lens = 70
close.rotation_euler = Vector([0, 0, 1]).sub(close.location).to_track_quat('-Z', 'Y').to_euler()
C.scene.camera = wide
C.scene.timeline_markers.new('sh010', {frame: 1}).camera = wide
C.scene.timeline_markers.new('sh020', {frame: 13}).camera = close
return true` })
// Keys go through the bpy binding in a script of its own: add the points, write them in
// bulk, update once.
const keyed = await ba("script.run", { code: `const ob = D.objects.get('Hero')
ob.animation_data_create()
ob.animation_data.action = D.actions.new('HeroMove')
const fc = ob.animation_data.action.fcurve_ensure_for_datablock(ob, 'location', {index: 0})
fc.keyframe_points.add(2)
fc.keyframe_points.foreach_set('co', new Float32Array([1, 0, 24, 3]))
fc.update()
return fc.keyframe_points.length` })

const outDir = (await tools.shell({ command: "mktemp -d /tmp/ba-shots-XXXXXX" })).output.trim()
// scene.inspect's shots come from the camera-bound timeline markers.
const scene = await ba("scene.inspect", {})
const shots = scene.shots
const hero = await ba("scene.object_inspect", { name: "Hero" })
const issues = (await ba("scene.validate", {})).issues ?? []
const named = (code) => issues.filter((i) => i.code === code).map((i) => i.object)
const health = { no_material: { items: named("no_material") }, invalid_drivers: { items: named("invalid_driver") } }

const framing = []
for (const shot of shots) {
  const check = async () => {
    const frames = [shot.frame_start, shot.frame_end]
    const projected = await baMany(frames.map((frame) => ["camera.project", { camera: shot.camera, objects: subject, frame }]))
    return projected.map((p, i) => {
      const row = p.objects[0]
      return { frame: frames[i], in_frame: row.in_frame, cropped: row.cropped, visible_fraction: row.visible_fraction }
    })
  }
  const before = await check()
  const failing = before.filter((row) => !row.in_frame || row.cropped.length > 0)
  let fit = null
  if (failing.length > 0) {
    // One framing for both ends of the shot (fill applies to their union).
    const params = { camera: shot.camera, objects: subject, frame_start: shot.frame_start, frame_end: shot.frame_end, frame_step: Math.max(1, shot.frame_end - shot.frame_start), fill: 0.5, apply: true }
    fit = await ba("camera.fit", params)
  }
  framing.push({ shot: shot.name, camera: shot.camera, before, fixed: fit?.applied ?? false, after: fit ? await check() : before })
}

const sheet = await ba("render.contact_sheet", { shots: true, per_shot: 2, preset: "scene", tile_width: 160, tile_height: 90, path: outDir + "/shots.png" })
const job = await ba("render.sequence", { out_dir: outDir + "/seq", frame_start: 1, frame_end: 24, frame_step: 4, background: true })
const done = await ba("job.wait", { job_id: job.job_id, timeout_ms: 300000 })
const status = await ba("job.status", { job_id: job.job_id })
const session = await ba("session.info", {})

return {
  health,
  shots: shots.map((s) => `${s.name} ${s.camera} ${s.frame_start}-${s.frame_end}`),
  framing,
  contact_sheet: { path: sheet.path, tiles_rendered: sheet.cache.tiles_rendered, tiles_reused: sheet.cache.tiles_reused },
  sequence: { state: done.state, frames: done.result?.frames_rendered, out_dir: done.result?.out_dir },
  keyframes: keyed.result,
  hero: hero.type,
  session: session.session_id,
  job: status.state,
}
