# Animation

## Keys and interpolation

Blood keys object, light and camera channels directly. Frames are absolute integers from zero; keys interpolate and hold at both ends.

```blood
let lid = s.box("Lid", 0.4, 0.4, 0.1)?.at(0.0, 0.0, 0.5)?
let _ = lid.key_loc(0, 0.0, 0.0, 0.5)?.key_loc(12, 0.0, 0.0, 0.9)?.key_rot(12, 0.0, 0.0, 0.6)?

let key = s.find_light("Key")?
let _ = key.key_energy(0, 140.0)?.key_energy(12, 260.0)?.key_temperature(12, 3400.0)?.interp(.Bezier)?

s.camera_key_loc(0, 1.35, -2.65, 1.35)?
s.camera_key_target(12, 0.0, 0.0, 0.42)?
s.camera_key_lens(12, 55.0)?
s.camera_shutter(0.5)?
```

- Channels: `o.interp(channel, mode)?` takes `0` all, `1` location, `2` rotation, `3` scale, `4` shape keys. Modes are `.Linear`, `.Bezier` (default) and `.Step`; lights use `light.interp(mode)`, cameras `s.camera_interp(mode)`.
- Shape keys: `let lift = p.shape_key("Lift", xyz)?` creates one in basis order; `lift.key(0, 0.0)?.key(12, 1.0)?` keys its weight, `lift.set(0.5)?` sets a static weight and clears its animation. `o.key_shape_key_named(name, frame, value)?` keys by name.
- Camera optics: `s.camera_key_loc/target/lens/dof(...)`, `s.camera_shutter(...)`, `s.camera_ex(baku.CameraEx { ... })?`. `Camera.exposure(0.5)` or `Camera.interval(0.0, 0.5)` sets a per-shot shutter; `Film { shutter: 0.25 }` overrides it, zero inherits it.
- A transform write (`o.at`, `o.rot`, `o.scale`) sets the static pose and is overridden on frames that carry keys. Key the value to keep the change. Call `s.frame(f)?` before measuring anything that depends on animation.
- `s.shot(baku.Shot { frame: 0, name: "Hero", camera })?` cuts on its frame; `s.beat(baku.Beat { frame: 6, name: "Impact" })?` labels one frame. Put `.glide()` on the destination camera to interpolate its pose from the previous shot.

## Keyed render settings

Shutter is a property of the camera and the `Film` you render with. Render each frame with `s.render(film, path, frame)?` (or `s.render_sequence(film, dir, opts)?` for a range); set `s.camera_shutter(...)` or the shot's exposure before the shot's first frame so a cut never shares one shot's shutter with the next.

## Animated shader values

Material writes (`m.set_emission(...)`, `mat.update(...)`, node edits) are static and do not create keys. For time-varying light or colour:

- key a light (`key_energy`, `key_color`, `key_temperature`, `key_spread`) or a camera;
- key a shape key or object transform and read the moving geometry in the shader;
- for per-frame painted variation, write vertex colours with `o.attr_set_colors(...)` / `o.attribute(...)` and read them through an `attribute` node.

One authored value per effect, evaluated at the frame you render.
