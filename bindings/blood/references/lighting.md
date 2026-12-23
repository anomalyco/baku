# Lighting: separate the jobs

Set exposure and camera first. Turn the key on alone; place the rim from the camera's view so its reflection runs through the action. Add only enough fill to read the shadow side. Compare with fill off. If steel goes gray, move the reflector or darken what the steel sees before raising power.

| Source | Contract |
|---|---|
| `baku.area(watts,side_m)` | Square emitter. Increase size at fixed power to broaden reflections and penumbra. |
| `baku.point(watts,radius_m)` | Local radiant power; distance changes illuminance. |
| `baku.spot(watts,cone_rad,blend)` | Local power with angular falloff. Blend is a fraction. |
| `baku.sun(irradiance,diameter_rad)` | Directional W/m². Use direction and angular size, not distance, to change sunlight. |
| `s.sky(r,g,b)?` | Constant linear background radiance. Keep it low for contrast. |
| `s.atmosphere(elevation,rotation,aerosol,strength)?` | Cycles multiple-scattering daylight (Nishita-style physical sky), angles in radians. |
| `s.hdri(path,strength,rotation)?` | Linear equirectangular HDR/EXR. Rotate about Z in radians to place the bright lobe. |

```blood
s.light(baku.area(320.0,1.8).at(-2.0,-1.2,3.1).look_at(0.0,0.0,0.9).temperature(4300.0))?
s.light(baku.area(180.0,0.9).at(1.5,1.5,2.3).look_at(0.0,0.0,0.8).temperature(7600.0))?
```

The first lamp replaces the default. Kelvin multiplies linear RGB; zero disables tint. Last world call wins. Inspect the frame corners for visible area panels. A glancing backlight against a dark plane reveals fine droplets better than extra frontal fill.
