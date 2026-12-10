/*
 * bpy_extras.object_utils: world_to_camera_view, ported from Blender 5.3's
 * scripts/modules/bpy_extras/object_utils.py (its other functions run operators and are not here).
 */
import { Vector } from "mathutils";

/* The camera-frame coordinates of a world point: (0, 0) bottom left, (1, 1) top right of the
   frame, z the depth on the view axis (negative behind the camera). */
export function world_to_camera_view(scene, obj, coord) {
  const co_local = obj.matrix_world.normalized().inverted().matmul(coord);
  const z = -co_local.z;

  const camera = obj.data;
  let frame = camera.view_frame({ scene }).slice(0, 3);
  if (camera.type !== "ORTHO") {
    if (z === 0.0) {
      return Vector([0.5, 0.5, 0.0]);
    }
    frame = frame.map((v) => v.div(v.z / z).neg());
  }

  const min_x = frame[2].x, max_x = frame[1].x;
  const min_y = frame[1].y, max_y = frame[0].y;

  const x = (co_local.x - min_x) / (max_x - min_x);
  const y = (co_local.y - min_y) / (max_y - min_y);

  return Vector([x, y, z]);
}