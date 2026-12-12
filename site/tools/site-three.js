// Site-only build. All materials are explicit node materials, so the full
// standard-material translation library is needed only by the offline GLB packer.
export {
  AdditiveBlending, AlwaysDepth, BackSide, Box3, BufferAttribute, BufferGeometry, Color, DataTexture,
  DoubleSide, Euler, Group, InstancedBufferAttribute, InstancedMesh, LinearFilter,
  LinearSRGBColorSpace, MathUtils, Matrix3, Matrix4, Mesh, MeshBasicNodeMaterial,
  NoColorSpace, NoToneMapping, PerspectiveCamera, PlaneGeometry, Quaternion, RenderTarget,
  RepeatWrapping, RGBAFormat, RingGeometry, Scene, Sphere, SphereGeometry, Sprite,
  SpriteNodeMaterial, SRGBColorSpace, TextureLoader, UnsignedByteType, Vector2, Vector3,
  WebGPURenderer
} from 'three/src/Three.WebGPU.Nodes.js';
import {
  Fn, abs, acos, asin, atan, attribute, cameraPosition, clamp, cos, dot, exp, float, floor,
  fract, fwidth, length, max, min, mix, mod, normalLocal, normalWorld, normalize, positionGeometry,
  positionLocal, positionWorld, pow, reflect, screenCoordinate, screenSize, screenUV, select, sin,
  smoothstep, sqrt, sRGBTransferOETF, step, texture, uniform, uv, vec2, vec3, vec4
} from 'three/src/Three.TSL.js';
export const TSL = {
  Fn, abs, acos, asin, atan, attribute, cameraPosition, clamp, cos, dot, exp, float, floor,
  fract, fwidth, length, max, min, mix, mod, normalLocal, normalWorld, normalize, positionGeometry,
  positionLocal, positionWorld, pow, reflect, screenCoordinate, screenSize, screenUV, select, sin,
  smoothstep, sqrt, sRGBTransferOETF, step, texture, uniform, uv, vec2, vec3, vec4
};
