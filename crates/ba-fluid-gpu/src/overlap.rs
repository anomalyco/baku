//! CPU source preflight. Support mappings operate in world space, including
//! the actual jet length, the +Y emitter cylinder and the collider's pose.
//! A seven-point centre probe misses a thin door slicing a corner.
use crate::{
    DomainConfig,
    collider::{Collider, ColliderShape},
    emitter::LiquidEmitterShape,
};
use glam::{DQuat, DVec3 as V};

#[derive(Clone, Copy)]
enum Convex {
    Ball(V, f64),
    Cuboid(V, V, DQuat),
    Cylinder(V, V, f64, f64),
    Capsule(V, V, f64),
    Triangle([V; 3]),
}

fn vec(p: [f32; 3]) -> V {
    V::from(p.map(f64::from))
}

impl Convex {
    fn support(self, d: V) -> V {
        match self {
            Self::Ball(c, r) => c + r * d,
            Self::Cuboid(c, h, q) => c + q * ((q.conjugate() * d).signum() * h),
            Self::Cylinder(c, n, r, h) => {
                let axis = d.dot(n);
                c + n * (axis.signum() * h) + (d - n * axis).normalize_or_zero() * r
            }
            Self::Capsule(a, b, r) => {
                if a.dot(d) > b.dot(d) {
                    a + d * r
                } else {
                    b + d * r
                }
            }
            Self::Triangle(v) => v
                .into_iter()
                .max_by(|a, b| a.dot(d).total_cmp(&b.dot(d)))
                .unwrap(),
        }
    }

    /// GJK origin test on the Minkowski difference. Drop a face as
    /// soon as its outer Voronoi region contains the origin. Contact
    /// alone is allowed; undecidable near-degenerate pairs fail closed.
    fn intersects(self, other: Self) -> bool {
        let mut dir = V::X;
        let mut points = [V::ZERO; 4];
        let mut size = 0;
        for _ in 0..48 {
            if dir.length_squared() < 1e-24 {
                return true;
            }
            let d = dir.normalize();
            let a = self.support(d) - other.support(-d);
            if a.dot(d) <= 1e-6 {
                return false;
            }
            points.rotate_right(1);
            points[0] = a;
            size += 1;
            let [_, b, c, e] = points;
            if size == 1 {
                dir = -a;
                continue;
            }
            let ab = b - a;
            if size == 2 {
                dir = ab.cross(-a).cross(ab);
                continue;
            }
            let ac = c - a;
            let normal = ab.cross(ac);
            if size == 3 {
                if normal.cross(ac).dot(-a) > 0.0 {
                    if ac.dot(-a) > 0.0 {
                        points[1] = c;
                        size = 2;
                        dir = ac.cross(-a).cross(ac);
                        continue;
                    }
                } else if ab.cross(normal).dot(-a) <= 0.0 {
                    if normal.dot(-a) > 0.0 {
                        dir = normal;
                    } else {
                        points.swap(1, 2);
                        dir = -normal;
                    }
                    continue;
                }
                size = 2;
                dir = ab.cross(-a).cross(ab);
                continue;
            }
            let mut outside = false;
            for (u, v, opposite) in [(b, c, e), (c, e, b), (e, b, c)] {
                let n = (u - a).cross(v - a);
                let n = if n.dot(opposite - a) > 0.0 { -n } else { n };
                if n.dot(-a) > 0.0 {
                    points[1] = u;
                    points[2] = v;
                    size = 3;
                    dir = n;
                    outside = true;
                    break;
                }
            }
            if !outside {
                return true;
            }
        }
        true
    }
}

// Visit without materialising another copy of a mesh. Enclose curved
// torus arcs by chord capsules with the exact sagitta as a margin.
fn any_part(
    shape: &LiquidEmitterShape,
    domain: &DomainConfig,
    mut hits: impl FnMut(Convex) -> bool,
) -> bool {
    use LiquidEmitterShape as E;
    match *shape {
        E::Sphere { center, radius } => hits(Convex::Ball(vec(center), radius.into())),
        E::Box { min, max } => hits(Convex::Cuboid(
            (vec(min) + vec(max)) * 0.5,
            (vec(max) - vec(min)) * 0.5,
            DQuat::IDENTITY,
        )),
        E::Cylinder {
            center,
            height,
            radius,
        } => hits(Convex::Cylinder(
            vec(center),
            V::Y,
            radius.into(),
            f64::from(height) * 0.5,
        )),
        E::Jet {
            origin,
            direction,
            radius,
        } => {
            let n = vec(direction).normalize();
            let r = f64::from(radius);
            hits(Convex::Cylinder(vec(origin) + n * r, n, r, r))
        }
        E::WallSplat {
            origin,
            target_normal,
            radius,
            ..
        } => hits(Convex::Cylinder(
            vec(origin),
            vec(target_normal).normalize(),
            radius.into(),
            f64::from(domain.voxel_size()) * 0.25,
        )),
        E::CrownRing {
            center,
            major_radius,
            tube_radius,
            ..
        } => {
            let axis = (-vec(domain.gravity)).try_normalize().unwrap_or(V::Z);
            let (u, v) = axis.any_orthonormal_pair();
            let step = std::f64::consts::TAU / 128.0;
            let major = f64::from(major_radius);
            let radius = f64::from(tube_radius) + major * (1.0 - (0.5 * step).cos());
            let point = |i: i32| {
                let t = f64::from(i) * step;
                vec(center) + major * (u * t.cos() + v * t.sin())
            };
            (0..128).any(|i| hits(Convex::Capsule(point(i), point(i + 1), radius)))
        }
        E::MeshSurface {
            ref vertices,
            ref triangles,
        } => triangles
            .iter()
            .any(|t| hits(Convex::Triangle(t.map(|i| vec(vertices[i as usize]))))),
    }
}

pub(super) fn sources(
    a: &LiquidEmitterShape,
    b: &LiquidEmitterShape,
    domain: &DomainConfig,
) -> bool {
    any_part(a, domain, |p| any_part(b, domain, |q| p.intersects(q)))
}

pub(super) fn obstacle(
    source: &LiquidEmitterShape,
    c: &Collider,
    frame: u32,
    domain: &DomainConfig,
) -> bool {
    use ColliderShape as S;
    let pose = c.pose(frame.into(), domain.frame_dt());
    let world = |p: [f32; 3]| pose.world(p.into()).as_dvec3();
    let rotation = pose.rotation.as_dquat().normalize();
    let solid = match c.shape {
        S::Box {
            center,
            half_extents,
        } => Convex::Cuboid(world(center), vec(half_extents), rotation),
        S::Sphere { center, radius } => Convex::Ball(world(center), radius.into()),
        S::Cylinder {
            center,
            radius,
            half_height,
        } => Convex::Cylinder(
            world(center),
            rotation * V::Z,
            radius.into(),
            half_height.into(),
        ),
        S::Capsule { a, b, radius } => Convex::Capsule(world(a), world(b), radius.into()),
        S::Plane { normal, offset } => {
            let n = vec(normal).normalize();
            let p = world((n * f64::from(offset)).as_vec3().to_array());
            let n = rotation * n;
            return any_part(source, domain, |shape| n.dot(shape.support(-n) - p) < -1e-6);
        }
        S::TriangleMesh(ref mesh) => {
            return any_part(source, domain, |shape| {
                let p = shape.support(V::X);
                pose.evaluate(&c.shape, p.as_vec3()).1 < -1e-6
                    || mesh.triangles.iter().any(|t| {
                        shape.intersects(Convex::Triangle(
                            t.map(|i| world(mesh.vertices[i as usize])),
                        ))
                    })
            });
        }
        S::DeformingMesh(ref mesh) => {
            let f = f64::from(frame);
            let (i0, i1, alpha, span) = mesh.interval(f);
            let mut bvh = match crate::collider::DeformingBvh::new_in_domain(
                mesh,
                Some((domain.domain_min, domain.domain_max, 4.0 * domain.voxel_size())),
            ) {
                Ok(bvh) => bvh,
                Err(_) => return false,
            };
            if bvh.is_empty() {
                return false;
            }
            let interval_dt = if span > 0.0 {
                span * domain.frame_dt()
            } else {
                domain.frame_dt()
            };
            bvh.refit_interval(mesh, i0, i1, interval_dt);
            let mut verts = Vec::new();
            mesh.sample_positions_into(f, &mut verts);
            return any_part(source, domain, |shape| {
                let p = shape.support(V::X);
                bvh.evaluate_sdf_at(p.as_vec3().to_array(), alpha).1 < -1e-6
                    || mesh.triangles.iter().any(|t| {
                        shape.intersects(Convex::Triangle(
                            t.map(|i| vec(verts[i as usize])),
                        ))
                    })
            });
        }
    };
    any_part(source, domain, |shape| shape.intersects(solid))
}
