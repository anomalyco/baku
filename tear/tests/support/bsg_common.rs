use ba_data_abi::scene_graph::*;

pub fn id(n: u32) -> Id {
    let mut id = [0; 16];
    id[..4].copy_from_slice(&n.to_le_bytes());
    id
}

pub fn grid(side: u32) -> Mesh {
    let mut m = Mesh {
        slots: vec![id(1)],
        ..Default::default()
    };
    let w = side + 1;
    for y in 0..w {
        for x in 0..w {
            m.positions.push([x as f32, y as f32, 0.]);
            if x < side && y < side {
                let i = y * w + x;
                m.indices
                    .extend([[i, i + 1, i + w], [i + w, i + 1, i + w + 1]]);
            }
        }
    }
    m.tri_material.resize(m.indices.len(), 0);
    m.tri_flags.resize(m.indices.len(), 1);
    m
}

pub fn fixture() -> Scene {
    let mut s = Scene::default();
    s.materials
        .insert(id(1), MaterialGraph::principled([0.2, 0.4, 0.6]));
    let cube = Mesh {
        positions: vec![
            [-1., -1., -1.],
            [1., -1., -1.],
            [1., 1., -1.],
            [-1., 1., -1.],
            [-1., -1., 1.],
            [1., -1., 1.],
            [1., 1., 1.],
            [-1., 1., 1.],
        ],
        indices: vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        slots: vec![id(1)],
        tri_material: vec![0; 12],
        tri_flags: vec![14; 12],
        uv: [[0., 0.], [1., 0.], [1., 1.]].repeat(12),
        normals: [
            [0., 0., -1.],
            [0., 0., 1.],
            [0., -1., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [-1., 0., 0.],
        ]
        .into_iter()
        .flat_map(|n| [n; 6])
        .collect(),
        corner_normals: true,
        ..Default::default()
    };
    s.meshes.insert(id(1), cube);
    s.meshes.insert(id(2), grid(8));
    for i in 1..=4 {
        let mut e = Entity::new(id(i));
        if i <= 2 {
            e.geometry = id(i);
        }
        if i == 1 {
            e.name = s.resources.string("Cube 🧊").unwrap();
        }
        if i >= 3 {
            e.transform[11] = 5.;
        }
        s.entities.insert(e.id, e);
    }
    s.cameras.insert(
        id(3),
        Camera {
            entity: id(3),
            projection: 1,
            fit: 0,
            lens_mm: 50.,
            sensor_x_mm: 36.,
            sensor_y_mm: 24.,
            shift_x: 0.,
            shift_y: 0.,
            ortho_scale: 1.,
            near: 0.1,
            far: 1000.,
            focus_m: 10.,
            fstop: 2.8,
            aperture_ratio: 1.,
            blade_rotation: 0.,
            blades: 0,
            options: NULL,
        },
    );
    s.render.camera = id(3);
    s.lights.insert(
        id(4),
        Light {
            entity: id(4),
            kind: 1,
            flags: 0,
            rgb: [1.; 3],
            energy: 50.,
            size_x: 0.,
            size_y: 0.,
            radius: 0.1,
            spot_angle: 1.,
            blend: 0.,
            sun_angle: 0.,
            shader: NULL,
            options: NULL,
        },
    );
    s
}
