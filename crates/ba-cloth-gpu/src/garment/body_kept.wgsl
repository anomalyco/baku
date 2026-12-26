// Leaves edges and corners that are blunt for every cloth edge out of their tree.
@group(1) @binding(5) var<storage, read> ridges: array<Ridge>;

fn kept(primitive: u32) -> bool {
    return ridges[primitive].sharp_x > 0.;
}