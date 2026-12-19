use ba_geonodes_gpu::*;

/// Blender 5.3 normalized Noise Texture → Math → Combine XYZ → Set Position.
pub fn surface(e: &Engine, mesh: &Mesh) -> Result<Mesh> {
    use FieldExpr::*;
    let noise = Noise3D {
        position: Box::new(Multiply(Box::new(Position), Box::new(Float(2.)))),
        detail: 2,
        roughness: 0.5,
    };
    let wave = Multiply(
        Box::new(Subtract(Box::new(noise), Box::new(Float(0.5)))),
        Box::new(Float(0.5)),
    );
    let offset = CombineXYZ(Box::new(Float(0.)), Box::new(Float(0.)), Box::new(wave));
    set_position(e, mesh, &Position, &offset, &Bool(true))
}
