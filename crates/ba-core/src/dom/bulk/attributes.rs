//! Listing a mesh's attributes.

use super::{
    DOMAIN_CORNER, DOMAIN_EDGE, DOMAIN_FACE, DOMAIN_POINT, DT_BOOL, DT_BYTE_COLOR, DT_FLOAT,
    DT_FLOAT_COLOR, DT_FLOAT2, DT_FLOAT3, DT_INT8, DT_INT16_2D, DT_INT32, DT_INT32_2D,
    DT_QUATERNION, collect_attrs, mesh_counts,
};
use crate::dom::{Handle, NativeEngine, Result};

/// One attribute of a mesh, with Blender's names for its domain and its type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshAttributeInfo {
    pub name: String,
    /// `POINT`, `EDGE`, `FACE` or `CORNER`.
    pub domain: &'static str,
    /// `FLOAT`, `INT`, `FLOAT_VECTOR`, `FLOAT_COLOR`, `BYTE_COLOR`, ...
    pub data_type: &'static str,
    /// The elements of its domain the mesh has.
    pub len: usize,
}

impl NativeEngine {
    /// The attributes a mesh (a Mesh, or an Object using one) stores, in stored order. An
    /// attribute on a domain or of a type Blender has no name for is left out.
    pub fn mesh_attributes(&self, h: Handle) -> Result<Vec<MeshAttributeInfo>> {
        let (mesh, _) = self.mesh_and_object(h)?;
        let counts = mesh_counts(mesh)?;
        Ok(collect_attrs(mesh, &counts)?
            .into_iter()
            .filter_map(|attr| {
                let (domain, len) = match attr.domain {
                    DOMAIN_POINT => ("POINT", counts.verts),
                    DOMAIN_EDGE => ("EDGE", counts.edges),
                    DOMAIN_FACE => ("FACE", counts.faces),
                    DOMAIN_CORNER => ("CORNER", counts.corners),
                    _ => return None,
                };
                let data_type = match attr.data_type {
                    DT_BOOL => "BOOLEAN",
                    DT_INT8 => "INT8",
                    DT_INT16_2D => "INT16_2D",
                    DT_INT32 => "INT",
                    DT_INT32_2D => "INT32_2D",
                    DT_FLOAT => "FLOAT",
                    DT_FLOAT2 => "FLOAT2",
                    DT_FLOAT3 => "FLOAT_VECTOR",
                    8 => "FLOAT4X4",
                    DT_BYTE_COLOR => "BYTE_COLOR",
                    DT_FLOAT_COLOR => "FLOAT_COLOR",
                    DT_QUATERNION => "QUATERNION",
                    12 => "STRING",
                    13 => "FLOAT4",
                    _ => return None,
                };
                Some(MeshAttributeInfo {
                    name: attr.name,
                    domain,
                    data_type,
                    len,
                })
            })
            .collect())
    }
}
