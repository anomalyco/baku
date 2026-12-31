//! Node-group drivers whose evaluated values are already stored on the
//! node socket defaults. A group with any other animation, or a driver
//! whose target no longer matches its stored default, is declined.

use anyhow::{Result, bail, ensure};
use ba_data_abi::blend::{
    Blend, Value,
    material::{NodeTree, SocketValue},
};

fn idprop(id: Value<'_>, name: &str) -> Option<f64> {
    let root = id.follow("id.properties")?;
    let mut prop = root.field("data.group")?.follow("first");
    while let Some(pv) = prop {
        if pv.string("name") == name {
            let endian = pv.header().endian;
            let u32_of = |field: &str| -> Option<u32> {
                let bytes = pv.field(field)?.bytes();
                Some(endian.u32(bytes.get(..4)?.try_into().ok()?))
            };
            return match pv.int("type") {
                1 => Some(pv.int("data.val") as i32 as f64),
                2 => Some(f32::from_bits(u32_of("data.val")?) as f64),
                8 => {
                    let lo = u32_of("data.val")? as u64;
                    let hi = u32_of("data.val2")? as u64;
                    Some(f64::from_bits((hi << 32) | lo))
                }
                10 => Some(f64::from(pv.int("data.val") != 0)),
                _ => None,
            };
        }
        prop = pv.follow("next");
    }
    None
}

fn parse_data_path(path: &str) -> Option<(String, usize)> {
    let rest = path.strip_prefix("nodes[\"")?;
    let end = rest.find("\"]")?;
    let name = rest[..end].to_owned();
    let rest = rest[end + 2..].strip_prefix(".inputs[")?;
    let end = rest.find("]")?;
    let index = rest[..end].parse().ok()?;
    rest[end + 1..].strip_prefix(".default_value")?;
    Some((name, index))
}

fn property_name(path: &str) -> Option<&str> {
    let p = path.strip_prefix("[\"")?;
    p.strip_suffix("\"]")
}

pub(super) fn validate(file: &Blend<'_>, group: Value<'_>, tree: &NodeTree) -> Result<()> {
    let Some(adt) = group.follow("adt") else {
        return Ok(());
    };
    ensure!(
        adt.ty() == "AnimData"
            && adt.ptr("action") == 0
            && adt.ptr("tmpact") == 0
            && adt.list("nla_tracks").next().is_none(),
        "animated node group"
    );
    for fc in adt.list("drivers") {
        let path = fc.string("rna_path");
        let Some((node_name, input_index)) = parse_data_path(path) else {
            bail!("animated node group");
        };
        ensure!(fc.int("array_index") == 0, "animated node group");
        let Some(driver) = fc.follow("driver") else {
            bail!("animated node group");
        };
        ensure!(driver.int("type") == 1, "animated node group");
        let expr = driver.string("expression").trim();
        let mut vars = driver.list("variables");
        let Some(var) = vars.next() else {
            bail!("animated node group");
        };
        ensure!(vars.next().is_none(), "animated node group");
        let value = if var.string("name") == expr {
            ensure!(
                var.int("type") == 0 && var.int("num_targets") == 1,
                "animated node group"
            );
            let target = var
                .field("targets")
                .and_then(|t| t.at(0))
                .ok_or_else(|| anyhow::anyhow!("animated node group"))?;
            let Some(prop) = property_name(target.string("rna_path")) else {
                bail!("animated node group");
            };
            let Some(id) = target.follow("id") else {
                bail!("animated node group");
            };
            let Some(v) = idprop(id, prop) else {
                bail!("animated node group");
            };
            v as f32
        } else {
            let Ok(v) = expr.parse::<f32>() else {
                bail!("animated node group");
            };
            v
        };
        let Some(node) = tree.nodes.iter().find(|n| n.name == node_name) else {
            bail!("animated node group");
        };
        let Some(socket) = node.inputs.get(input_index) else {
            bail!("animated node group");
        };
        let matches = match (&socket.default, socket.type_code) {
            (SocketValue::Float(v), _) => (*v - value).abs() <= 1e-5,
            (SocketValue::Int(v), _) => *v == value as i32,
            (SocketValue::Bool(v), _) => *v == (value != 0.0),
            _ => false,
        };
        ensure!(matches, "animated node group");
        let _ = file;
    }
    Ok(())
}
