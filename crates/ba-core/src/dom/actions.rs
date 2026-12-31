//! Which action an ID's animation data plays.
use super::{Handle, Kind, NativeEngine, Result, ShimError, edit::Key};

/// An action with the handle of the slot an owner plays in it.
pub type BoundAction = (Handle, i32);

fn slot_field(adt: ba_data_abi::blend::Value<'_>) -> &'static str {
    if adt.field("slot_handle").is_some() {
        "slot_handle"
    } else {
        "action_slot_handle"
    }
}

impl NativeEngine {
    /// The action the ID's animation data is bound to, if any.
    pub fn bound_action(&self, owner: Handle) -> Result<Option<BoundAction>> {
        let value = self.value(owner)?;
        let Some(adt) = value.follow("adt").filter(|adt| adt.ty() == "AnimData") else {
            return Ok(None);
        };
        let address = adt.ptr("action");
        let action = self
            .items(Kind::Action)
            .into_iter()
            .find(|action| action.old() == address);
        Ok(action.map(|action| (action, adt.int(slot_field(adt)) as i32)))
    }

    /// Bind the ID's animation data to an action and slot, or to none. The
    /// ID must already have animation data.
    pub fn bind_action(&mut self, owner: Handle, action: Option<BoundAction>) -> Result<()> {
        let value = self.value(owner)?;
        let adt = value
            .follow("adt")
            .filter(|adt| adt.ty() == "AnimData")
            .ok_or_else(|| ShimError::missing("the ID has no animation data"))?;
        let field = slot_field(adt);
        let key = Key::data(owner.key.owner, adt.old());
        let has_slot_name = adt.field("slot_name").is_some();
        let (address, slot, slot_ident) = match action {
            Some((action, slot)) => {
                let act_val = self.value(action)?;
                if act_val.ty() != "bAction" {
                    return Err(ShimError::invalid("expected an action"));
                }
                let ident = if slot != 0 {
                    act_val
                        .pointers("slot_array")
                        .filter_map(|p| self.document().get(p))
                        .find(|s| s.int("handle") == i64::from(slot))
                        .map(|s| s.string("name").to_owned())
                } else {
                    None
                };
                (action.old(), slot, ident)
            }
            None => (0, 0, None),
        };
        self.writable(owner)?;
        self.edit(move |e| {
            e.ptr(key, "action", address)?;
            e.int(key, field, i64::from(slot))?;
            if has_slot_name
                && let Some(ident) = slot_ident
                && !ident.is_empty()
            {
                e.string(key, "slot_name", &ident)?;
            }
            Ok(())
        })
    }
}
