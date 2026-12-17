//! Each operation reopens the store: delivery and cache identity must
//! survive the agent that performed the preceding operation.
use ba_supervisor::tasks::{Producer, Store};
use serde_json::json;
use std::fs;
use tear_pbt::prelude::*;

#[tear_pbt::test(profile = "pr")]
fn task_recipe() {
    property(r#gen::tuple((r#gen::u32_range(1..=10000), r#gen::bytes_len(24))), |_, (driver, data)| {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let store = || Store::new(root);
        let wait = || store().wait(&json!({"as":"ink","timeout_ms":0}), &mut || {}).unwrap();
        let card = store().task(&json!({"as":"lead","op":"add","title":"paint","to":"ink"})).unwrap();
        prop_assert_eq!(wait()["tasks"][0]["id"], card["id"]);
        prop_assert_eq!(wait()["timed_out"], true);
        let asset = root.join("plate");
        fs::write(&asset, &data).unwrap();
        let publish = || store().put(&json!({"as":"ink","name":"source","path":asset}), None).unwrap();
        publish();
        let actor = |gpu| Producer::capture(&json!("scene"), &json!(gpu), 1, vec![]).unwrap();
        let query = |name: &str| json!({"as":"ink","name":"print","from":["source"],"path":root.join(name),"recipe":"preview"});
        let mut record = query("first.png");
        let miss = store().put(&record, Some(&actor(0))).unwrap();
        prop_assert_eq!(miss["hit"], false);
        fs::write(root.join("first.png"), &data).unwrap();
        record["record"] = miss["record"].clone();
        store().put(&record, Some(&actor(driver))).unwrap();
        prop_assert_eq!(store().put(&query("other.png"), Some(&actor(driver + 1))).unwrap()["hit"], false);
        prop_assert!(!root.join("other.png").exists());
        prop_assert_eq!(store().put(&query("hit.png"), Some(&actor(driver))).unwrap()["hit"], true);
        prop_assert_eq!(fs::read(root.join("hit.png")).unwrap(), data);
        fs::write(&asset, b"revision").unwrap();
        publish();
        prop_assert_eq!(store().status().unwrap()["stale"], json!(["print"]));
        prop_assert_eq!(store().put(&query("changed.png"), Some(&actor(driver))).unwrap()["hit"], false);
    })
    .runs(6)
    .property_id("P-TASK-1")
    .seed(0x0510_0135)
    .check();
}

/// An old incarnation of the same role must never publish over a repair, and an
/// old approval must never accept a different set of bytes.
#[tear_pbt::test(profile = "pr")]
fn scoped_repair() {
    property(r#gen::tuple((r#gen::u32_range(1..=5), r#gen::bytes_len(32))), |_, (repairs, data)| {
        let dir = tempfile::tempdir().unwrap();
        let store = || Store::new(dir.path());
        let path = dir.path().join("part.glb");
        let task = |args| store().task(&args);
        let id = task(json!({"op":"add","as":"lead","title":"asset","deliver":"part.glb"})).unwrap()["id"].clone();
        let submit = |lease| task(json!({"op":"submit","id":id,"as":"worker","lease":lease,"path":path}));
        let review = |receipt| task(json!({"op":"review","id":id,"as":"lead","receipt":receipt}));
        let mut leases = Vec::new();
        let mut receipts = Vec::new();
        for take in 0..=repairs {
            let claim = task(json!({"op":"claim","id":id,"as":"worker"})).unwrap();
            let lease = claim["handoff"]["lease"].as_u64().unwrap();
            let mut bytes=data.clone();
            bytes.extend(take.to_le_bytes());
            fs::write(&path, &bytes).unwrap();
            for &old in &leases { prop_assert!(submit(old).is_err()); }
            let submitted = submit(lease).unwrap();
            let receipt = submitted["handoff"]["submission"]["receipt"].as_u64().unwrap();
            leases.push(lease);
            fs::remove_file(&path).unwrap();
            for &old in &receipts { prop_assert!(review(old).is_err()); }
            receipts.push(receipt);
            let tasks = [id.as_str().unwrap().to_owned()];
            prop_assert!(store().manifest(&tasks).is_err());
            if take == repairs {
                prop_assert_eq!(review(receipt).unwrap()["state"], "done");
                let manifest=store().manifest(&tasks).unwrap();
                prop_assert_eq!(fs::read(manifest[0]["submission"]["path"].as_str().unwrap()).unwrap(),bytes);
            } else {
                task(json!({"op":"reopen","id":id,"as":"lead","receipt":receipt,"reason":"revise"})).unwrap();
            }
        }
    })
    .runs(12)
    .property_id("P-TASK-2")
    .seed(0x0510_0136)
    .check();
}
