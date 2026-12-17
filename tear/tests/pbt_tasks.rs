//! Each operation reopens the store: delivery and cache identity must
//! survive the agent that performed the preceding operation.
use ba_supervisor::tasks::{Producer, Store};
use serde_json::json;
use std::fs;
use tear_pbt::prelude::*;

fn generated_plan(
    n: usize,
    deps: &[u8],
    parents: &[u8],
) -> (Vec<serde_json::Value>, Vec<Vec<usize>>) {
    let mut items = Vec::new();
    let mut model_needs = Vec::new();
    for i in 0..n {
        let needs: Vec<usize> = (0..i)
            .filter(|j| deps[i] & (1u8 << (*j as u8 % 8)) != 0)
            .collect();
        let mut item = json!({"title": format!("task-{i}"), "to": "ink"});
        if !needs.is_empty() {
            item["needs"] = json!(
                needs
                    .iter()
                    .map(|j| format!("t{}", j + 1))
                    .collect::<Vec<_>>()
            );
        }
        if i > 0 && parents[i] % 2 == 1 {
            let parent = (parents[i] as usize / 2) % i;
            item["parent"] = json!(format!("t{}", parent + 1));
        }
        items.push(item);
        model_needs.push(needs);
    }
    (items, model_needs)
}

fn reference_ready(states: &[&str], needs: &[Vec<usize>]) -> Vec<serde_json::Value> {
    (0..states.len())
        .filter(|&i| states[i] == "open" && needs[i].iter().all(|&need| states[need] == "done"))
        .map(|i| json!(format!("t{}", i + 1)))
        .collect()
}

#[tear_pbt::test(profile = "pr")]
fn task_batch_is_one_atomic_event_matching_individual_adds() {
    property(
        r#gen::tuple((
            r#gen::u32_range(1..=7),
            r#gen::vec(r#gen::u8_range(0..=255), 7),
            r#gen::vec(r#gen::u8_range(0..=255), 7),
        )),
        |_, (n, deps, parents)| {
            let (items, _) = generated_plan(n as usize, &deps, &parents);
            let dir = tempfile::tempdir().unwrap();
            let store = || Store::new(dir.path());
            let added = store()
                .task(&json!({"op": "add-batch", "as": "lead", "tasks": items}))
                .unwrap();
            let cards = added["tasks"].as_array().unwrap();
            prop_assert_eq!(cards.len(), n as usize);
            for (i, card) in cards.iter().enumerate() {
                prop_assert_eq!(card["id"].clone(), json!(format!("t{}", i + 1)));
                prop_assert_eq!(&card["state"], "open");
            }
            let log = dir.path().join("tasks").join("log.jsonl");
            let lines = fs::read_to_string(&log).unwrap().lines().count();
            prop_assert_eq!(lines, 1, "whole batch is one JSONL event");

            // A later invalid item rejects the entire batch and leaves the log untouched.
            let mut bad = items.clone();
            bad.push(json!({"title": "bad", "needs": [format!("t{}", n + 9)]}));
            prop_assert!(
                store()
                    .task(&json!({"op": "add-batch", "as": "lead", "tasks": bad}))
                    .is_err()
            );
            prop_assert_eq!(fs::read_to_string(&log).unwrap().lines().count(), lines);
            let status = store().status().unwrap();
            prop_assert_eq!(status["tasks"].as_array().unwrap().len(), n as usize);

            // One wake event carries every assigned card of the batch.
            let woke = store()
                .wait(&json!({"as": "ink", "timeout_ms": 0}), &mut || {})
                .unwrap();
            prop_assert_eq!(woke["events"].as_array().unwrap().len(), 1);
            prop_assert_eq!(woke["events"][0]["kind"].as_str(), Some("add_batch"));
            prop_assert_eq!(woke["tasks"].as_array().unwrap().len(), n as usize);

            // The same items added one by one produce the same tasks and frontier.
            let one_dir = tempfile::tempdir().unwrap();
            let one = Store::new(one_dir.path());
            for item in &items {
                let mut args = item.clone();
                args["op"] = json!("add");
                args["as"] = json!("lead");
                one.task(&args).unwrap();
            }
            let batch_status = store().status().unwrap();
            let one_status = one.status().unwrap();
            prop_assert_eq!(batch_status["tasks"].clone(), one_status["tasks"].clone());
            prop_assert_eq!(batch_status["ready"].clone(), one_status["ready"].clone());
        },
    )
    .runs(12)
    .property_id("P-TASK-3")
    .seed(0x0510_0137)
    .check();
}

#[tear_pbt::test(profile = "pr")]
fn ready_frontier_is_exact_and_independent_under_transitions() {
    property(
        r#gen::tuple((
            r#gen::u32_range(1..=7),
            r#gen::vec(r#gen::u8_range(0..=255), 7),
            r#gen::vec(r#gen::u8_range(0..=255), 7),
            r#gen::vec(r#gen::u8_range(0..=3), 7),
        )),
        |_, (n, deps, parents, ops)| {
            let n = n as usize;
            let (items, needs) = generated_plan(n, &deps, &parents);
            let dir = tempfile::tempdir().unwrap();
            let store = || Store::new(dir.path());
            store()
                .task(&json!({"op": "add-batch", "as": "lead", "tasks": items}))
                .unwrap();
            let mut states = vec!["open"; n];
            let check = |states: &[&str]| {
                let expected = reference_ready(states, &needs);
                let status = store().status().unwrap();
                prop_assert_eq!(status["ready"].clone(), json!(expected.clone()));
                prop_assert_eq!(
                    store().ready().unwrap()["ready"].clone(),
                    json!(expected.clone())
                );
                // Exactness: each ready item is open with all needs done; no open
                // unblocked task is missing; no two ready tasks need each other.
                for i in 0..n {
                    let ready = expected.contains(&json!(format!("t{}", i + 1)));
                    let should =
                        states[i] == "open" && needs[i].iter().all(|&need| states[need] == "done");
                    prop_assert_eq!(ready, should);
                    if ready {
                        for &other in &needs[i] {
                            prop_assert!(states[other] != "open");
                            prop_assert!(!expected.contains(&json!(format!("t{}", other + 1))));
                        }
                    }
                }
            };
            check(&states);
            for i in 0..n {
                let state = match ops[i] {
                    0 => continue,
                    1 => "done",
                    2 => "cancelled",
                    _ => "blocked",
                };
                store()
                    .task(&json!({
                        "op": "set", "as": "lead", "id": format!("t{}", i + 1), "state": state
                    }))
                    .unwrap();
                states[i] = state;
                check(&states);
            }
        },
    )
    .runs(12)
    .property_id("P-TASK-4")
    .seed(0x0510_0138)
    .check();
}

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
