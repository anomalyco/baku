//! Results stay valid whatever a file holds: every command of this module is run against
//! documents whose numbers are overwritten, one structure type at a time, with values no
//! property would accept, and against documents whose pointers are rewired so that lists and
//! links lead back into themselves, into each other or into the same records. Every command
//! must answer each of them, in bounded time, with a valid result or a refusal.

use crate::native_core_ops::check_result;
use crate::native_core_ops::testkit::Harness;
use ba_data_abi::blend::Blend;
use ba_core::dom::{Kind, NativeEngine};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::{Duration, Instant};

/// The result of `cmd` must match the command's result schema.
fn assert_valid(h: &Harness, cmd: &str, result: &Value) {
    if let Err(message) = check_result(&h.specs, cmd, result) {
        panic!("{message}");
    }
}

thread_local! {
    /// Where the last panic of a sweep on this thread was raised.
    static RAISED: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Keep a sweep's panics out of the test output, remembering where each was raised.
fn quiet_panics() {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let sweeping = RAISED.with(|raised| {
                let Ok(mut raised) = raised.try_borrow_mut() else {
                    return false;
                };
                let sweeping = raised.is_some();
                if sweeping {
                    *raised = info
                        .location()
                        .map(|at| format!("{}:{}", at.file(), at.line()));
                }
                sweeping
            });
            if !sweeping {
                default(info);
            }
        }));
    });
}

/// Run `f`; a panic becomes its message and where it was raised.
fn caught<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    quiet_panics();
    RAISED.with(|raised| *raised.borrow_mut() = Some(String::new()));
    let outcome = catch_unwind(AssertUnwindSafe(f));
    let at = RAISED
        .with(|raised| raised.borrow_mut().take())
        .unwrap_or_default();
    outcome.map_err(|panic| {
        let message = panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|text| text.to_string()))
            .unwrap_or_default();
        format!("{message} [{at}]")
    })
}

fn patch(h: &mut Harness, field: for<'a> fn(&'a Blend<'static>) -> &'a [u8], value: &[u8]) {
    let file = h.engine.document();
    let at = field(file).as_ptr() as usize - file.as_bytes().as_ptr() as usize;
    let mut stream = file.as_bytes().to_vec();
    stream[at..at + value.len()].copy_from_slice(value);
    h.engine = NativeEngine::from_bytes(&stream).expect("engine");
}

/// A scene with one of everything the engine can author: a mesh with a material, a modifier,
/// custom properties, keys and drivers, a camera with depth of field, a light with a
/// constraint, a parented empty in its own collection, an armature with two bones, a floor
/// and an image without a file.
fn everything() -> Harness {
    let mut h = Harness::factory();
    let engine = &mut h.engine;
    let cube = engine.find(Kind::Object, "Cube").expect("cube");
    let light = engine.find(Kind::Object, "Light").expect("light");
    let scene = engine.active_scene().expect("scene");
    let master = engine
        .ptr(scene, "master_collection")
        .expect("master")
        .expect("master collection");

    let pin = engine.create_object("Pin", None).expect("pin");
    engine.set_ptr(pin, "parent", Some(cube)).expect("parent");
    engine
        .idprop_set(pin, "anchor", json!([1.0, 2.0, 3.0]))
        .expect("anchor");
    let props = engine
        .create(Kind::Collection, "Props")
        .expect("collection");
    engine.link_child(master, props).expect("child");
    engine.link_object(props, pin).expect("link");

    let armature = engine.create(Kind::Armature, "Arm").expect("armature");
    let root = engine
        .create_bone(armature, "Root", [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], None)
        .expect("bone");
    engine
        .create_bone(
            armature,
            "Tip",
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 2.0],
            Some(root),
        )
        .expect("bone");
    let rig = engine.create_object("Rig", Some(armature)).expect("rig");

    let floor = engine.create(Kind::Mesh, "Floor").expect("mesh");
    engine.create_object("Floor", Some(floor)).expect("floor");
    engine
        .mesh_upload(
            "Floor",
            &[
                -5.0, -5.0, -1.0, 5.0, -5.0, -1.0, 5.0, 5.0, -1.0, -5.0, 5.0, -1.0,
            ],
            &[0, 1, 2, 3],
            &[4],
            false,
        )
        .expect("upload");

    let material = engine.create(Kind::Material, "Paint").expect("material");
    engine.append_material(cube, material).expect("slot");
    let tree = engine.ensure_node_tree(material, "Paint").expect("tree");
    engine
        .create_node(tree, "ShaderNodeValue", "Level")
        .expect("node");
    engine
        .create_modifier(cube, "DISPLACE", "Push")
        .expect("modifier");
    let follow = engine
        .create_constraint(light, "COPY_LOCATION", "Follow")
        .expect("constraint");
    engine.set_ptr(follow, "target", Some(pin)).expect("target");

    engine
        .idprop_set(cube, "lift", json!(0.5))
        .expect("property");
    engine
        .idprop_set(cube, "arr", json!([1.0, 2.0]))
        .expect("property");
    engine
        .idprop_set(cube, "count", json!(3))
        .expect("property");
    engine
        .idprop_set(cube, "label", json!("box"))
        .expect("property");
    engine
        .idprop_set(cube, "empty", Value::Null)
        .expect("property");
    engine
        .idprop_set(scene, "cycles", json!({"samples": 64.0}))
        .expect("property");

    engine
        .keyframe_insert(cube, "location", 0, Some(1.0))
        .expect("key");
    engine
        .keyframe_insert(cube, "location", 0, Some(9.0))
        .expect("key");
    engine
        .keyframe_insert(cube, "scale", 1, Some(4.0))
        .expect("key");
    let lift = engine.driver_add(cube, "location", 2).expect("driver")[0];
    let variable = engine.driver_variable_add(lift, "lift").expect("variable");
    engine
        .driver_set_target(variable, 0, Some(cube), "[\"lift\"]")
        .expect("target");
    engine
        .driver_set_expression(lift, "lift * 2 + 1")
        .expect("expression");
    let turn = engine
        .driver_add(cube, "rotation_euler", 2)
        .expect("driver")[0];
    let variable = engine.driver_variable_add(turn, "rx").expect("variable");
    engine.driver_set_variable_type(variable, 3).expect("type");
    engine
        .driver_set_target_id(variable, 0, Some(rig))
        .expect("target");
    engine
        .driver_set_expression(turn, "rx")
        .expect("expression");
    let bone = engine
        .driver_add(rig, "pose.bones[\"Root\"].location", 0)
        .expect("driver")[0];
    engine
        .driver_set_expression(bone, "0.5")
        .expect("expression");

    let image = engine.create(Kind::Image, "Label").expect("image");
    let missing = h.path("label.png");
    h.engine.set_image_filepath(image, &missing).expect("path");

    // Depth of field has no property to switch it on.
    fn depth_of_field<'a>(file: &'a Blend<'static>) -> &'a [u8] {
        let camera = file.ids("CA").next().expect("camera");
        camera.field("dof.flag").expect("flag").bytes()
    }
    patch(&mut h, depth_of_field, &[1]);
    h
}

/// Every way these commands can be asked about the scene `everything` builds: the overview,
/// every row with every section, each filter, bounds, one object in depth for each kind of
/// object, another frame, and rows at the current frame and at a subframe.
fn requests() -> Vec<(&'static str, Value)> {
    let mut out = vec![
        ("scene.inspect", json!({})),
        ("scene.inspect", json!({"detail": true})),
        (
            "scene.inspect",
            json!({"type_filter": ["MESH", "CAMERA", "LIGHT", "EMPTY", "ARMATURE"]}),
        ),
        ("scene.inspect", json!({"name_prefix": ""})),
        ("scene.inspect", json!({"limit": 100})),
        (
            "scene.inspect",
            json!({"include_bounds": true, "detail": true}),
        ),
        ("scene.object_inspect", json!({})),
        ("scene.object_inspect", json!({"frames": [2.5]})),
        ("scene.object_inspect", json!({"name": "Cube", "frame": 3})),
        ("scene.validate", json!({})),
        (
            "scene.validate",
            json!({"targets": [
                {"subject": "Cube", "support": "Floor"},
                {"subject": "Cube", "light": "Light"},
                {"subject": "Floor", "light": "Light"},
            ]}),
        ),
    ];
    for name in ["Cube", "Camera", "Light", "Pin", "Rig", "Floor"] {
        out.push(("scene.object_inspect", json!({"name": name})));
    }
    out
}

/// What a sweep writes over the numbers of one structure type.
#[derive(Clone, Copy, Debug)]
enum Poison {
    /// Not a number, and both infinities, in turn.
    NotFinite,
    /// The largest magnitude of each float type, either sign.
    Largest,
    HighestInteger,
    LowestInteger,
}

impl Poison {
    const ALL: [Self; 4] = [
        Self::NotFinite,
        Self::Largest,
        Self::HighestInteger,
        Self::LowestInteger,
    ];

    /// The bytes for the `nth` number of a kind and width, or None when this poison leaves
    /// that kind alone. Values take turns, so every one of them is written somewhere.
    fn bytes(self, kind: &str, width: usize, nth: usize) -> Option<Vec<u8>> {
        let sign = if nth.is_multiple_of(2) { 1.0 } else { -1.0 };
        let float = match self {
            Self::NotFinite => Some([f64::NAN, f64::INFINITY, f64::NEG_INFINITY][nth % 3]),
            Self::Largest => None,
            _ => return Self::integer(self, kind, width),
        };
        match (kind, width) {
            ("float", 4) => {
                let value = float.map_or(sign as f32 * f32::MAX, |value| value as f32);
                Some(value.to_le_bytes().to_vec())
            }
            ("double", 8) => Some(float.unwrap_or(sign * f64::MAX).to_le_bytes().to_vec()),
            _ => None,
        }
    }

    fn integer(self, kind: &str, width: usize) -> Option<Vec<u8>> {
        let whole = matches!(
            kind,
            "int" | "short" | "ushort" | "uint" | "int64_t" | "uint64_t" | "int8_t" | "uint8_t"
        );
        if !whole {
            return None;
        }
        // The highest signed value is all ones under a zero sign bit; the lowest is its
        // complement.
        let mut bytes = vec![0xff; width];
        bytes[width - 1] = 0x7f;
        if matches!(self, Self::LowestInteger) {
            bytes.iter_mut().for_each(|byte| *byte = !*byte);
        }
        Some(bytes)
    }
}

/// The offset, type and width of every number of structure `sdna` laid out at `base`.
/// Pointers, text and the datablock header (its name and links) are left alone.
fn numbers(file: &Blend<'_>, sdna: usize, base: usize, out: &mut Vec<(usize, String, usize)>) {
    let dna = file.dna();
    let Some(structure) = dna.structure(sdna) else {
        return;
    };
    for field in &structure.fields {
        let kind = dna.type_name(field.ty);
        if field.pointer || field.count == 0 || matches!(kind, "ID" | "char" | "uchar") {
            continue;
        }
        let width = field.size / field.count;
        for index in 0..field.count {
            let at = base + field.offset + index * width;
            match dna.find(kind) {
                Some(inner) => numbers(file, inner, at, out),
                None => out.push((at, kind.to_string(), width)),
            }
        }
    }
}

/// One number of a document: where it is, its type and its width.
type Number = (usize, String, usize);

/// Every number of the blocks of type `structure`.
fn structure_numbers(file: &Blend<'_>, structure: &str) -> Vec<Number> {
    let dna = file.dna();
    let mut fields = Vec::new();
    for block in file.blocks() {
        let Some(layout) = dna.structure(block.sdna).filter(|s| s.name == structure) else {
            continue;
        };
        if block.sdna == 0 || layout.size == 0 || block.len < block.count * layout.size {
            continue;
        }
        for index in 0..block.count {
            numbers(
                file,
                block.sdna,
                block.start + index * layout.size,
                &mut fields,
            );
        }
    }
    fields
}

/// How a sweep rewires a pointer the records of one structure type hold. Lists and links
/// that lead back into themselves, into each other or into the same items are what a walk
/// must survive.
#[derive(Clone, Copy, Debug)]
enum Rewire {
    /// To the record itself: a list that is its own item, a record that is its own parent,
    /// child and next.
    ToItself,
    /// To the next record of the type, the last one to the first: loops two or more records
    /// wide, and children that lead back to an ancestor.
    ToTheNext,
    /// To what the next record's pointer leads to: two parents with one list of children,
    /// two lists with the same items.
    AsTheNext,
    /// To the first record of the type the pointer is declared to lead to: every link of a
    /// kind into one record, which is then its own descendant.
    ToTheFirstOfItsKind,
}

impl Rewire {
    const ALL: [Self; 4] = [
        Self::ToItself,
        Self::ToTheNext,
        Self::AsTheNext,
        Self::ToTheFirstOfItsKind,
    ];
}

/// Every pointer of structure `sdna` laid out at `base`, the ends of its lists included:
/// the member's path, the type it is declared to lead to, and where it is.
fn pointers(
    file: &Blend<'_>,
    sdna: usize,
    base: usize,
    prefix: &str,
    out: &mut Vec<(String, String, usize)>,
) {
    let dna = file.dna();
    let Some(structure) = dna.structure(sdna) else {
        return;
    };
    for field in &structure.fields {
        if field.count == 0 {
            continue;
        }
        let width = field.size / field.count;
        for index in 0..field.count {
            let at = base + field.offset + index * width;
            let path = format!("{prefix}{}#{index}", dna.field_name(field));
            let to = dna.type_name(field.ty);
            match dna.find(to) {
                _ if field.pointer => out.push((path, to.to_string(), at)),
                Some(inner) => pointers(file, inner, at, &format!("{path}."), out),
                None => {}
            }
        }
    }
}

/// The documents that rewire the pointers of the single-record blocks of type `structure`:
/// for each way of rewiring, one with every pointer rewired and one for each member that
/// links records, alone.
fn rewired(file: &Blend<'_>, structure: &str) -> Vec<Job> {
    let dna = file.dna();
    let width = dna.pointer_size();
    let single = |name: &str| {
        file.blocks()
            .iter()
            .filter(|block| block.sdna != 0 && block.count == 1 && block.old != 0)
            .filter(|block| {
                dna.structure(block.sdna)
                    .is_some_and(|layout| layout.name == name && block.len >= layout.size)
            })
            .collect::<Vec<_>>()
    };
    let records = single(structure);
    let stream = file.as_bytes();
    // Each member's writes, by way of rewiring, in the order the structure declares them.
    let mut members: Vec<(String, [Writes; 4])> = Vec::new();
    let mut firsts: HashMap<String, Option<u64>> = HashMap::new();
    let mut links: HashSet<String> = HashSet::new();
    for (nth, block) in records.iter().enumerate() {
        let next = records[(nth + 1) % records.len()];
        let mut places = Vec::new();
        pointers(file, block.sdna, block.start, "", &mut places);
        for (path, to, at) in places {
            let first = *firsts
                .entry(to.clone())
                .or_insert_with(|| single(&to).first().map(|block| block.old));
            let name = path.rsplit('.').next().unwrap_or(&path);
            let name = name
                .trim_start_matches('*')
                .split('#')
                .next()
                .unwrap_or(name);
            if first.is_some() || ["next", "prev", "first", "last"].contains(&name) {
                links.insert(path.clone());
            }
            let position = members.iter().position(|(member, _)| *member == path);
            let position = position.unwrap_or_else(|| {
                members.push((path, Default::default()));
                members.len() - 1
            });
            for (way, rewire) in Rewire::ALL.into_iter().enumerate() {
                let address = match rewire {
                    Rewire::ToItself => Some(block.old),
                    Rewire::ToTheNext => Some(next.old),
                    Rewire::AsTheNext => None,
                    Rewire::ToTheFirstOfItsKind => match first {
                        Some(first) if to != structure => Some(first),
                        _ => continue,
                    },
                };
                let bytes = match address {
                    Some(address) => address.to_le_bytes()[..width].to_vec(),
                    None => {
                        let there = next.start + (at - block.start);
                        stream[there..there + width].to_vec()
                    }
                };
                if stream[at..at + width] != bytes[..] {
                    members[position].1[way].push((at, bytes));
                }
            }
        }
    }
    let mut jobs: Vec<Job> = Vec::new();
    let mut tried: HashSet<Writes> = HashSet::new();
    for (way, rewire) in Rewire::ALL.into_iter().enumerate() {
        let every: Vec<_> = members
            .iter()
            .flat_map(|(_, writes)| writes[way].clone())
            .collect();
        // Alone, each member that links records: an end of a list, a neighbour in one, or
        // a pointer to a type of record the file holds.
        let alone = members
            .iter()
            .filter(|(member, _)| links.contains(member))
            .map(|(member, writes)| (format!(".{member}"), writes[way].clone()));
        for (member, writes) in std::iter::once((String::new(), every)).chain(alone) {
            // Two ways of rewiring can come to the same document.
            if !writes.is_empty() && tried.insert(writes.clone()) {
                jobs.push(Job {
                    label: format!("{structure}{member} {rewire:?}"),
                    writes,
                });
            }
        }
    }
    jobs
}
/// The structure types of the document's blocks, in name order.
fn structures(file: &Blend<'_>) -> Vec<String> {
    let dna = file.dna();
    let mut names: Vec<String> = file
        .blocks()
        .iter()
        .filter(|block| block.sdna != 0)
        .filter_map(|block| dna.structure(block.sdna))
        .map(|layout| layout.name.clone())
        .collect();
    names.sort();
    names.dedup();
    names
}

/// What a sweep found.
#[derive(Default)]
struct Outcome {
    /// Documents the engine opened, and the commands answered.
    opened: usize,
    /// Single writes the engine does not open a document with.
    refused: usize,
    failures: Vec<String>,
}

/// Bytes to write over the clean document, each with its place.
type Writes = Vec<(usize, Vec<u8>)>;

/// One document to try: what it is, and what it writes over the clean document.
#[derive(Clone)]
struct Job {
    label: String,
    writes: Writes,
}

/// The longest a command may take on any document, on a machine busy with other tests.
const TIME_LIMIT: Duration = Duration::from_secs(20);

/// Open the job's document and ask it everything. A document the engine does not open is
/// not one these commands see: its writes are tried again in two halves, down to one.
fn attempt(
    h: &mut Harness,
    clean: &[u8],
    requests: &[(&'static str, Value)],
    job: Job,
    outcome: &mut Outcome,
) -> Vec<Job> {
    let mut stream = clean.to_vec();
    for (at, bytes) in &job.writes {
        stream[*at..*at + bytes.len()].copy_from_slice(bytes);
    }
    let Ok(Ok(engine)) = caught(|| NativeEngine::from_bytes(&stream)) else {
        if job.writes.len() == 1 {
            outcome.refused += 1;
            return Vec::new();
        }
        let mut left = job.writes;
        let right = left.split_off(left.len() / 2);
        return [left, right]
            .into_iter()
            .map(|writes| Job {
                label: job.label.clone(),
                writes,
            })
            .collect();
    };
    outcome.opened += 1;
    h.engine = engine;
    for (cmd, params) in requests {
        let started = Instant::now();
        let answered = caught(|| {
            let result = h.reg.dispatch(
                cmd,
                params,
                &mut h.engine,
                &mut h.state,
                &mut h.config,
                &h.specs,
            );
            // A refusal is an answer; a result must be a valid one.
            if let Ok(result) = result {
                assert_valid(h, cmd, &result);
            }
        });
        let slow =
            (started.elapsed() > TIME_LIMIT).then(|| format!("took {:?}", started.elapsed()));
        if let Some(why) = answered.err().or(slow) {
            outcome.failures.push(format!(
                "{} ({} writes from {}): {cmd} {params}: {why}",
                job.label,
                job.writes.len(),
                job.writes.first().map_or(0, |write| write.0),
            ));
        }
    }
    Vec::new()
}

/// Try every job, and the halves of the ones the engine refuses, on as many threads as the
/// machine has to spare. A walk that never ends would hold its thread for ever: the sweep is
/// given up, naming what was being tried, when it runs past `deadline`.
fn sweep(
    clean: Vec<u8>,
    requests: Vec<(&'static str, Value)>,
    first: Vec<Job>,
    deadline: Duration,
) -> Outcome {
    struct Shared {
        clean: Vec<u8>,
        requests: Vec<(&'static str, Value)>,
        /// Jobs waiting, and how many are waiting or being tried.
        jobs: Mutex<Vec<Job>>,
        unfinished: AtomicUsize,
        trying: Mutex<Vec<String>>,
    }
    let shared = Arc::new(Shared {
        unfinished: AtomicUsize::new(first.len()),
        jobs: Mutex::new(first),
        trying: Mutex::new(Vec::new()),
        clean,
        requests,
    });
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
    let (done, outcomes) = std::sync::mpsc::channel();
    for _ in 0..threads {
        let (shared, done) = (shared.clone(), done.clone());
        std::thread::spawn(move || {
            let mut h = Harness::empty();
            let mut outcome = Outcome::default();
            while shared.unfinished.load(Ordering::SeqCst) > 0 {
                let Some(job) = shared.jobs.lock().expect("jobs").pop() else {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                };
                let label = format!("{} ({} writes)", job.label, job.writes.len());
                shared.trying.lock().expect("trying").push(label.clone());
                let more = attempt(&mut h, &shared.clean, &shared.requests, job, &mut outcome);
                shared
                    .trying
                    .lock()
                    .expect("trying")
                    .retain(|l| *l != label);
                shared.unfinished.fetch_add(more.len(), Ordering::SeqCst);
                shared.jobs.lock().expect("jobs").extend(more);
                shared.unfinished.fetch_sub(1, Ordering::SeqCst);
            }
            let _ = done.send(outcome);
        });
    }
    let started = Instant::now();
    let mut total = Outcome::default();
    for _ in 0..threads {
        let left = deadline.saturating_sub(started.elapsed());
        let Ok(outcome) = outcomes.recv_timeout(left) else {
            panic!(
                "no answer after {deadline:?} while trying:\n{}",
                shared.trying.lock().expect("trying").join("\n")
            );
        };
        total.opened += outcome.opened;
        total.refused += outcome.refused;
        total.failures.extend(outcome.failures);
    }
    total.failures.sort_unstable();
    total
}

fn assert_clean(outcome: &Outcome, at_least: usize) {
    let Outcome {
        opened,
        refused,
        failures,
    } = outcome;
    assert!(
        *opened > at_least,
        "{opened} documents opened, {refused} writes refused"
    );
    assert!(
        failures.is_empty(),
        "{} results broke over {opened} documents ({refused} writes refused):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn every_result_is_valid_whatever_numbers_the_file_holds() {
    let mut h = everything();
    let requests = requests();
    // The scene itself answers every request.
    for (cmd, params) in &requests {
        let result = h.ok(cmd, params.clone());
        assert_valid(&h, cmd, &result);
    }
    let clean = h.engine.document().as_bytes().to_vec();
    let file = Blend::parse(&clean).expect("document");
    let mut jobs: Vec<Job> = Vec::new();
    for structure in structures(&file) {
        let fields = structure_numbers(&file, &structure);
        for poison in Poison::ALL {
            let writes: Vec<(usize, Vec<u8>)> = fields
                .iter()
                .enumerate()
                .filter_map(|(nth, (at, kind, width))| {
                    Some((*at, poison.bytes(kind, *width, nth)?))
                })
                .collect();
            if !writes.is_empty() {
                jobs.push(Job {
                    label: format!("{structure} {poison:?}"),
                    writes,
                });
            }
        }
    }
    let outcome = sweep(clean.clone(), requests, jobs, Duration::from_secs(600));
    assert_clean(&outcome, 200);
}

#[test]
fn every_walk_ends_however_the_file_s_lists_are_tied() {
    let h = everything();
    // What reads lists, once each: the overview, the rows, the checks, and in depth the
    // objects that between them hold one of everything.
    let requests: Vec<(&'static str, Value)> = requests()
        .into_iter()
        .filter(|(cmd, params)| match (*cmd, params["name"].as_str()) {
            ("scene.inspect", _) => {
                params.get("detail").is_some() && params.get("include_bounds").is_none()
            }
            ("scene.validate", _) => params.get("targets").is_none(),
            (_, Some(name)) => {
                params.get("frame").is_none() && ["Cube", "Light", "Rig"].contains(&name)
            }
            _ => params.get("frames").is_none(),
        })
        .collect();
    assert_eq!(requests.len(), 6);
    let clean = h.engine.document().as_bytes().to_vec();
    let file = Blend::parse(&clean).expect("document");
    let jobs: Vec<Job> = structures(&file)
        .iter()
        .flat_map(|structure| rewired(&file, structure))
        .collect();
    let outcome = sweep(clean.clone(), requests, jobs, Duration::from_secs(900));
    assert_clean(&outcome, 500);
}
