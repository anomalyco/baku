//! P-DIFF: native properties of the datablock digest diff
//! (`ba_commands::blend_digest::diff_id_digests`).
//!
//! The snapshot commands hash every datablock in a saved .blend and compare the two
//! digest maps: (ID code, name, library) -> content hash. Linked IDs are reported as
//! "<name> (<library>)". This module tests that comparison in isolation: it reports
//! exactly the datablocks added, removed or changed, grouped by datablock kind, and
//! nothing else.
//!
//! Covered ids: P-DIFF-1, P-DIFF-2, P-DIFF-3, P-DIFF-4.

use ba_commands::blend_digest::{IdDigest, IdDigestCategory, IdDigestKey, diff_id_digests};
use std::collections::BTreeSet;
use tear_pbt::prelude::*;

type Digest = IdDigest;
type Key = IdDigestKey;

/// ID codes from the digest's categories, plus a code that falls into "other".
const CODES: [&str; 12] = [
    "OB", "MA", "LA", "CA", "SC", "ME", "AC", "WO", "NT", "GR", "AR", "ZZ",
];

const NAMES: [&str; 9] = [
    "Cube", "Camera", "Lamp", "Hero", "Mesh", "Action", "Scene", "World", "NodeTree",
];

/// The documented code -> kind mapping, written here independently of the code under test.
fn reference_category(code: &str) -> &'static str {
    match code {
        "OB" => "objects",
        "MA" => "materials",
        "LA" => "lights",
        "CA" => "cameras",
        "SC" => "scenes",
        "ME" => "meshes",
        "AC" => "actions",
        "WO" => "worlds",
        "NT" => "node_trees",
        "GR" => "collections",
        "AR" => "armatures",
        _ => "other",
    }
}

fn code_gen() -> Gen<&'static str> {
    r#gen::constant_from(CODES)
}

fn name_gen() -> Gen<String> {
    r#gen::frequency([
        (8, r#gen::constant_from(NAMES).map(str::to_string)),
        (1, r#gen::alphanumeric().min_len(1).max_len(8)),
    ])
}

fn library_gen() -> Gen<Option<String>> {
    const NONE: Option<&str> = None;
    const LIB: Option<&str> = Some("lib.blend");
    const OTHER: Option<&str> = Some("other.blend");
    r#gen::frequency([
        (4, r#gen::constant(NONE)),
        (2, r#gen::constant(LIB)),
        (1, r#gen::constant(OTHER)),
    ])
    .map(|library| library.map(str::to_string))
}

/// Reported name reference: plain local name, "<name> (<library>)" for linked IDs.
fn display_name(key: &Key) -> String {
    match &key.2 {
        Some(library) => format!("{} ({library})", key.1),
        None => key.1.clone(),
    }
}

fn key_gen() -> Gen<Key> {
    r#gen::tuple((code_gen().map(str::to_string), name_gen(), library_gen()))
}

fn entry_gen() -> Gen<(Key, u64)> {
    r#gen::tuple((key_gen(), r#gen::u64_range(0..=u64::MAX)))
}

fn digest_gen() -> Gen<Digest> {
    r#gen::vec(entry_gen(), 0..=8).map(|entries| entries.into_iter().collect())
}

fn keys_of(map: &Digest) -> Vec<Key> {
    map.keys().cloned().collect()
}

fn get<'a>(map: &'a Digest, key: &Key) -> Option<&'a u64> {
    map.get(key)
}

/// P-DIFF-1: diff(a, a) reports nothing at all.
#[tear_pbt::test]
fn p_diff_1_self_diff_is_empty() {
    property(digest_gen(), |cx, digest| {
        cx.collect(if digest.is_empty() {
            "empty"
        } else {
            "non-empty"
        });
        let diff = diff_id_digests(&digest, &digest);
        assert!(
            diff.is_empty(),
            "diff(a, a) reported changes: {diff:?} for {digest:?}"
        );
        assert!(
            diff.categories.is_empty(),
            "diff(a, a) kept empty categories: {diff:?}"
        );
        for code in CODES {
            let category = reference_category(code);
            assert!(
                diff.category(category).is_none(),
                "diff(a, a) reports {category}: {diff:?}"
            );
        }
    })
    .check();
}

fn digest_pair_gen() -> Gen<(Digest, Digest)> {
    r#gen::one_of([
        r#gen::tuple((digest_gen(), digest_gen())),
        digest_gen().flat_map(|before| {
            let keys = keys_of(&before);
            let added_base = before.clone();
            let added = entry_gen().map(move |(key, hash)| {
                let mut after = added_base.clone();
                after.insert(key, hash);
                (added_base.clone(), after)
            });
            if keys.is_empty() {
                return added;
            }
            let changed_base = before;
            let changed = r#gen::constant_from(keys).map(move |key| {
                let old = changed_base.get(&key).copied().unwrap_or(0);
                let mut after = changed_base.clone();
                after.insert(key, old.wrapping_add(1));
                (changed_base.clone(), after)
            });
            r#gen::one_of([added, changed])
        }),
    ])
}

/// P-DIFF-2: diff(b, a) is diff(a, b) with added and removed swapped; changed names, and the
/// set of categories that changed at all, stay the same.
#[tear_pbt::test]
fn p_diff_2_inverse() {
    property(digest_pair_gen(), |_cx, (before, after)| {
        let forward = diff_id_digests(&before, &after);
        let backward = diff_id_digests(&after, &before);
        let categories: BTreeSet<&str> = forward
            .categories
            .keys()
            .chain(backward.categories.keys())
            .copied()
            .collect();
        for category in categories {
            let f = forward.category(category).cloned().unwrap_or_default();
            let b = backward.category(category).cloned().unwrap_or_default();
            assert_eq!(
                f.added, b.removed,
                "{category}: added/removed are not inverse; forward={forward:?} backward={backward:?}"
            );
            assert_eq!(
                f.removed, b.added,
                "{category}: removed/added are not inverse; forward={forward:?} backward={backward:?}"
            );
            assert_eq!(
                f.changed, b.changed,
                "{category}: changed names differ; forward={forward:?} backward={backward:?}"
            );
        }
        assert_eq!(
            forward.is_empty(),
            backward.is_empty(),
            "one direction is empty and the other is not: {forward:?} / {backward:?}"
        );
        assert_eq!(
            forward.is_empty(),
            before == after,
            "a change between equal maps: {forward:?}"
        );
    })
    .check();
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EditKind {
    Added,
    Removed,
    Changed,
}

/// A digest pair that differs by exactly one datablock: one added (with a name absent from
/// before), one removed, or one hash changed.
fn single_edit_gen() -> Gen<(Digest, Digest, &'static str, String, EditKind)> {
    digest_gen().flat_map(|before| {
        let added_base = before.clone();
        let added = r#gen::tuple((key_gen(), r#gen::u64_range(0..=u64::MAX))).map(
            move |(key, hash)| {
                let key: Key = (key.0, format!("{}#{}", key.1, added_base.len()), key.2);
                let category = reference_category(&key.0);
                let name = display_name(&key);
                let mut after = added_base.clone();
                after.insert(key, hash);
                (added_base.clone(), after, category, name, EditKind::Added)
            },
        );
        let keys = keys_of(&before);
        if keys.is_empty() {
            return added;
        }
        let removed_base = before.clone();
        let removed = r#gen::constant_from(keys.clone()).map(move |key| {
            let mut after = removed_base.clone();
            after.remove(&key);
            (
                removed_base.clone(),
                after,
                reference_category(&key.0),
                display_name(&key),
                EditKind::Removed,
            )
        });
        let changed_base = before;
        let changed = r#gen::constant_from(keys).map(move |key| {
            let old = changed_base.get(&key).copied().unwrap_or(0);
            let mut after = changed_base.clone();
            after.insert(key.clone(), old.wrapping_add(1));
            (
                changed_base.clone(),
                after,
                reference_category(&key.0),
                display_name(&key),
                EditKind::Changed,
            )
        });
        r#gen::one_of([added, removed, changed])
    })
}

/// P-DIFF-3: one added, removed or changed datablock is reported under exactly its kind and
/// name, in exactly one list, and no other category appears.
#[tear_pbt::test]
fn p_diff_3_single_datablock_edits() {
    property(
        single_edit_gen(),
        |cx, (before, after, category, name, kind)| {
            cx.collect(match kind {
                EditKind::Added => "added",
                EditKind::Removed => "removed",
                EditKind::Changed => "changed",
            });
            let diff = diff_id_digests(&before, &after);
            assert_eq!(
                diff.categories.len(),
                1,
                "{kind:?} {category}.{name} changed more than one kind: {diff:?}"
            );
            let observed = diff
                .category(category)
                .unwrap_or_else(|| panic!("{kind:?} {category}.{name} was not reported: {diff:?}"));
            let mut expected = IdDigestCategory::default();
            match kind {
                EditKind::Added => expected.added.push(name.clone()),
                EditKind::Removed => expected.removed.push(name.clone()),
                EditKind::Changed => expected.changed.push(name.clone()),
            }
            assert_eq!(
                observed, &expected,
                "{kind:?} {category}.{name} reported {observed:?}, expected {expected:?}"
            );
            for other in [
                "objects",
                "materials",
                "lights",
                "cameras",
                "scenes",
                "meshes",
                "actions",
                "worlds",
                "node_trees",
                "collections",
                "armatures",
                "other",
            ] {
                if other != category {
                    assert!(
                        diff.category(other).is_none(),
                        "{kind:?} {category}.{name} also changed {other}: {diff:?}"
                    );
                }
            }
            assert!(!diff.is_empty());
        },
    )
    .check();
}

/// Every code lands in its documented category, and unknown codes land in "other" instead of
/// being dropped or merged into a named kind.
#[test]
fn p_diff_3_codes_map_to_their_kinds() {
    let known = [
        ("OB", "objects"),
        ("MA", "materials"),
        ("LA", "lights"),
        ("CA", "cameras"),
        ("SC", "scenes"),
        ("ME", "meshes"),
        ("AC", "actions"),
        ("WO", "worlds"),
        ("NT", "node_trees"),
        ("GR", "collections"),
        ("AR", "armatures"),
    ];
    let all = known.iter().copied().chain([("ZZ", "other")]);
    let mut before = Digest::new();
    let mut after = Digest::new();
    for (code, _) in all.clone() {
        before.insert((code.to_string(), "Kept".into(), None), 1);
        after.insert((code.to_string(), "Kept".into(), None), 1);
        after.insert((code.to_string(), "New".into(), None), 2);
    }
    let diff = diff_id_digests(&before, &after);
    assert_eq!(
        diff.categories.len(),
        known.len() + 1,
        "each kind must be reported once: {diff:?}"
    );
    for (code, category) in all {
        let observed = diff
            .category(category)
            .unwrap_or_else(|| panic!("code {code} did not reach {category}: {diff:?}"));
        assert_eq!(
            observed.added,
            vec!["New"],
            "code {code} added names under {category}: {observed:?}"
        );
        assert!(
            observed.removed.is_empty() && observed.changed.is_empty(),
            "code {code} reported more than the addition under {category}: {observed:?}"
        );
    }
}

/// P-DIFF-4: the result depends only on the entries, not on how the maps were built, and its
/// lists partition the differing datablocks (no name twice, no empty category, every entry in
/// the list its hash direction implies).
#[tear_pbt::test]
fn p_diff_4_order_independence_and_partition() {
    property(digest_pair_gen(), |_cx, (before, after)| {
        // Rebuilding the same entries in the opposite insertion order must give the same diff.
        let mut reversed_before = Digest::new();
        let mut reversed_after = Digest::new();
        for (key, hash) in before.iter().rev() {
            reversed_before.insert(key.clone(), *hash);
        }
        for (key, hash) in after.iter().rev() {
            reversed_after.insert(key.clone(), *hash);
        }
        let diff = diff_id_digests(&before, &after);
        let reversed = diff_id_digests(&reversed_before, &reversed_after);
        assert_eq!(
            diff, reversed,
            "diff changed with insertion order; original={diff:?} reversed={reversed:?}"
        );

        let mut seen: BTreeSet<(String, String)> = BTreeSet::new();
        let mut changed_keys = 0usize;
        for (category, list) in &diff.categories {
            assert!(
                !list.is_empty(),
                "empty category {category} kept in the diff: {diff:?}"
            );
            for name in &list.added {
                assert!(
                    seen.insert((category.to_string(), name.clone())),
                    "{category}.{name} appears twice: {diff:?}"
                );
                let key = key_in(&after, category, name)
                    .unwrap_or_else(|| panic!("{category}.{name} not in after: {after:?}"));
                assert!(
                    get(&before, key).is_none(),
                    "{category}.{name} is reported added but was already present"
                );
                changed_keys += 1;
            }
            for name in &list.removed {
                assert!(
                    seen.insert((category.to_string(), name.clone())),
                    "{category}.{name} appears twice: {diff:?}"
                );
                let key = key_in(&before, category, name)
                    .unwrap_or_else(|| panic!("{category}.{name} not in before: {before:?}"));
                assert!(
                    get(&after, key).is_none(),
                    "{category}.{name} is reported removed but is still present"
                );
                changed_keys += 1;
            }
            for name in &list.changed {
                assert!(
                    seen.insert((category.to_string(), name.clone())),
                    "{category}.{name} appears twice: {diff:?}"
                );
                let key = key_in(&after, category, name)
                    .unwrap_or_else(|| panic!("{category}.{name} not in after: {after:?}"));
                assert!(
                    get(&before, key).is_some_and(|old| Some(old) != get(&after, key)),
                    "{category}.{name} is reported changed but its hash did not change"
                );
                changed_keys += 1;
            }
        }
        let expected = before
            .keys()
            .filter(|k| after.get(*k) != before.get(*k))
            .count()
            + after.keys().filter(|k| !before.contains_key(*k)).count();
        assert_eq!(
            changed_keys, expected,
            "diff lists {changed_keys} datablocks but {expected} differ: {diff:?}"
        );
        assert_eq!(
            diff.is_empty(),
            changed_keys == 0,
            "empty diff disagrees with its lists: {diff:?}"
        );
    })
    .check();
}

/// The one key of map in category with this name (category "other" may hold several codes,
/// but a generated name occurs once).
fn key_in<'a>(map: &'a Digest, category: &str, name: &str) -> Option<&'a Key> {
    map.keys()
        .find(|key| display_name(key) == name && reference_category(&key.0) == category)
}
