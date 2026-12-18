//! Interleave bounded staging windows across cold and warm lanes. Model
//! faults at byte handoff, including after a primary has published a leaf.
use ba_farm::{home::testing::stripe_sources, manifest::Chunk};
use tear_pbt::prelude::*;

#[derive(Default, Clone)]
struct Lane {
    cursor: usize,
    live: bool,
    ready: Vec<bool>,
    home: u64,
    peer: u64,
    hits: u64,
}

#[tear_pbt::test(profile = "pr")]
fn striped_swarm() {
    property(r#gen::bytes_len(128), |cx, tape| {
        let n = usize::from(tape[0] % 10) + 1;
        let count = usize::from(tape[1] % 24) + 1;
        let leaves: Vec<_> = (0..count)
            .map(|i| Chunk::new(&vec![i as u8; 1 + tape[2 + i] as usize]))
            .collect();
        let total: u64 = leaves.iter().map(|c| u64::from(c.len)).sum();
        let seed = stripe_sources(&leaves, n).unwrap();
        let mut sorted: Vec<_> = (0..count).collect();
        sorted.sort_by_key(|&i| (std::cmp::Reverse(leaves[i].len), leaves[i].blake3));
        for (rank, &i) in sorted.iter().enumerate() {
            assert_eq!(seed[i], rank % n);
        }
        let mut lanes = vec![
            Lane {
                live: true,
                ready: vec![false; count],
                ..Default::default()
            };
            n
        ];
        let mut revoked = false;
        let cold = tape[26] % 3 == 0;
        let mut faults = 0;
        // Every transition either publishes, consumes, or drops a lane.
        // Exhaustively check that every live unfinished state can advance
        // even if there are no timeouts or fallback messages in the tape.
        for step in 0..=(count + 1) * n {
            let mut enabled = vec![];
            for (id, lane) in lanes.iter().enumerate() {
                if !lane.live || lane.cursor == count {
                    continue;
                }
                let end = (lane.cursor + 4).min(count);
                if let Some(i) = (lane.cursor..end)
                    .find(|&i| !lane.ready[i] && (seed[i] == id || revoked || !lanes[seed[i]].live))
                {
                    enabled.push((id, i));
                } else if let Some(i) =
                    (lane.cursor..end).find(|&i| !lane.ready[i] && lanes[seed[i]].ready[i])
                {
                    enabled.push((id, i));
                }
            }
            if enabled.is_empty() {
                assert!(
                    lanes.iter().all(|l| !l.live || l.cursor == count),
                    "circular wait"
                );
                break;
            }
            let tag = tape[27 + step % 101];
            let (id, i) = enabled[tag as usize % enabled.len()];
            let fault = if cold { 0 } else { tag >> 4 };
            if fault == 1 && lanes.iter().filter(|l| l.live).count() > 1 {
                lanes[id].live = false;
                faults += 1;
                cx.collect("kill");
                continue;
            }
            if fault == 2 {
                revoked = true;
                faults += 1;
                cx.collect("revoke");
            }
            let bytes = u64::from(leaves[i].len);
            let remote = seed[i] != id && !revoked && lanes[seed[i]].live;
            if remote {
                assert!(lanes[seed[i]].ready[i]);
            }
            let lane = &mut lanes[id];
            if fault == 3 {
                lane.hits += bytes;
            } else if remote && fault != 4 && fault != 5 {
                lane.peer += bytes;
            } else {
                if remote {
                    cx.collect("timeout or corrupt");
                    faults += 1;
                }
                lane.home += bytes;
            }
            lane.ready[i] = true;
            while lane.cursor < count && lane.ready[lane.cursor] {
                lane.cursor += 1;
            }
            assert_eq!(
                lane.hits + lane.peer + lane.home,
                leaves
                    .iter()
                    .zip(&lane.ready)
                    .filter(|(_, r)| **r)
                    .map(|(c, _)| u64::from(c.len))
                    .sum::<u64>()
            );
        }
        for lane in lanes.iter().filter(|l| l.live) {
            assert_eq!(lane.home + lane.peer + lane.hits, total);
            if n == 1 {
                assert_eq!(lane.peer, 0);
            }
        }
        if cold {
            assert_eq!(faults, 0);
            assert_eq!(lanes.iter().map(|l| l.home).sum::<u64>(), total);
            assert_eq!(
                lanes.iter().map(|l| l.peer).sum::<u64>(),
                (n - 1) as u64 * total
            );
        }
    })
    .seed(0x51ea_0400)
    .property_id("M-FARM-SWARM")
    .check();
}

/// Pick non-contiguous exposures and aliased samples. Check both the
/// reconstructed sandbox bytes and what a different lane could request.
#[tear_pbt::test(profile = "pr")]
fn private_samples_stay_out_of_the_swarm() {
    use ba_farm::{Device, Product, Recipe, Unit, home::testing::projected_leaves};
    use serde_json::{Value, json};
    property(r#gen::bytes_len(12), |cx,tape|{
        let recipe=Recipe{device:Device::Cpu,product:Product::Sequence,width:16,height:16,percentage:100,samples:1};
        let a=usize::from(tape[0]%20);
        let b=usize::from(tape[1]%20);
        let size=32+usize::from(tape[2]);
        let mut input=b"BLENDER".to_vec();
        let mut frames=json!({});
        for i in 0..20 {
            let start=input.len();
            input.extend(std::iter::repeat_n(i as u8,size));
            frames[(i+1).to_string()]=json!({"number":i+1,"data":{"start":start,"end":input.len()},"scalars":null});
        }
        // The caller can map multiple exposures to the same baked sample.
        frames["21"]=frames[(b+1).to_string()].clone();
        let mutated=tape[3]%4;
        let i=usize::from(tape[4]%20);
        let span=&mut frames[(i+1).to_string()]["data"];
        match mutated {
            1=>span["end"]=json!(input.len()+1),
            2=>span["start"]=json!(6),
            3=>span["start"]=json!(7+i*size+1),
            _=>{}
        }
        let footer=serde_json::to_vec(&json!({"blend":7,"tracks":[{"name":"water","layer":"liquid","index":null,"frames":frames}]})).unwrap();
        input.extend(&footer);
        input.extend((footer.len() as u32).to_le_bytes());
        input.extend(b"BAFLUID1");
        let units=[Unit{ordinal:0,frame:a as i32+1,recipe_index:0},Unit{ordinal:1,frame:21,recipe_index:0}];
        let result=projected_leaves(input,recipe,&units);
        if mutated!=0 {
            cx.collect("invalid extent");
            assert!(result.is_err());
            return;
        }
        let (spool,allowed)=result.unwrap();
        assert_eq!(allowed,[Chunk::new(b"BLENDER").blake3]);
        let end=spool.len()-12;
        let len=u32::from_le_bytes(spool[end..end+4].try_into().unwrap()) as usize;
        let index:Value=serde_json::from_slice(&spool[end-len..end]).unwrap();
        let samples=&index["tracks"][0]["frames"];
        assert_eq!(samples.as_object().unwrap().len(),2);
        assert_eq!(end-len,7+if a==b {size} else {size*2});
        for (unit,sample) in units.iter().zip([a,b]) {
            let data=&samples[unit.frame.to_string()]["data"];
            let start=data["start"].as_u64().unwrap() as usize;
            let stop=data["end"].as_u64().unwrap() as usize;
            assert_eq!(&spool[start..stop],vec![sample as u8;size]);
        }
    }).seed(0x51ea_0401).property_id("M-FARM-SLICES").check();
}
