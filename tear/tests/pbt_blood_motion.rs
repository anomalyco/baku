//! BM-1: top-left crops vs an independent pixel-grid oracle. BM-2:
// Fractional-rate cuts preserve every cue on the 48 kHz record grid.
use ba_commands::handlers::render::window::render_window;
use ba_edit::Project;
use serde_json::{Value, json};
use std::{fs, path::Path};
use tear_pbt::prelude::*;

#[tear_pbt::test(profile = "pr")]
fn crop_places_exact_border() {
    property(
        r#gen::tuple((
            r#gen::u8_range(0..=127),
            r#gen::u8_range(0..=127),
            r#gen::u8_range(128..=255),
            r#gen::u8_range(128..=255),
        )),
        |_, (l, b, r, t)| {
            let actual =
                render_window([768, 512], [l, b, r, t].map(|n| f32::from(n) / 256.)).unwrap();
            let [x, y, w, h] = actual;
            assert_eq!(
                [x, 512 - y - h, x + w, 512 - y],
                [
                    3 * u32::from(l),
                    2 * u32::from(b),
                    3 * u32::from(r),
                    2 * u32::from(t)
                ]
            );
        },
    )
    .property_id("P-BM-1")
    .seed(0xb100d)
    .check();
}

fn read(p: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(p).unwrap()).unwrap()
}

#[tear_pbt::test(profile = "pr")]
fn sample_alignment() {
    property(r#gen::tuple((r#gen::constant_from(vec![(24000,1001),(30000,1001),(60000,1001),(256,3)]), r#gen::i32_range(-300..=300),
        r#gen::i32_range(1..=8))),|_,((num,den),at,cut)|{
        let dir=tempfile::tempdir().unwrap();
        let p=Project::open(dir.path()).unwrap();
        let mut wav=hound::WavWriter::create(dir.path().join("cue.wav"),hound::WavSpec{channels:1,bits_per_sample:16,sample_format:hound::SampleFormat::Int,sample_rate:48000}).unwrap();
        for i in 0..2000 {wav.write_sample(if i==500 {8192i16}else{0}).unwrap();}
        wav.finalize().unwrap();
        p.init(serde_json::from_value(json!({"schema":"baku.edit/1","rate":[num,den],"canvas":[16,16],
            "shots":{"s":{"pick":"a","takes":{"a":{"available":[-2,8],"source":{"kind":"solid","rgb":[5,23,128]},
            "events":[{"id":"cue","kind":"contact","source_frame":-2,"sub_frame_ppm":500000,"sample_offset":at}]}}}},
            "clips":[{"id":"lead","shot":"s","at":[0,cut],"source_in":0},{"id":"tail","shot":"s","at":[cut,cut+2],"source_in":-2}],
            "stems":[{"id":"sound","source":"cue.wav","at":at}]})).unwrap()).unwrap();
        let out=dir.path().join("take");
        let receipt=p.export_take(&out,Some(0)).unwrap();
        let take=read(receipt["take"].as_str().unwrap());
        assert_eq!(take["rate"],json!([num,den]));
        let doc=read(out.join("sources.json"));
        assert_eq!(doc["clips"][1]["at"][0],cut);
        assert_eq!(take["events"][0]["source_frame"],cut);
        assert_eq!(take["events"][0]["sample_offset"],at);
        let audio=&take["audio"][0];
        assert_eq!(audio["start_offset_samples"],0);
        let mut w=hound::WavReader::open(out.join(audio["path"].as_str().unwrap())).unwrap();
        assert_eq!(w.spec().bits_per_sample,24);
        assert_eq!(w.spec().sample_rate,48000);
        assert_eq!(w.spec().channels,2);
        assert_eq!(audio["samples"],w.duration());
        assert!(i64::from(w.duration())*i64::from(num)>=i64::from(cut+2)*i64::from(den)*48000);
        let impulse=w.samples::<i32>().position(|v|v.unwrap()!=0).unwrap()/2;
        assert_eq!(impulse as i32,500+at);
        // Read the same bundle through the verified JS adapter. The receiver
        // rounds ties to even and treats zero offset as a phase fallback.
        let doc={
            let mut engine=ba_commands::NativeEngine::new().unwrap();
            let code=r#"const bm=await ba.extensions.use("baku.blood-motion");
                return bm.toBloodMotionEdit(".");"#;
            ba_commands::HandlerRegistry::new().dispatch("script.run",
                &json!({"code":code,"root":out}),&mut engine,
                &mut ba_commands::SessionState::new("tear-edit-interop"),
                &mut ba_core::engine_abi::BaConfig::default(),&ba_commands::spec_abi::SpecRegistry::load_all()).unwrap()
        };
        let doc=&doc["result"];
        let tail=&doc["clips"][1];
        let event=&doc["media"][tail["src"].as_str().unwrap()]["events"][0];
        assert_eq!(tail["at"],cut);
        assert_eq!(event["picture"],tail["in"]);
        let boundary=f64::from(cut)*48000.*f64::from(den)/f64::from(num);
        let offset=event["sample_offset"].as_i64().unwrap();
        if offset==0 {assert_eq!(event["sub_frame_ppm"],0);}
        assert_eq!(boundary.round_ties_even() as i64 + offset,boundary.round() as i64+i64::from(at));
        assert_eq!(doc["clips"][2]["audio_offset_samples"],0);
    }).property_id("P-BM-2").seed(0xa0d10).runs(24).check();
}
