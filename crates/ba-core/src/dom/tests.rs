use super::*;

#[test]
fn checkpoint_preserves_compressed_stream_and_handle_lifetimes() -> Result<()> {
    let raw = ResetSpec {
        factory: true,
        ..Default::default()
    }
    .encode()?;
    let compressed = Blend::parse(&raw)?.to_bytes(Compression::Zstd)?;
    let mut engine = NativeEngine::from_bytes(&compressed)?;
    let before = engine.checkpoint();
    assert_eq!(engine.exact_save(), compressed);
    let cube = engine.find(Kind::Object, "Cube")?;
    let mut table = HandleTable::default();
    let encoded = table.encode(&engine, cube)?;
    assert_eq!(table.decode(&engine, encoded)?, cube);
    assert!(table.decode(&engine, encoded + 1.).is_err());
    engine.frame_set(23)?;
    assert!(engine.diff(&before).authored_changed);
    assert_eq!(engine.snapshot().root_record().frame, 23);
    engine.restore(&before)?;
    assert_eq!(engine.exact_save(), compressed);
    assert_eq!(engine.snapshot().root(), before.snapshot().root());
    assert_eq!(table.decode(&engine, encoded)?, cube);
    engine.reset(ResetSpec {
        factory: true,
        ..Default::default()
    })?;
    assert_eq!(
        table.decode(&engine, encoded).unwrap_err().kind,
        RNA_REMOVED
    );
    Ok(())
}

#[test]
fn transaction_publishes_only_the_final_state() -> Result<()> {
    let mut engine = NativeEngine::new()?;
    let mut sub = engine.subscribe("test");
    let before = engine.checkpoint();
    let err = engine
        .transaction(|staged| {
            staged.frame_set(20)?;
            staged.frame_set(30)?;
            staged.frame_set(i32::MAX)
        })
        .unwrap_err();
    assert_eq!(err.kind, RNA_RANGE);
    assert!(sub.try_recv().is_none());
    assert!(!engine.diff(&before).authored_changed);
    engine.transaction(|staged| {
        staged.frame_set(20)?;
        staged.frame_set(30)
    })?;
    assert_eq!(sub.try_recv().unwrap().root, engine.snapshot().root());
    assert!(sub.try_recv().is_none());
    assert_eq!(engine.frame(), 30);
    Ok(())
}

#[test]
fn rejected_open_and_save_do_not_change_session_identity() -> Result<()> {
    let mut engine = NativeEngine::new()?;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("scene.blend");
    engine.save(&path)?;
    let before = engine.checkpoint();
    let bad = dir.path().join("bad.blend");
    std::fs::write(&bad, b"BLENDER")?;
    assert!(engine.file_open(&bad).is_err());
    assert!(
        engine
            .file_save(dir.path().join("absent/scene.blend"), false, false)
            .is_err()
    );
    assert_eq!(engine.file_path(), path.to_string_lossy());
    assert_eq!(engine.exact_save(), before.exact_save());
    assert_eq!(engine.snapshot().root(), before.snapshot().root());
    Ok(())
}
