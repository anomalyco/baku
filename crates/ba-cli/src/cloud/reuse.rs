//! The dry run and admission share a candidate set. The caller owns the
//! provider transaction; selected row locks stay held until readiness.
use ba_supervisor::farm::cloud::Instance;

pub fn rank(state: &str) -> Option<u8> {
    match state {
        "idle" => Some(0),
        "pending" | "busy" => Some(1),
        "reconnecting" => Some(2),
        _ => None,
    }
}

pub fn reusable<T, E>(
    rows: &[Instance],
    session: &str,
    presets: &[String],
    count: u32,
    now: u64,
    mut claim: impl FnMut(&Instance) -> Result<Option<(T, u8)>, E>,
) -> Result<Vec<(String, T)>, E> {
    let mut candidates = Vec::new();
    for row in rows {
        if row.session == session
            && let Some(preset_rank) = presets.iter().position(|p| p == &row.preset)
            && row.id.is_some()
            && !row.due(now)
            && let Some((lock, state_rank)) = claim(row)?
        {
            candidates.push(((preset_rank, state_rank), (row.invite.clone(), lock)));
        }
    }
    candidates.sort_by_key(|(rank, _)| *rank);
    Ok(candidates
        .into_iter()
        .take(count as usize)
        .map(|(_, row)| row)
        .collect())
}
