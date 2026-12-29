use ba_farm::broker::telemetry::{Costs, Pod};
use ba_protocol::platform;
use ba_supervisor::farm::cloud;
use std::time::{SystemTime, UNIX_EPOCH};

/// Read locally reserved ceilings; credentials and provider responses never
/// enter this projection. Active charges are estimates, released debits final.
pub(super) fn costs() -> Costs {
    let mut costs = Costs::default();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let Ok(ledgers) = cloud::observations(&platform::state_dir(), &platform::config_dir()) else {
        return costs;
    };
    let mut headroom = Some(0u64);
    for (provider, ledger, cap) in ledgers {
        costs.spent = costs.spent.saturating_add(ledger.spent_micro);
        let mut hourly = 0u64;
        for row in ledger.instances {
            hourly = hourly.saturating_add(row.rate_micro);
            let elapsed = now.saturating_sub(row.started_at);
            let amount = (u128::from(row.rate_micro) * u128::from(elapsed)).div_ceil(3600);
            costs.spent = costs
                .spent
                .saturating_add(amount.min(u64::MAX.into()) as u64);
            // Unacknowledged POSTs remain liabilities, not live machines.
            let Some(instance_id) = row.id else { continue };
            costs.pods.insert(
                row.invite,
                Pod {
                    instance_id,
                    provider: provider.clone(),
                    preset: row.preset,
                    hourly: row.actual_rate_micro.unwrap_or(row.rate_micro),
                    ttl: row.keep_warm_until.saturating_sub(now),
                    retiring: row.retiring,
                },
            );
        }
        costs.hourly = costs.hourly.saturating_add(hourly);
        headroom = headroom
            .zip(cap)
            .map(|(a, b)| a.saturating_add(b.saturating_sub(hourly)));
    }
    costs.headroom = headroom;
    costs
}
