//! Periodic DNS resolution of the backend targets. Pointed at a headless Service,
//! each A record is one ready llama-server pod.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use tokio::time::MissedTickBehavior;

use crate::pool::Pool;

/// Resolves every `host:port` target. Fails only if nothing resolved at all, so a
/// transient DNS error keeps the previous backend list.
pub async fn resolve(targets: &[String]) -> Result<Vec<SocketAddr>, String> {
    let mut addrs = Vec::new();
    let mut errors = Vec::new();
    for target in targets {
        match tokio::net::lookup_host(target.as_str()).await {
            Ok(found) => addrs.extend(found),
            Err(e) => errors.push(format!("{target}: {e}")),
        }
    }
    if addrs.is_empty() && !errors.is_empty() {
        return Err(errors.join("; "));
    }
    addrs.sort();
    addrs.dedup();
    Ok(addrs)
}

pub async fn run(pool: Arc<Pool>, targets: Vec<String>, interval: Duration) {
    let mut tick = tokio::time::interval(interval);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    loop {
        tick.tick().await;
        match resolve(&targets).await {
            Ok(addrs) => {
                let (added, removed) = pool.update_backends(&addrs);
                if added > 0 || removed > 0 {
                    tracing::info!(added, removed, backends = ?addrs, "backend list updated");
                }
            }
            Err(e) => {
                tracing::warn!(error = %e, "backend resolution failed, keeping previous list");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn resolves_and_dedups_literal_addresses() {
        let targets = vec!["127.0.0.1:9000".to_string(), "127.0.0.1:9000".to_string()];
        let addrs = resolve(&targets).await.unwrap();
        assert_eq!(addrs, vec![SocketAddr::from(([127, 0, 0, 1], 9000))]);
    }

    #[tokio::test]
    async fn all_failures_is_an_error() {
        let targets = vec!["no-such-host.invalid:80".to_string()];
        assert!(resolve(&targets).await.is_err());
    }
}
