//! Slot-aware gateway for llama-server replicas.
//!
//! Each llama-server pod runs with `--parallel N`. The gateway sends at most N
//! concurrent requests to each pod, picks the least-loaded one, queues the rest
//! (bounded), and exposes the queue depth for autoscaling.

pub mod config;
pub mod discovery;
pub mod metrics;
pub mod pool;
pub mod proxy;

use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::time::Duration;

use axum::Router;
use axum::routing::get;

use crate::config::Config;
use crate::pool::Pool;

#[derive(Debug, Default)]
pub struct Stats {
    pub requests_total: AtomicU64,
    pub rejected_queue_full: AtomicU64,
    pub rejected_timeout: AtomicU64,
    pub rejected_no_backend: AtomicU64,
    pub upstream_errors: AtomicU64,
    pub retries: AtomicU64,
    pub body_too_large: AtomicU64,
}

#[derive(Clone)]
pub struct AppState {
    pub cfg: Arc<Config>,
    pub pool: Arc<Pool>,
    pub client: reqwest::Client,
    pub stats: Arc<Stats>,
}

impl AppState {
    pub fn new(cfg: Config) -> Result<Self, reqwest::Error> {
        let client = reqwest::Client::builder()
            .connect_timeout(cfg.connect_timeout)
            .read_timeout(cfg.read_timeout)
            .pool_idle_timeout(Duration::from_secs(30))
            .no_proxy()
            .build()?;
        let pool = Arc::new(Pool::new(
            cfg.slots_per_backend,
            cfg.max_queue,
            cfg.queue_timeout,
        ));
        Ok(Self {
            cfg: Arc::new(cfg),
            pool,
            client,
            stats: Arc::default(),
        })
    }
}

/// Gateway endpoints live under `/gateway/` so llama-server's own `/health` and
/// `/metrics` stay reachable through the proxy.
pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/gateway/healthz", get(|| async { "ok" }))
        .route("/gateway/readyz", get(proxy::readyz))
        .route("/gateway/metrics", get(metrics::handler))
        .fallback(proxy::proxy)
        .with_state(state)
}
