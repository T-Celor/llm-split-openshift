//! Prometheus text exposition (no external crate). `gateway_queue_depth` and
//! `gateway_inflight / gateway_slots_total` are the autoscaling signals.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::extract::State;
use axum::http::header;
use axum::response::IntoResponse;

use crate::AppState;

pub async fn handler(State(st): State<AppState>) -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        render(&st),
    )
}

pub fn render(st: &AppState) -> String {
    let snapshot = st.pool.snapshot();
    let up = snapshot.iter().filter(|b| !b.down).count();
    let inflight: usize = snapshot.iter().map(|b| b.inflight).sum();
    let mut out = String::with_capacity(2048);

    metric(
        &mut out,
        "gateway_queue_depth",
        "gauge",
        "Requests waiting for a free backend slot.",
    );
    sample(&mut out, "gateway_queue_depth", "", st.pool.queued());
    metric(
        &mut out,
        "gateway_inflight",
        "gauge",
        "Requests currently sent to backends.",
    );
    sample(&mut out, "gateway_inflight", "", inflight);
    metric(
        &mut out,
        "gateway_slots_total",
        "gauge",
        "Slots on backends not in cooldown.",
    );
    sample(
        &mut out,
        "gateway_slots_total",
        "",
        up * st.pool.slots_per_backend(),
    );
    metric(&mut out, "gateway_backends", "gauge", "Known backends.");
    sample(&mut out, "gateway_backends", "", snapshot.len());
    metric(
        &mut out,
        "gateway_backends_up",
        "gauge",
        "Backends not in cooldown.",
    );
    sample(&mut out, "gateway_backends_up", "", up);

    metric(
        &mut out,
        "gateway_backend_inflight",
        "gauge",
        "In-flight requests per backend.",
    );
    for b in &snapshot {
        sample(
            &mut out,
            "gateway_backend_inflight",
            &format!("{{backend=\"{}\"}}", b.addr),
            b.inflight,
        );
    }

    let s = &st.stats;
    counter(
        &mut out,
        "gateway_requests_total",
        "Requests received.",
        "",
        &s.requests_total,
    );
    metric(
        &mut out,
        "gateway_rejected_total",
        "counter",
        "Requests answered 503 by the gateway.",
    );
    for (reason, value) in [
        ("queue_full", &s.rejected_queue_full),
        ("timeout", &s.rejected_timeout),
        ("no_backend", &s.rejected_no_backend),
    ] {
        sample(
            &mut out,
            "gateway_rejected_total",
            &format!("{{reason=\"{reason}\"}}"),
            value.load(Ordering::Relaxed),
        );
    }
    counter(
        &mut out,
        "gateway_upstream_errors_total",
        "Failed upstream requests.",
        "",
        &s.upstream_errors,
    );
    counter(
        &mut out,
        "gateway_retries_total",
        "Retries after a connect error.",
        "",
        &s.retries,
    );
    counter(
        &mut out,
        "gateway_body_too_large_total",
        "Requests rejected with 413.",
        "",
        &s.body_too_large,
    );
    out
}

fn metric(out: &mut String, name: &str, kind: &str, help: &str) {
    // Writing to a String cannot fail.
    let _ = write!(out, "# HELP {name} {help}\n# TYPE {name} {kind}\n");
}

fn sample(out: &mut String, name: &str, labels: &str, value: impl std::fmt::Display) {
    let _ = writeln!(out, "{name}{labels} {value}");
}

fn counter(out: &mut String, name: &str, help: &str, labels: &str, value: &AtomicU64) {
    metric(out, name, "counter", help);
    sample(out, name, labels, value.load(Ordering::Relaxed));
}
