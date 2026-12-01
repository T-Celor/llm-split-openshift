//! End-to-end tests: real gateway + fake llama-server upstreams on localhost.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::http::header;
use axum::response::Response;
use axum::routing::post;
use futures_util::stream;
use llm_gateway::config::Config;
use llm_gateway::{AppState, router};

#[derive(Default)]
struct Upstream {
    current: AtomicUsize,
    max: AtomicUsize,
}

fn sse(chunks: usize, every: Duration) -> Response {
    let body = stream::unfold(0usize, move |i| async move {
        if i >= chunks {
            return None;
        }
        if i > 0 {
            tokio::time::sleep(every).await;
        }
        Some((
            Ok::<_, std::io::Error>(Bytes::from(format!("data: {i}\n\n"))),
            i + 1,
        ))
    });
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Body::from_stream(body))
        .unwrap()
}

async fn spawn_upstream(delay: Duration) -> (SocketAddr, Arc<Upstream>) {
    let stats = Arc::new(Upstream::default());
    let s = Arc::clone(&stats);
    let app = Router::new()
        .route(
            "/v1/chat/completions",
            post(move |body: Bytes| {
                let s = Arc::clone(&s);
                async move {
                    let now = s.current.fetch_add(1, Ordering::SeqCst) + 1;
                    s.max.fetch_max(now, Ordering::SeqCst);
                    tokio::time::sleep(delay).await;
                    s.current.fetch_sub(1, Ordering::SeqCst);
                    format!(
                        "{{\"usage\":{{\"completion_tokens\":5}},\"echo_len\":{}}}",
                        body.len()
                    )
                }
            }),
        )
        .route(
            "/v1/stream-short",
            post(|| async { sse(3, Duration::from_millis(300)) }),
        )
        .route(
            "/v1/stream-long",
            post(|| async { sse(100, Duration::from_millis(100)) }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (addr, stats)
}

async fn spawn_gateway(
    backends: &[SocketAddr],
    overrides: &[(&'static str, &'static str)],
) -> (String, AppState) {
    let targets = backends
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let overrides = overrides.to_vec();
    let cfg = Config::from_lookup(move |k| {
        if let Some((_, v)) = overrides.iter().find(|(key, _)| *key == k) {
            return Some((*v).to_string());
        }
        match k {
            "GATEWAY_BACKENDS" => Some(targets.clone()),
            "GATEWAY_CONNECT_TIMEOUT_SECS" => Some("1".into()),
            "GATEWAY_QUEUE_TIMEOUT_SECS" => Some("10".into()),
            _ => None,
        }
    })
    .unwrap();
    let state = AppState::new(cfg).unwrap();
    state.pool.update_backends(backends);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = router(state.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (format!("http://{addr}"), state)
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().build().unwrap()
}

#[tokio::test]
async fn proxies_body_status_and_exposes_metrics() {
    let (up, _) = spawn_upstream(Duration::ZERO).await;
    let (gw, _) = spawn_gateway(&[up], &[]).await;
    let c = client();

    let resp = c
        .post(format!("{gw}/v1/chat/completions"))
        .body("hello")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    assert_eq!(
        resp.text().await.unwrap(),
        "{\"usage\":{\"completion_tokens\":5},\"echo_len\":5}"
    );

    let resp = c.post(format!("{gw}/does-not-exist")).send().await.unwrap();
    assert_eq!(resp.status(), 404, "upstream status must be passed through");

    let metrics = c
        .get(format!("{gw}/gateway/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics.contains("gateway_requests_total 2"), "{metrics}");
    assert!(metrics.contains("gateway_slots_total 4"), "{metrics}");
    assert_eq!(
        c.get(format!("{gw}/gateway/readyz"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
}

#[tokio::test]
async fn never_exceeds_slots_and_queues_the_rest() {
    let (up, stats) = spawn_upstream(Duration::from_millis(200)).await;
    let (gw, _) = spawn_gateway(&[up], &[("GATEWAY_SLOTS_PER_BACKEND", "2")]).await;
    let c = client();

    let start = Instant::now();
    let reqs = (0..6).map(|_| {
        let c = c.clone();
        let url = format!("{gw}/v1/chat/completions");
        tokio::spawn(async move { c.post(url).body("x").send().await.unwrap().status() })
    });
    for r in futures_util::future::join_all(reqs).await {
        assert_eq!(r.unwrap(), 200);
    }
    assert_eq!(
        stats.max.load(Ordering::SeqCst),
        2,
        "upstream saw more than 2 concurrent requests"
    );
    assert!(
        start.elapsed() >= Duration::from_millis(550),
        "6 requests / 2 slots / 200 ms = 3 waves"
    );
}

#[tokio::test]
async fn full_queue_returns_503_with_retry_after() {
    let (up, _) = spawn_upstream(Duration::from_millis(500)).await;
    let (gw, _) = spawn_gateway(
        &[up],
        &[
            ("GATEWAY_SLOTS_PER_BACKEND", "1"),
            ("GATEWAY_MAX_QUEUE", "0"),
        ],
    )
    .await;
    let c = client();

    let url = format!("{gw}/v1/chat/completions");
    let first = tokio::spawn({
        let (c, url) = (c.clone(), url.clone());
        async move { c.post(url).send().await.unwrap().status() }
    });
    tokio::time::sleep(Duration::from_millis(100)).await;

    let rejected = c.post(&url).send().await.unwrap();
    assert_eq!(rejected.status(), 503);
    assert_eq!(rejected.headers()[header::RETRY_AFTER], "1");
    assert_eq!(rejected.headers()[header::CONTENT_TYPE], "application/json");
    assert_eq!(first.await.unwrap(), 200);
}

#[tokio::test]
async fn streams_chunks_without_buffering() {
    let (up, _) = spawn_upstream(Duration::ZERO).await;
    let (gw, _) = spawn_gateway(&[up], &[]).await;

    let start = Instant::now();
    let mut resp = client()
        .post(format!("{gw}/v1/stream-short"))
        .send()
        .await
        .unwrap();
    let first = resp.chunk().await.unwrap().unwrap();
    let first_at = start.elapsed();
    assert_eq!(&first[..], b"data: 0\n\n");
    assert!(
        first_at < Duration::from_millis(250),
        "first chunk took {first_at:?}"
    );
    while resp.chunk().await.unwrap().is_some() {}
    assert!(start.elapsed() >= Duration::from_millis(550));
}

#[tokio::test]
async fn client_disconnect_releases_the_slot() {
    let (up, _) = spawn_upstream(Duration::ZERO).await;
    let (gw, state) = spawn_gateway(&[up], &[("GATEWAY_SLOTS_PER_BACKEND", "1")]).await;

    let mut resp = client()
        .post(format!("{gw}/v1/stream-long"))
        .send()
        .await
        .unwrap();
    resp.chunk().await.unwrap().unwrap();
    assert_eq!(state.pool.snapshot()[0].inflight, 1);
    drop(resp);

    let deadline = Instant::now() + Duration::from_secs(3);
    while state.pool.snapshot()[0].inflight != 0 {
        assert!(
            Instant::now() < deadline,
            "slot not released after client disconnect"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn retries_on_connect_error_only() {
    let dead = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap()
    }; // listener dropped: connections are refused
    let (up, _) = spawn_upstream(Duration::ZERO).await;
    let (gw, state) = spawn_gateway(&[dead, up], &[]).await;
    let c = client();

    for _ in 0..3 {
        let resp = c
            .post(format!("{gw}/v1/chat/completions"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
    }
    assert!(state.stats.retries.load(Ordering::Relaxed) >= 1);
    assert_eq!(state.stats.upstream_errors.load(Ordering::Relaxed), 0);
    assert!(
        state
            .pool
            .snapshot()
            .iter()
            .any(|b| b.addr == dead && b.down)
    );
}

#[tokio::test]
async fn oversized_body_is_rejected() {
    let (up, _) = spawn_upstream(Duration::ZERO).await;
    let (gw, _) = spawn_gateway(&[up], &[("GATEWAY_MAX_BODY_BYTES", "16")]).await;
    let resp = client()
        .post(format!("{gw}/v1/chat/completions"))
        .body(vec![b'a'; 64])
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 413);
}
