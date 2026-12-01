//! Reverse proxy to llama-server: one slot per request, held until the response
//! body has been fully sent or dropped (client disconnect).

use std::sync::atomic::Ordering;

use axum::body::{Body, to_bytes};
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;

use crate::AppState;
use crate::pool::{AcquireError, SlotGuard};

/// RFC 9110 §7.6.1 hop-by-hop headers (plus legacy keep-alive/proxy ones).
const HOP_BY_HOP: [&str; 8] = [
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];

/// One retry, and only when the connection could not be established
/// (nothing was sent to the upstream, so the retry cannot duplicate work).
const MAX_ATTEMPTS: usize = 2;

pub async fn readyz(State(st): State<AppState>) -> StatusCode {
    if st.pool.backend_count() > 0 {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

pub async fn proxy(State(st): State<AppState>, req: Request) -> Response {
    st.stats.requests_total.fetch_add(1, Ordering::Relaxed);
    let (parts, body) = req.into_parts();
    let Ok(body) = to_bytes(body, st.cfg.max_body_bytes).await else {
        st.stats.body_too_large.fetch_add(1, Ordering::Relaxed);
        return error_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            "request body too large or unreadable",
            None,
        );
    };
    let path = parts.uri.path_and_query().map_or("/", |pq| pq.as_str());
    let headers = filter_headers(&parts.headers, &[header::HOST, header::CONTENT_LENGTH]);

    for attempt in 1..=MAX_ATTEMPTS {
        let guard = match st.pool.acquire().await {
            Ok(guard) => guard,
            Err(err) => return reject(&st, err),
        };
        let addr = guard.addr();
        let result = st
            .client
            .request(parts.method.clone(), format!("http://{addr}{path}"))
            .headers(headers.clone())
            .body(body.clone())
            .send()
            .await;
        match result {
            Ok(resp) => return relay(resp, guard),
            Err(err) if err.is_connect() => {
                st.pool.mark_down(addr, st.cfg.down_cooldown);
                drop(guard);
                if attempt < MAX_ATTEMPTS {
                    st.stats.retries.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(%addr, error = %err, "connect failed, retrying on another backend");
                    continue;
                }
                st.stats.upstream_errors.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(%addr, error = %err, "connect failed, giving up");
            }
            Err(err) => {
                st.stats.upstream_errors.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(%addr, error = %err, "upstream request failed");
                let status = if err.is_timeout() {
                    StatusCode::GATEWAY_TIMEOUT
                } else {
                    StatusCode::BAD_GATEWAY
                };
                return error_response(status, "upstream_error", "upstream request failed", None);
            }
        }
    }
    error_response(
        StatusCode::BAD_GATEWAY,
        "upstream_error",
        "no backend reachable",
        None,
    )
}

/// Streams the upstream response back; `guard` lives inside the body stream, so the
/// slot is released when hyper finishes sending the body or drops it on disconnect.
fn relay(resp: reqwest::Response, guard: SlotGuard) -> Response {
    let status = resp.status();
    let headers = filter_headers(resp.headers(), &[header::CONTENT_LENGTH]);
    let stream = resp.bytes_stream().map(move |chunk| {
        let _slot = &guard;
        chunk
    });
    let mut out = Response::new(Body::from_stream(stream));
    *out.status_mut() = status;
    *out.headers_mut() = headers;
    out
}

fn reject(st: &AppState, err: AcquireError) -> Response {
    let (counter, message, retry_after) = match err {
        AcquireError::QueueFull => (
            &st.stats.rejected_queue_full,
            "all backend slots busy and queue full",
            1,
        ),
        AcquireError::Timeout => (
            &st.stats.rejected_timeout,
            "timed out waiting for a free backend slot",
            1,
        ),
        AcquireError::NoBackend => (&st.stats.rejected_no_backend, "no backend available", 5),
    };
    counter.fetch_add(1, Ordering::Relaxed);
    error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        "overloaded",
        message,
        Some(retry_after),
    )
}

/// OpenAI-style error body. Only static strings are interpolated (no escaping needed).
fn error_response(
    status: StatusCode,
    kind: &'static str,
    message: &'static str,
    retry_after_secs: Option<u64>,
) -> Response {
    let body = format!(
        "{{\"error\":{{\"message\":\"{message}\",\"type\":\"{kind}\",\"code\":{}}}}}",
        status.as_u16()
    );
    let mut resp = (status, [(header::CONTENT_TYPE, "application/json")], body).into_response();
    if let Some(secs) = retry_after_secs {
        resp.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from(secs));
    }
    resp
}

/// Copies headers, dropping hop-by-hop ones, those named in `Connection`, and `extra`.
fn filter_headers(src: &HeaderMap, extra: &[HeaderName]) -> HeaderMap {
    let connection_tokens: Vec<String> = src
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    let mut out = HeaderMap::with_capacity(src.len());
    for (name, value) in src {
        let n = name.as_str();
        if HOP_BY_HOP.contains(&n)
            || extra.contains(name)
            || connection_tokens.iter().any(|t| t == n)
        {
            continue;
        }
        out.append(name.clone(), value.clone());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_hop_by_hop_and_connection_listed_headers() {
        let mut h = HeaderMap::new();
        h.insert(
            header::CONNECTION,
            HeaderValue::from_static("keep-alive, X-Secret-Hop"),
        );
        h.insert("x-secret-hop", HeaderValue::from_static("1"));
        h.insert(
            header::TRANSFER_ENCODING,
            HeaderValue::from_static("chunked"),
        );
        h.insert(header::HOST, HeaderValue::from_static("example"));
        h.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer x"));
        h.append("x-multi", HeaderValue::from_static("a"));
        h.append("x-multi", HeaderValue::from_static("b"));

        let out = filter_headers(&h, &[header::HOST]);
        assert!(out.get(header::CONNECTION).is_none());
        assert!(out.get("x-secret-hop").is_none());
        assert!(out.get(header::TRANSFER_ENCODING).is_none());
        assert!(out.get(header::HOST).is_none());
        assert_eq!(out.get(header::AUTHORIZATION).unwrap(), "Bearer x");
        assert_eq!(out.get_all("x-multi").iter().count(), 2);
    }
}
