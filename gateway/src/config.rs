//! Configuration read from environment variables.

use std::fmt::Display;
use std::net::SocketAddr;
use std::str::FromStr;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct Config {
    /// Address the gateway listens on.
    pub listen: SocketAddr,
    /// `host:port` targets, re-resolved periodically (headless Service names).
    pub backends: Vec<String>,
    /// Concurrent requests allowed per backend. Must match llama-server `--parallel`
    /// divided by the number of gateway replicas.
    pub slots_per_backend: usize,
    /// Requests allowed to wait for a free slot; beyond that the gateway answers 503.
    pub max_queue: usize,
    pub queue_timeout: Duration,
    pub discovery_interval: Duration,
    pub connect_timeout: Duration,
    /// Idle timeout between two reads from the upstream (not a total timeout, so long
    /// streamed generations are not cut).
    pub read_timeout: Duration,
    pub max_body_bytes: usize,
    /// How long a backend is skipped after a connection failure.
    pub down_cooldown: Duration,
}

impl Config {
    pub fn from_env() -> Result<Self, String> {
        Self::from_lookup(|key| std::env::var(key).ok())
    }

    pub fn from_lookup<F>(get: F) -> Result<Self, String>
    where
        F: Fn(&str) -> Option<String>,
    {
        let listen = parse_var(
            &get,
            "GATEWAY_LISTEN",
            SocketAddr::from(([0, 0, 0, 0], 8080)),
        )?;

        let raw = get("GATEWAY_BACKENDS")
            .ok_or("GATEWAY_BACKENDS is required (e.g. llm-spark-pods:8080)")?;
        let backends: Vec<String> = raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect();
        if backends.is_empty() {
            return Err("GATEWAY_BACKENDS is empty".into());
        }
        if let Some(bad) = backends.iter().find(|b| !b.contains(':')) {
            return Err(format!("GATEWAY_BACKENDS entry {bad:?} must be host:port"));
        }

        let slots_per_backend = parse_var(&get, "GATEWAY_SLOTS_PER_BACKEND", 4usize)?;
        if slots_per_backend == 0 {
            return Err("GATEWAY_SLOTS_PER_BACKEND must be >= 1".into());
        }

        Ok(Self {
            listen,
            backends,
            slots_per_backend,
            max_queue: parse_var(&get, "GATEWAY_MAX_QUEUE", 64usize)?,
            queue_timeout: Duration::from_secs(parse_var(
                &get,
                "GATEWAY_QUEUE_TIMEOUT_SECS",
                60u64,
            )?),
            discovery_interval: positive_secs(&get, "GATEWAY_DISCOVERY_INTERVAL_SECS", 5)?,
            connect_timeout: positive_secs(&get, "GATEWAY_CONNECT_TIMEOUT_SECS", 2)?,
            read_timeout: positive_secs(&get, "GATEWAY_READ_TIMEOUT_SECS", 600)?,
            max_body_bytes: parse_var(&get, "GATEWAY_MAX_BODY_BYTES", 32 * 1024 * 1024usize)?,
            down_cooldown: positive_secs(&get, "GATEWAY_DOWN_COOLDOWN_SECS", 5)?,
        })
    }
}

fn parse_var<F, T>(get: &F, key: &str, default: T) -> Result<T, String>
where
    F: Fn(&str) -> Option<String>,
    T: FromStr,
    T::Err: Display,
{
    match get(key) {
        None => Ok(default),
        Some(v) => v.trim().parse().map_err(|e| format!("{key}={v:?}: {e}")),
    }
}

fn positive_secs<F>(get: &F, key: &str, default: u64) -> Result<Duration, String>
where
    F: Fn(&str) -> Option<String>,
{
    let secs: u64 = parse_var(get, key, default)?;
    if secs == 0 {
        return Err(format!("{key} must be >= 1"));
    }
    Ok(Duration::from_secs(secs))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |k| {
            pairs
                .iter()
                .find(|(key, _)| *key == k)
                .map(|(_, v)| (*v).to_string())
        }
    }

    #[test]
    fn defaults_apply() {
        let c =
            Config::from_lookup(lookup(&[("GATEWAY_BACKENDS", "llm-spark-pods:8080")])).unwrap();
        assert_eq!(c.backends, vec!["llm-spark-pods:8080"]);
        assert_eq!(c.slots_per_backend, 4);
        assert_eq!(c.listen.port(), 8080);
        assert_eq!(c.read_timeout, Duration::from_secs(600));
    }

    #[test]
    fn backends_required_and_validated() {
        assert!(Config::from_lookup(lookup(&[])).is_err());
        assert!(Config::from_lookup(lookup(&[("GATEWAY_BACKENDS", " , ")])).is_err());
        assert!(Config::from_lookup(lookup(&[("GATEWAY_BACKENDS", "no-port")])).is_err());
        let c = Config::from_lookup(lookup(&[("GATEWAY_BACKENDS", "a:1, b:2")])).unwrap();
        assert_eq!(c.backends, vec!["a:1", "b:2"]);
    }

    #[test]
    fn rejects_bad_numbers() {
        assert!(
            Config::from_lookup(lookup(&[
                ("GATEWAY_BACKENDS", "a:1"),
                ("GATEWAY_SLOTS_PER_BACKEND", "0")
            ]))
            .is_err()
        );
        assert!(
            Config::from_lookup(lookup(&[
                ("GATEWAY_BACKENDS", "a:1"),
                ("GATEWAY_MAX_QUEUE", "-3")
            ]))
            .is_err()
        );
        assert!(
            Config::from_lookup(lookup(&[
                ("GATEWAY_BACKENDS", "a:1"),
                ("GATEWAY_CONNECT_TIMEOUT_SECS", "0")
            ]))
            .is_err()
        );
    }
}
