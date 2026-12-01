//! Backend pool with per-backend slot accounting and a bounded wait queue.
//!
//! A slot is taken with a compare-and-swap (never check-then-increment), so a
//! backend never receives more than `slots_per_backend` concurrent requests from
//! this gateway. The slot is released when the [`SlotGuard`] is dropped, which the
//! proxy ties to the end (or abandonment) of the response body stream.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::Duration;

use tokio::sync::Notify;
use tokio::time::Instant;

/// Upper bound between two availability checks while queued, in case a wake-up
/// is missed (for example a backend's cooldown expiring).
const POLL_INTERVAL: Duration = Duration::from_millis(100);

#[derive(Debug)]
struct Backend {
    addr: SocketAddr,
    inflight: AtomicUsize,
    down_until: Mutex<Option<Instant>>,
}

impl Backend {
    fn new(addr: SocketAddr) -> Self {
        Self {
            addr,
            inflight: AtomicUsize::new(0),
            down_until: Mutex::new(None),
        }
    }

    fn is_down(&self, now: Instant) -> bool {
        let guard = self
            .down_until
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        matches!(*guard, Some(until) if until > now)
    }

    fn try_take(&self, slots: usize) -> bool {
        let mut current = self.inflight.load(Ordering::Acquire);
        loop {
            if current >= slots {
                return false;
            }
            match self.inflight.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquireError {
    /// Every slot is busy and the wait queue is full.
    QueueFull,
    /// Waited `queue_timeout` without getting a slot.
    Timeout,
    /// No backend is known or every backend is in cooldown.
    NoBackend,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendSnapshot {
    pub addr: SocketAddr,
    pub inflight: usize,
    pub down: bool,
}

#[derive(Debug)]
pub struct Pool {
    backends: RwLock<Vec<Arc<Backend>>>,
    slots_per_backend: usize,
    max_queue: usize,
    queue_timeout: Duration,
    queued: AtomicUsize,
    notify: Notify,
    round_robin: AtomicUsize,
}

/// Holds one slot on one backend until dropped.
#[derive(Debug)]
pub struct SlotGuard {
    backend: Arc<Backend>,
    pool: Arc<Pool>,
}

impl SlotGuard {
    pub fn addr(&self) -> SocketAddr {
        self.backend.addr
    }
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        self.backend.inflight.fetch_sub(1, Ordering::AcqRel);
        self.pool.notify.notify_one();
    }
}

/// Decrements the queue counter even if the waiting future is cancelled.
struct QueueTicket<'a>(&'a AtomicUsize);

impl Drop for QueueTicket<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl Pool {
    pub fn new(slots_per_backend: usize, max_queue: usize, queue_timeout: Duration) -> Self {
        assert!(slots_per_backend > 0, "slots_per_backend must be >= 1");
        Self {
            backends: RwLock::new(Vec::new()),
            slots_per_backend,
            max_queue,
            queue_timeout,
            queued: AtomicUsize::new(0),
            notify: Notify::new(),
            round_robin: AtomicUsize::new(0),
        }
    }

    pub fn slots_per_backend(&self) -> usize {
        self.slots_per_backend
    }

    pub fn queued(&self) -> usize {
        self.queued.load(Ordering::Acquire)
    }

    pub fn backend_count(&self) -> usize {
        self.read().len()
    }

    pub fn snapshot(&self) -> Vec<BackendSnapshot> {
        let now = Instant::now();
        self.read()
            .iter()
            .map(|b| BackendSnapshot {
                addr: b.addr,
                inflight: b.inflight.load(Ordering::Acquire),
                down: b.is_down(now),
            })
            .collect()
    }

    /// Replaces the backend list. Backends still present keep their counters;
    /// removed ones stay alive (through their guards) until in-flight requests end.
    /// Returns `(added, removed)`.
    pub fn update_backends(&self, addrs: &[SocketAddr]) -> (usize, usize) {
        let mut current = self
            .backends
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        let mut next = Vec::with_capacity(addrs.len());
        let mut added = 0;
        for addr in addrs {
            if next.iter().any(|b: &Arc<Backend>| b.addr == *addr) {
                continue;
            }
            match current.iter().find(|b| b.addr == *addr) {
                Some(existing) => next.push(Arc::clone(existing)),
                None => {
                    added += 1;
                    next.push(Arc::new(Backend::new(*addr)));
                }
            }
        }
        let removed = current
            .iter()
            .filter(|b| !next.iter().any(|n| n.addr == b.addr))
            .count();
        *current = next;
        drop(current);
        if added > 0 {
            self.notify.notify_waiters();
        }
        (added, removed)
    }

    /// Skips `addr` for `cooldown` (after a connection failure).
    pub fn mark_down(&self, addr: SocketAddr, cooldown: Duration) {
        if let Some(b) = self.read().iter().find(|b| b.addr == addr) {
            let mut until = b.down_until.lock().unwrap_or_else(PoisonError::into_inner);
            *until = Some(Instant::now() + cooldown);
        }
    }

    /// Takes a slot on the least-loaded available backend, waiting in the queue if
    /// every slot is busy.
    pub async fn acquire(self: &Arc<Self>) -> Result<SlotGuard, AcquireError> {
        if let Some(guard) = self.try_acquire() {
            return Ok(guard);
        }

        let mut queued = self.queued.load(Ordering::Acquire);
        loop {
            if queued >= self.max_queue {
                return Err(self.unavailable_or(AcquireError::QueueFull));
            }
            match self.queued.compare_exchange_weak(
                queued,
                queued + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => queued = actual,
            }
        }
        let _ticket = QueueTicket(&self.queued);

        let deadline = Instant::now() + self.queue_timeout;
        loop {
            let notified = self.notify.notified();
            if let Some(guard) = self.try_acquire() {
                return Ok(guard);
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(self.unavailable_or(AcquireError::Timeout));
            }
            let wait = (deadline - now).min(POLL_INTERVAL);
            let _ = tokio::time::timeout(wait, notified).await;
        }
    }

    fn try_acquire(self: &Arc<Self>) -> Option<SlotGuard> {
        let now = Instant::now();
        let backends = self.read();
        let n = backends.len();
        if n == 0 {
            return None;
        }
        // Rotate the starting point so equally loaded backends share the work.
        let start = self.round_robin.fetch_add(1, Ordering::Relaxed) % n;
        let mut candidates: Vec<&Arc<Backend>> = (0..n)
            .map(|i| &backends[(start + i) % n])
            .filter(|b| !b.is_down(now))
            .collect();
        candidates.sort_by_key(|b| b.inflight.load(Ordering::Acquire));
        candidates
            .into_iter()
            .find(|b| b.try_take(self.slots_per_backend))
            .map(|b| SlotGuard {
                backend: Arc::clone(b),
                pool: Arc::clone(self),
            })
    }

    fn unavailable_or(&self, otherwise: AcquireError) -> AcquireError {
        let now = Instant::now();
        if self.read().iter().all(|b| b.is_down(now)) {
            AcquireError::NoBackend
        } else {
            otherwise
        }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Vec<Arc<Backend>>> {
        self.backends.read().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn addr(port: u16) -> SocketAddr {
        SocketAddr::from(([127, 0, 0, 1], port))
    }

    fn pool(slots: usize, max_queue: usize, timeout_ms: u64) -> Arc<Pool> {
        Arc::new(Pool::new(
            slots,
            max_queue,
            Duration::from_millis(timeout_ms),
        ))
    }

    fn inflight(p: &Pool) -> Vec<usize> {
        p.snapshot().iter().map(|b| b.inflight).collect()
    }

    #[test]
    fn never_exceeds_slots() {
        let p = pool(3, 0, 0);
        p.update_backends(&[addr(1)]);
        let guards: Vec<_> = (0..5).filter_map(|_| p.try_acquire()).collect();
        assert_eq!(guards.len(), 3);
        assert_eq!(inflight(&p), vec![3]);
        drop(guards);
        assert_eq!(inflight(&p), vec![0]);
    }

    #[test]
    fn spreads_to_least_loaded() {
        let p = pool(4, 0, 0);
        p.update_backends(&[addr(1), addr(2)]);
        let _a = p.try_acquire().unwrap();
        let _b = p.try_acquire().unwrap();
        let _c = p.try_acquire().unwrap();
        let _d = p.try_acquire().unwrap();
        assert_eq!(inflight(&p), vec![2, 2]);
    }

    #[test]
    fn concurrent_takes_respect_cap() {
        let p = pool(5, 0, 0);
        p.update_backends(&[addr(1)]);
        let taken = Arc::new(AtomicUsize::new(0));
        let handles: Vec<_> = (0..16)
            .map(|_| {
                let p = Arc::clone(&p);
                let taken = Arc::clone(&taken);
                std::thread::spawn(move || {
                    if let Some(g) = p.try_acquire() {
                        taken.fetch_add(1, Ordering::SeqCst);
                        std::mem::forget(g); // keep the slot
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(taken.load(Ordering::SeqCst), 5);
        assert_eq!(inflight(&p), vec![5]);
    }

    #[test]
    fn update_keeps_counters_and_removed_backends_alive() {
        let p = pool(2, 0, 0);
        p.update_backends(&[addr(1), addr(2)]);
        let guards: Vec<_> = (0..4).filter_map(|_| p.try_acquire()).collect();
        assert_eq!(p.update_backends(&[addr(2), addr(3)]), (1, 1));
        let snap = p.snapshot();
        assert_eq!(snap.len(), 2);
        assert_eq!(snap[0].addr, addr(2));
        assert_eq!(snap[0].inflight, 2);
        assert_eq!(snap[1].inflight, 0);
        drop(guards); // releasing slots of the removed backend must not panic
        assert_eq!(inflight(&p), vec![0, 0]);
    }

    #[test]
    fn down_backend_is_skipped() {
        let p = pool(4, 0, 0);
        p.update_backends(&[addr(1), addr(2)]);
        p.mark_down(addr(1), Duration::from_secs(60));
        for _ in 0..4 {
            assert_eq!(p.try_acquire().map(|g| g.addr()), Some(addr(2)));
        }
    }

    #[tokio::test]
    async fn waits_then_gets_released_slot() {
        let p = pool(1, 4, 2_000);
        p.update_backends(&[addr(1)]);
        let first = p.acquire().await.unwrap();
        let p2 = Arc::clone(&p);
        let waiter = tokio::spawn(async move { p2.acquire().await.map(|g| g.addr()) });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(p.queued(), 1);
        drop(first);
        let got = tokio::time::timeout(Duration::from_millis(500), waiter)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(got, Ok(addr(1)));
        assert_eq!(p.queued(), 0);
    }

    #[tokio::test]
    async fn queue_full_is_immediate() {
        let p = pool(1, 1, 2_000);
        p.update_backends(&[addr(1)]);
        let _held = p.acquire().await.unwrap();
        let p2 = Arc::clone(&p);
        let _waiter = tokio::spawn(async move { p2.acquire().await.map(|g| g.addr()) });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let start = std::time::Instant::now();
        assert_eq!(p.acquire().await.unwrap_err(), AcquireError::QueueFull);
        assert!(start.elapsed() < Duration::from_millis(50));
    }

    #[tokio::test]
    async fn times_out_and_reports_no_backend() {
        let p = pool(1, 4, 100);
        p.update_backends(&[addr(1)]);
        let _held = p.acquire().await.unwrap();
        assert_eq!(p.acquire().await.unwrap_err(), AcquireError::Timeout);
        assert_eq!(p.queued(), 0);

        let empty = pool(1, 4, 100);
        assert_eq!(empty.acquire().await.unwrap_err(), AcquireError::NoBackend);
    }

    #[tokio::test]
    async fn cancelled_waiter_leaves_queue() {
        let p = pool(1, 4, 5_000);
        p.update_backends(&[addr(1)]);
        let _held = p.acquire().await.unwrap();
        let _ = tokio::time::timeout(Duration::from_millis(50), p.acquire()).await;
        assert_eq!(p.queued(), 0);
    }
}
