use std::process::ExitCode;

use llm_gateway::config::Config;
use llm_gateway::{AppState, discovery, router};

#[tokio::main]
async fn main() -> ExitCode {
    // Pas de codes couleur ANSI hors terminal (logs de conteneur lisibles dans la console OpenShift).
    tracing_subscriber::fmt()
        .with_target(false)
        .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stdout()))
        .init();

    let cfg = match Config::from_env() {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!("configuration error: {e}");
            return ExitCode::from(2);
        }
    };
    let state = match AppState::new(cfg) {
        Ok(state) => state,
        Err(e) => {
            eprintln!("cannot build HTTP client: {e}");
            return ExitCode::FAILURE;
        }
    };
    let cfg = state.cfg.clone();
    tracing::info!(
        listen = %cfg.listen,
        backends = ?cfg.backends,
        slots_per_backend = cfg.slots_per_backend,
        max_queue = cfg.max_queue,
        "starting llm-gateway"
    );

    tokio::spawn(discovery::run(
        state.pool.clone(),
        cfg.backends.clone(),
        cfg.discovery_interval,
    ));

    let listener = match tokio::net::TcpListener::bind(cfg.listen).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("cannot listen on {}: {e}", cfg.listen);
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = axum::serve(listener, router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        eprintln!("server error: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

/// SIGTERM (Kubernetes) or Ctrl-C: stop accepting, let in-flight streams finish.
async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut s) => {
                s.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
    tracing::info!("shutdown signal received, draining");
}
