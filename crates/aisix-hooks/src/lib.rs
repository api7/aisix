//! The places where a program that embeds the gateway can attach its own code.
//!
//! Every macro here expands to exactly the code it stands for, so the gateway
//! is the same program with or without it. A program that embeds the gateway
//! can have Cargo use an `aisix-hooks` of its own instead, whose macros expand
//! to that code plus its own. Cargo only warns when such a replacement does not
//! apply, so the program has to check that its own macros were used.

/// Declares the task-local that holds the request being served.
#[macro_export]
macro_rules! request_local {
    ($($declaration:tt)*) => {
        ::tokio::task_local! { $($declaration)* }
    };
}

/// Names the `GuardrailMetricsSink` that hears of every run of a guardrail.
/// `$sink` is the gateway's own, an `Arc<Metrics>`.
#[macro_export]
macro_rules! guardrail_metrics_sink {
    ($sink:expr) => {
        $sink
    };
}
