//! A program that brings its own `aisix-hooks` depends on where the gateway
//! uses the macros. Nothing else in this workspace fails when a use goes away.

#[test]
fn the_request_being_served_is_declared_through_the_hook() {
    let source = include_str!("../../aisix-proxy/src/attribution.rs");
    assert!(source.contains(
        "\naisix_hooks::request_local! {\n    static CURRENT: Arc<RequestAttribution>;\n}\n"
    ));
    assert!(!source.contains("tokio::task_local!"));
}

#[test]
fn the_receiver_of_guardrail_runs_is_named_through_the_hook() {
    let source = include_str!("../../aisix-server/src/main.rs");
    assert!(source.contains(
        "\n                Some(aisix_hooks::guardrail_metrics_sink!(metrics.clone())),\n"
    ));
    assert_eq!(source.matches("LiveGuardrailIndex::new").count(), 1);
}
