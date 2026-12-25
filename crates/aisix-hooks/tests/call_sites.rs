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
