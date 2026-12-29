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
fn every_guardrail_chain_is_resolved_through_the_hook() {
    let mut dirs = vec![concat!(env!("CARGO_MANIFEST_DIR"), "/../aisix-proxy/src").into()];
    let mut source = String::new();
    while let Some(dir) = dirs.pop() {
        for entry in std::fs::read_dir::<std::path::PathBuf>(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                dirs.push(path);
            } else {
                source += &std::fs::read_to_string(path).unwrap();
            }
        }
    }
    source.retain(|c| !c.is_whitespace());
    assert!(source.contains(
        "letchain=aisix_hooks::guardrail_chain!(self,self.guardrail_index.resolve(context));"
    ));
    assert_eq!(source.matches("guardrail_index.resolve(").count(), 1);
}
