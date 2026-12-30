//! `aisix_pii_core::evaluate` exported to JavaScript. Built by
//! `scripts/build-pii-wasm.sh`; the interface is documented on
//! `aisix_pii_core::evaluate`.

use wasm_bindgen::prelude::wasm_bindgen;

/// JSON in, JSON out: see `aisix_pii_core::evaluate`.
#[wasm_bindgen]
pub fn evaluate(input: &str) -> String {
    aisix_pii_core::evaluate(input)
}
