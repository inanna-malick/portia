//! Shared adversarial `proptest` leaf strategies (`ADR-15`).
//!
//! Exposes boundary-heavy coordinate and hostile `tml_v0` / JSON string generators so parallel
//! station test suites never default to sanitized `[a-z0-9_]+` toy strings.

use super::{LayerIndex, LoopSiteCoord, RecurrentLoopTopology, VisitIndex, VisitStepIndex};
use proptest::prelude::*;
use proptest::strategy::BoxedStrategy;

/// Adversarial `LoopSiteCoord` strategy mixing critical `Inkling2Loop` boundary sites
/// (`0@0`, `5@0` Global, `6@0..2` loop entry, `17@0..2` Global loop exit, `18@0` coda, `23@0` sink)
/// with uniform `0..48` unrolled `VisitStepIndex` sites (`ADR-03`, `ADR-15`).
pub fn arb_loop_site_coord() -> BoxedStrategy<LoopSiteCoord> {
    let boundary = prop_oneof![
        Just(LoopSiteCoord::new(LayerIndex(0), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(5), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(6), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(6), VisitIndex(1))),
        Just(LoopSiteCoord::new(LayerIndex(6), VisitIndex(2))),
        Just(LoopSiteCoord::new(LayerIndex(17), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(17), VisitIndex(1))),
        Just(LoopSiteCoord::new(LayerIndex(17), VisitIndex(2))),
        Just(LoopSiteCoord::new(LayerIndex(18), VisitIndex(0))),
        Just(LoopSiteCoord::new(LayerIndex(23), VisitIndex(0))),
    ];
    let uniform = (0usize..48).prop_map(|step| {
        RecurrentLoopTopology::INKLING_2_MINI_3PASS
            .step_to_site(VisitStepIndex(step))
            .unwrap_or(LoopSiteCoord::new(LayerIndex(0), VisitIndex(0)))
    });
    prop_oneof![3 => boundary, 5 => uniform].boxed()
}

/// Hostile UTF-8 string generator embedding escaped quotes, backslashes, `\u003c`, newlines,
/// unicode, and literal `tml_v0` / ChatML control-token substrings (`<|end_message|>`,
/// `<|content_invoke_tool_json|>`, `<|unused_200054|>`, `</tool_response>`) (`ADR-12`, `ADR-15`).
pub fn arb_hostile_tml_string() -> BoxedStrategy<String> {
    let atom = prop_oneof![
        Just(String::new()),
        Just("\"".to_string()),
        Just("\\\"".to_string()),
        Just("\\\\".to_string()),
        Just("\\\\\"".to_string()),
        Just("\\u003c".to_string()),
        Just("\\u003e".to_string()),
        Just("\\u007b".to_string()),
        Just("\\u0000".to_string()),
        Just("\n\r\t".to_string()),
        Just("\u{00a0}\u{3000}".to_string()),
        Just("<|end_message|>".to_string()),
        Just("<|content_model_end_sampling|>".to_string()),
        Just("<|model_end_sampling|>".to_string()),
        Just("<|message_model|><|content_thinking|>".to_string()),
        Just("<|message_tool|><|content_text|>".to_string()),
        Just("<|content_invoke_tool_json|>".to_string()),
        Just("<|unused_200054|>".to_string()),
        Just("</tool_response><|im_end|>".to_string()),
        Just("<|im_start|>assistant\n".to_string()),
        Just("{\"name\":\"bash\",\"args\":{\"cmd\":\"echo hi\"}}".to_string()),
        "[ -~\\u{00a0}-\\u{03ff}]{1,24}",
    ];
    proptest::collection::vec(atom, 0..=4)
        .prop_map(|parts| parts.concat())
        .boxed()
}

/// Hostile JSON string leaf generator embedding quote/backslash escapes, RFC 8259 Unicode escapes,
/// whitespace, and `tml_v0` / ChatML delimiter literals (`ADR-15`).
pub fn arb_hostile_json_string() -> BoxedStrategy<String> {
    let json_atom = prop_oneof![
        arb_hostile_tml_string(),
        Just("{\"args\":{},\"name\":\"rg\"}".to_string()),
        Just("line1\\nline2\\\"quoted\\\"".to_string()),
        Just("<sql>SELECT 1;</sql>".to_string()),
    ];
    json_atom.boxed()
}

#[cfg(test)]
mod tests {
    use super::*;

    proptest! {
        #[test]
        fn prop_arb_loop_site_coord_and_hostile_strings_preserve_domain_invariants(
            coord in arb_loop_site_coord(),
            tml_s in arb_hostile_tml_string(),
            json_s in arb_hostile_json_string(),
        ) {
            let topo = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
            let step = topo.site_to_step(coord).expect("valid 48-visit site");
            prop_assert_eq!(topo.step_to_site(step), Some(coord));
            let wire = coord.to_wire_key();
            prop_assert_eq!(wire.parse::<LoopSiteCoord>().ok(), Some(coord));

            // Hostile strings must remain valid UTF-8 and survive serde_json escaping round-trips.
            let encoded_tml = serde_json::to_string(&tml_s).expect("json encode tml");
            let decoded_tml: String = serde_json::from_str(&encoded_tml).expect("json decode tml");
            prop_assert_eq!(decoded_tml, tml_s);

            let encoded_json = serde_json::to_string(&json_s).expect("json encode hostile json");
            let decoded_json: String = serde_json::from_str(&encoded_json).expect("json decode hostile json");
            prop_assert_eq!(decoded_json, json_s);
        }
    }
}
