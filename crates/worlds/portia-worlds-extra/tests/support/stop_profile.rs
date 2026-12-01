pub fn qwen_stops(base: u32) -> portia_arch::model_identity::ResolvedStopProfile {
    use portia_arch::model_identity::{ResolvedStopProfile, RoleBoundaryRequirement};
    let backend = lark_bpe_proptest::synthetic_checkpoint_vocab(
        base + 16,
        &[
            (base, "<|endoftext|>", true),
            (base + 1, "<|im_start|>", true),
            (base + 2, "<|im_end|>", true),
            (base + 14, "<tool_call>", false),
            (base + 15, "</tool_call>", false),
        ],
    );
    ResolvedStopProfile::from_checkpoint(
        None,
        Some(&serde_json::to_vec(&backend).unwrap()),
        None,
        RoleBoundaryRequirement::GradeDecoded,
    )
    .unwrap()
}

pub fn qwen3_stops() -> &'static portia_arch::model_identity::ResolvedStopProfile {
    static PROFILE: std::sync::LazyLock<portia_arch::model_identity::ResolvedStopProfile> =
        std::sync::LazyLock::new(|| qwen_stops(151_643));
    &PROFILE
}
