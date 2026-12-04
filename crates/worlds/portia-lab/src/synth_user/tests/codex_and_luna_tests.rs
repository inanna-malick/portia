use super::*;

#[test]
fn reasoning_and_gpt5_models_omit_temperature_and_default_to_4096_completion_tokens() {
    assert_eq!(DEFAULT_OPENAI_SYNTH_MODEL, "gpt-5-mini");
    assert_eq!(DEFAULT_OPENAI_MAX_COMPLETION_TOKENS, 4096);

    for reasoning_model in [
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-nano",
        "openai/gpt-5-mini",
        "o1",
        "o1-mini",
        "o3",
        "o3-mini",
        "o4-mini",
        "codex-default",
    ] {
        assert!(
            !model_supports_custom_temperature(reasoning_model),
            "{reasoning_model} must omit custom temperature"
        );
    }

    for classic_model in ["gpt-4.1-mini", "gpt-4o", "gpt-4o-mini", "local/qwen-coder"] {
        assert!(
            model_supports_custom_temperature(classic_model),
            "{classic_model} should support custom temperature"
        );
    }

    let coord = RustFixture::new(
        ScenarioLanguage::English,
        RustDomain::BgpNoc,
        8,
        0x5174_7777,
    );

    let transport_gpt5 = MockRecordingChatTransport::with_replies([Ok(
        "Please inspect `bgp_route_dampener` (`RouteDampeningPolicy`) and implement its `todo!()` methods.",
    )]);
    let mut env_gpt5 = OpenAiChatSynthUserEnv::new(transport_gpt5, "");
    assert_eq!(env_gpt5.model(), "gpt-5-mini");
    assert_eq!(env_gpt5.max_completion_tokens(), 4096);
    let _ = env_gpt5.opening_prompt(&coord).expect("gpt-5-mini opening");
    let sent_gpt5 = &env_gpt5.transport().requests[0];
    assert_eq!(sent_gpt5.temperature, None);
    assert_eq!(sent_gpt5.max_completion_tokens, 4096);
    let json_gpt5 = serde_json::to_value(sent_gpt5).unwrap();
    assert!(
        json_gpt5.get("temperature").is_none(),
        "serialized reasoning request must omit `temperature`: {json_gpt5}"
    );

    let transport_o3 = MockRecordingChatTransport::with_replies([Ok(
        "Inspect `bgp_route_dampener` (`RouteDampeningPolicy`) and ask if edge cases need clarification.",
    )]);
    let mut env_o3 = OpenAiChatSynthUserEnv::new(transport_o3, "o3-mini");
    let _ = env_o3.opening_prompt(&coord).expect("o3-mini opening");
    let json_o3 = serde_json::to_value(&env_o3.transport().requests[0]).unwrap();
    assert!(json_o3.get("temperature").is_none());

    let transport_41 = MockRecordingChatTransport::with_replies([Ok(
        "Inspect `bgp_route_dampener` (`RouteDampeningPolicy`) and fill in its `todo!()` stubs.",
    )]);
    let mut env_41 =
        OpenAiChatSynthUserEnv::new(transport_41, "gpt-4.1-mini").with_temperature(0.35);
    let _ = env_41.opening_prompt(&coord).expect("gpt-4.1-mini opening");
    let json_41 = serde_json::to_value(&env_41.transport().requests[0]).unwrap();
    let temp_val = json_41
        .get("temperature")
        .and_then(|v| v.as_f64())
        .expect("gpt-4.1-mini request must serialize `temperature`");
    assert!((temp_val - 0.35).abs() < 1e-6);
}
