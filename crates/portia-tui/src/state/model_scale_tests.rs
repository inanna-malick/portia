use super::*;

#[test]
fn canonical_architecture_tuple_uses_token_delimited_scale_parsing_without_substring_collisions() {
    let qwen3_32b = TuiModelScaleSpec::from_model_name("Qwen3-32B");
    assert_eq!(qwen3_32b.num_layers, 64);
    assert_eq!(qwen3_32b.hidden_dim, 5120);
    assert_ne!(
        qwen3_32b.hidden_dim, 2048,
        "Qwen3-32B must not misroute to 2B"
    );

    let qwen3_14b = TuiModelScaleSpec::from_model_name("Qwen3-14B");
    assert_eq!(qwen3_14b.num_layers, 40);
    assert_eq!(qwen3_14b.hidden_dim, 5120);
    assert_ne!(
        qwen3_14b.hidden_dim, 2560,
        "Qwen3-14B must not misroute to 4B"
    );

    let qwen35_19b = TuiModelScaleSpec::from_model_name("Qwen3.5-1.9B");
    assert_eq!(qwen35_19b.num_layers, 24);
    assert_eq!(qwen35_19b.hidden_dim, 2048);
    assert_ne!(
        qwen35_19b.hidden_dim, 4096,
        "Qwen3.5-1.9B must not misroute to 9B"
    );

    let qwen35_9b = TuiModelScaleSpec::from_model_name("Qwen/Qwen3.5-9B");
    assert_eq!(qwen35_9b.num_layers, 32);
    assert_eq!(qwen35_9b.hidden_dim, 4096);
    assert_eq!(qwen35_9b.base_intermediate_size, 12288);
    assert_eq!(qwen35_9b.router_layer, 30);

    let snap_9b =
        TuiModelScaleSpec::from_model_name("/models/models--Qwen--Qwen3.5-9B-Base/snapshots/2b");
    assert_eq!(snap_9b.num_layers, 32);
    assert_eq!(snap_9b.hidden_dim, 4096);
}
