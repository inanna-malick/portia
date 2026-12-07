use std::collections::BTreeMap;

use crate::{
    HydratedInklingSkeleton, InklingCheckpointConfig, InklingReaderQueryBank, ShortConvWeights,
    SkeletonKeyLayout, SkeletonVocabMetadata, RUNG1_MXFP8_QUIET_ALCOVES,
};
use portia_core::coords::RecurrentLoopTopology;
use portia_numerics::StateMatrix;

pub(super) const D: usize = 64;

pub(super) fn axis(i: usize) -> Vec<f64> {
    let mut row = vec![0.0; D];
    row[i] = 1.0;
    row
}

fn matrix(rows: Vec<Vec<f64>>) -> StateMatrix {
    StateMatrix::from_rows("synthetic checkpoint rows", &rows).unwrap()
}

pub(super) fn skeleton() -> HydratedInklingSkeleton {
    let config = InklingCheckpointConfig {
        hidden_size: D,
        moe_intermediate_size: 32,
        ..Default::default()
    };
    let topology = RecurrentLoopTopology::INKLING_2_MINI_3PASS;
    let layers = 0..config.num_hidden_layers;
    let reader_query = matrix(vec![axis(63)]);
    let attention_queries = layers
        .clone()
        .skip(1)
        .map(|layer| {
            let queries = if layer % 6 == 5 { 3 } else { 1 };
            (layer, matrix(vec![axis(63); queries]))
        })
        .collect();
    let reader_query_bank = InklingReaderQueryBank::try_new(
        topology,
        D,
        attention_queries,
        layers.clone().map(|l| (l, reader_query.clone())).collect(),
        reader_query,
        None,
    )
    .unwrap();

    // A unit cursor gain preserves the measured native write in the synthetic model.
    let sconv = ShortConvWeights::from_cursor_tap(
        vec![5_f64.sqrt() - 1.0; D],
        Some(std::array::from_fn(|_| vec![0.0; D])),
        config.conv_kernel_size,
    )
    .unwrap();
    let sconv_by_layer: BTreeMap<_, _> = layers.clone().map(|l| (l, sconv.clone())).collect();
    let base_router = matrix(vec![vec![0.0; D]; config.n_routed_experts]);
    let routers = layers
        .clone()
        .map(|layer| {
            let mut bias = vec![-0.02; config.n_routed_experts];
            for room in RUNG1_MXFP8_QUIET_ALCOVES {
                if room.layer_index().get() == layer {
                    bias[room.expert_index().as_usize()] = -0.45;
                }
            }
            (layer, (base_router.clone(), bias))
        })
        .collect();

    let vocab_metadata = SkeletonVocabMetadata {
        source_key_layout: SkeletonKeyLayout::HfCausalLm,
        embed_key: "model.embed_tokens.weight".into(),
        lm_head_key: "lm_head.weight".into(),
        embed_shape: vec![config.unpadded_vocab_size, D],
        lm_head_shape: vec![config.unpadded_vocab_size, D],
        embed_dtype: "BF16".into(),
        lm_head_dtype: "BF16".into(),
        unpadded_vocab_size: config.unpadded_vocab_size,
    };
    let special_token_ids: Vec<u32> = (199_998..200_058).collect();
    let lexical_token_ids: Vec<u32> = (0..34).collect();
    let special_embed_rows = matrix(
        (0..special_token_ids.len())
            .map(|i| axis(42 + i % 16))
            .collect(),
    );
    // Both native opcode donors read the same neutral carrier. Each lexical tint has
    // a separate orthogonal component, so the ISA rows can split their partition.
    let special_lm_head_rows = matrix(vec![axis(36); special_token_ids.len()]);
    let lexical_embed_rows = matrix((0..lexical_token_ids.len()).map(axis).collect());
    let lexical_lm_head_rows = matrix((0..lexical_token_ids.len()).map(axis).collect());
    HydratedInklingSkeleton {
        config,
        topology,
        reader_query_bank,
        post_attn_sconv: sconv_by_layer.clone(),
        post_mlp_sconv: sconv_by_layer,
        routers,
        final_norm_weight: vec![1.0; D],
        final_input_norm_weight: Some(vec![1.0; D]),
        embed_norm_weight: vec![1.0; D],
        post_attn_norm_weights: layers.map(|l| (l, vec![1.0; D])).collect(),
        vocab_metadata,
        special_token_ids,
        special_embed_rows: Some(special_embed_rows),
        special_lm_head_rows: Some(special_lm_head_rows),
        lexical_token_ids,
        lexical_embed_rows: Some(lexical_embed_rows),
        lexical_lm_head_rows: Some(lexical_lm_head_rows),
        l23_sink_proj: Some(matrix(vec![axis(39); 16])),
        l23_o_gate_proj: Some(matrix(vec![axis(39); D])),
    }
}
