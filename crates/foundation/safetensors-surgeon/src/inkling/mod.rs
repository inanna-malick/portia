//! `Inkling-2-Mini` (`Inkling2Loop`) `MXFP8` `1x32` codec, 3D MoE widening planner,
//! zero-widening in-place native MoE alcove surgeon, Modula hypersphere vocabulary
//! row projection, and zero-resize special-token tokenizer rewriter.

mod alcove;
mod coords;
mod mxfp8;
mod plan;
mod tokenizer;

pub use alcove::{
    project_modula_embed_row, project_modula_unembed_row, project_sphere_f64_to_f32,
    verify_modula_vocab_patch_norms, AlcoveRouterBiasGate, InklingAlcovePatchPlan,
    InklingAlcovePayload, InklingDormantAlcoveSpec, L23AttentionGeodesicPatchSpec,
    VerifiedQuietAlcove, L23_LAW7_QUARTET_ALCOVES, UPSTREAM_QUIET_ALCOVES,
};
pub use coords::{ExoPatchableTokenId, ExpertIndex, LayerIndex};
pub use mxfp8::{
    decode_f8_e4m3fn, dequantize_mxfp8_1x32, e8m0_to_f32, encode_f8_e4m3fn, quantize_mxfp8_1x32,
    quantize_mxfp8_1x32_into, MXFP8_BLOCK_SIZE, MXFP8_E4M3_MAX, MXFP8_NEUTRAL_SCALE_E8M0,
};
pub use plan::{
    detect_inkling_key_layout, GateUpPacking, InklingExpertPayload, InklingKeyLayout,
    InklingLayerExpertSpec, InklingMoEWidenPlan, VocabRowPatchSpec,
};
pub use tokenizer::{
    patch_inkling_tokenizer_dir, RewrittenSpecialTokens, SpecialTokenRewriteSpec,
    INKLING_IMAGE_TOKEN_ID, INKLING_UNPADDED_VOCAB_SIZE, INKLING_VOCAB_SIZE,
};
