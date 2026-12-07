//! Exact `BlockAttnRes`, `UnweightedRMSNorm` / `WeightedRMSNorm`, `SoftcappedSwiGLU`,
//! 4-tap `post_mlp_convolution` (`ShortConv`), and `Coda` `layers.23` readout calculus in `fp64`.

use super::{
    InklingCompilerError, INKLING_GATE_SOFTCAP, INKLING_LOGIT_SOFTCAP,
    INKLING_RMS_EPS, INKLING_UP_SOFTCAP, SCONV_KERNEL_SIZE,
};
use faer::Mat;
use portia_core::{LoopSiteCoord, RecurrentLoopTopology};
use portia_numerics::{dot_f64, l2_norm, OrthonormalSubspace, StateMatrix};
use std::collections::{BTreeMap, BTreeSet};

mod normalization;
pub(crate) use normalization::sigmoid_f64;
pub use normalization::{
    softcapped_gate_fn, softcapped_swiglu, softcapped_up_fn, unweighted_rms_jacobian,
    unweighted_rms_jvp, unweighted_rms_norm, unweighted_rms_scale, weighted_rms_norm,
};
mod attention;
pub use attention::{
    block_attn_res_forward, block_attn_res_jacobian, block_attn_res_multi_query_forward,
    block_attn_res_multi_query_jacobian, BlockAttnResForwardResult, BlockAttnResJacobianResult,
};
mod short_conv;
pub use short_conv::{compute_sconv_wake_profile, ShortConvWeights, MIN_STATIC_SCONV_CURSOR_GAIN};
mod coda;
pub use coda::{
    coda_direct_readout_forward, coda_h_final_cotangent, compute_coda_l23_readout_target,
    project_orthogonal_two_pass, CodaReadoutOptions, CodaReadoutTarget,
};
mod readers;
pub use readers::{
    collect_causal_downstream_queries, compute_causal_site_readout_target,
    discover_top_k_rms_outlier_coords, discover_top_k_rms_outlier_coords_with_eps,
    merge_outlier_coords_with_empirical, site_feeds_cross_loop_messages, InklingReaderQueryBank,
};
