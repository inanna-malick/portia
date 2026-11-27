//! `states.safetensors` (`BF16 [N_anchors, n_sites, D]`) open-FD readers, lossless hydrator,
//! atomic writer, and orphan-row truncator (`[R2-15]`).

use super::{bundle_io_err, sibling_tmp_path, D1_BUNDLE_SCHEMA_VERSION};
use crate::inkling::{HydratedLabStatesBundle, InklingCompilerError};
use half::{bf16, f16};
use memmap2::MmapOptions;
use portia_core::coords::RecurrentLoopTopology;
use safetensors::tensor::{serialize_to_file, Dtype, SafeTensors, TensorView};
use std::collections::{BTreeMap, HashMap};
use std::fs::{File, OpenOptions};
use std::path::Path;

#[cfg(test)]
mod slab_append_tests;

mod views;
use views::StateTensorViews;
mod tensors;
pub use tensors::D1StatesTensors;
mod optional_rows;
pub use optional_rows::{merge_optional_row_bf16, MergedOptionalBf16Rows};
mod hydrate;
pub use hydrate::{hydrate_lab_states_from_open_file, read_d1_states_safetensors};
mod write;
pub use write::write_states_safetensors_atomic;
use write::write_tensor_views_atomic;
mod append;
pub use append::{append_d1_states_safetensors, truncate_d1_states_safetensors_to_anchors};
