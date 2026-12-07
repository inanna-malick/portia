use super::*;

/// Raw `bfloat16` activation payload written to or read from `states.safetensors`.
#[derive(Debug, Clone, PartialEq)]
pub struct D1StatesTensors {
    pub site_visits: Vec<i16>,
    pub n_anchors: usize,
    pub hidden_size: usize,
    pub mlp_in_bf16: Vec<bf16>,
    pub resid_post_bf16: Vec<bf16>,
    pub h_final_bf16: Option<Vec<bf16>>,
    pub h_final_present: Option<Vec<bool>>,
    pub final_input_alpha_bf16: Option<Vec<bf16>>,
    pub final_input_alpha_cols: usize,
    pub final_input_alpha_present: Option<Vec<bool>>,
    pub captured_lm_head_token_ids: Vec<i32>,
    pub captured_lm_head_rows_bf16: Vec<bf16>,
    pub extra_metadata: BTreeMap<String, String>,
}

impl D1StatesTensors {
    /// Construct validated `BF16` state tensors from `f32` slices (`[n_anchors, n_sites, hidden_size]`).
    pub fn from_f32_slices(
        site_visits: Vec<i16>,
        n_anchors: usize,
        hidden_size: usize,
        mlp_in: &[f32],
        resid_post: &[f32],
        h_final: Option<&[f32]>,
    ) -> Result<Self, InklingCompilerError> {
        if site_visits.is_empty() || hidden_size == 0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "D1StatesTensors::from_f32_slices",
                reason: "site_visits must be non-empty and hidden_size >= 1".to_string(),
            });
        }
        let max_visits = RecurrentLoopTopology::INKLING_2_MINI_3PASS.total_visit_steps() as i16;
        for &sv in &site_visits {
            if sv < 0 || sv >= max_visits {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "D1StatesTensors::site_visits",
                    reason: format!("site_visits entry {sv} out of range 0..{max_visits}"),
                });
            }
        }
        let expected_len = n_anchors * site_visits.len() * hidden_size;
        if mlp_in.len() != expected_len || resid_post.len() != expected_len {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "D1StatesTensors::from_f32_slices",
                expected: expected_len,
                actual: mlp_in.len().min(resid_post.len()),
            });
        }
        if mlp_in.iter().any(|v| !v.is_finite()) || resid_post.iter().any(|v| !v.is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "D1StatesTensors::from_f32_slices",
            });
        }
        let h_final_bf16 = match h_final {
            Some(hf) => {
                if hf.len() != n_anchors * hidden_size {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "D1StatesTensors::h_final",
                        expected: n_anchors * hidden_size,
                        actual: hf.len(),
                    });
                }
                if hf.iter().any(|v| !v.is_finite()) {
                    return Err(InklingCompilerError::NonFinite {
                        context: "D1StatesTensors::h_final",
                    });
                }
                Some(hf.iter().copied().map(bf16::from_f32).collect())
            }
            None => None,
        };
        let h_final_present = h_final_bf16.as_ref().map(|_| vec![true; n_anchors]);
        Ok(Self {
            site_visits,
            n_anchors,
            hidden_size,
            mlp_in_bf16: mlp_in.iter().copied().map(bf16::from_f32).collect(),
            resid_post_bf16: resid_post.iter().copied().map(bf16::from_f32).collect(),
            h_final_bf16,
            h_final_present,
            final_input_alpha_bf16: None,
            final_input_alpha_cols: 0,
            final_input_alpha_present: None,
            captured_lm_head_token_ids: Vec::new(),
            captured_lm_head_rows_bf16: Vec::new(),
            extra_metadata: BTreeMap::new(),
        })
    }

    /// Merge sorted unique `(d1_captured_lm_head_token_ids, d1_captured_lm_head_rows)` into `self`.
    pub fn merge_captured_lm_head_table(
        &mut self,
        incoming_ids: &[i32],
        incoming_rows_bf16: &[bf16],
    ) -> Result<(), InklingCompilerError> {
        if incoming_ids.is_empty() && incoming_rows_bf16.is_empty() {
            return Ok(());
        }
        let expected_len = incoming_ids.len() * self.hidden_size;
        if incoming_rows_bf16.len() != expected_len {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "D1StatesTensors::merge_captured_lm_head_table",
                expected: expected_len,
                actual: incoming_rows_bf16.len(),
            });
        }
        for &tid in incoming_ids {
            if tid < 0 {
                return Err(InklingCompilerError::InvalidSpec {
                    context: "D1StatesTensors::merge_captured_lm_head_table",
                    reason: format!("negative captured lm_head token_id={tid}"),
                });
            }
        }
        if incoming_rows_bf16.iter().any(|v| !v.to_f32().is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "D1StatesTensors::merge_captured_lm_head_table",
            });
        }
        let d = self.hidden_size;
        let mut by_tid: BTreeMap<i32, Vec<bf16>> = BTreeMap::new();
        for (idx, &tid) in self.captured_lm_head_token_ids.iter().enumerate() {
            let s = idx * d;
            by_tid.insert(tid, self.captured_lm_head_rows_bf16[s..s + d].to_vec());
        }
        for (idx, &tid) in incoming_ids.iter().enumerate() {
            let s = idx * d;
            by_tid
                .entry(tid)
                .or_insert_with(|| incoming_rows_bf16[s..s + d].to_vec());
        }
        self.captured_lm_head_token_ids = by_tid.keys().copied().collect();
        self.captured_lm_head_rows_bf16.clear();
        self.captured_lm_head_rows_bf16.reserve(by_tid.len() * d);
        for row in by_tid.into_values() {
            self.captured_lm_head_rows_bf16.extend_from_slice(&row);
        }
        Ok(())
    }

    /// Attach an explicit per-anchor `h_final_present` mask, zeroing unmeasured rows in `h_final_bf16`
    /// (or dropping `h_final_bf16` if zero rows remain measured).
    pub fn with_h_final_present(
        mut self,
        present: Vec<bool>,
    ) -> Result<Self, InklingCompilerError> {
        if present.len() != self.n_anchors {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "D1StatesTensors::with_h_final_present",
                expected: self.n_anchors,
                actual: present.len(),
            });
        }
        if !present.iter().any(|&b| b) {
            self.h_final_bf16 = None;
            self.h_final_present = None;
            return Ok(self);
        }
        let Some(ref mut hf) = self.h_final_bf16 else {
            return Err(InklingCompilerError::InvalidSpec {
                context: "D1StatesTensors::with_h_final_present",
                reason: "cannot mark h_final_present=true when h_final_bf16 is None".to_string(),
            });
        };
        if hf.len() != self.n_anchors * self.hidden_size {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "D1StatesTensors::with_h_final_present::h_final_len",
                expected: self.n_anchors * self.hidden_size,
                actual: hf.len(),
            });
        }
        for (row_idx, &is_present) in present.iter().enumerate() {
            if !is_present {
                let start = row_idx * self.hidden_size;
                hf[start..start + self.hidden_size].fill(bf16::ZERO);
            }
        }
        self.h_final_present = Some(present);
        Ok(self)
    }

    /// Attach per-anchor `final_input_alpha` reader weights (`[n_anchors, cols]`) and optional presence mask.
    pub fn with_final_input_alpha_f32(
        mut self,
        cols: usize,
        alpha: &[f32],
        present: Option<Vec<bool>>,
    ) -> Result<Self, InklingCompilerError> {
        if cols == 0 {
            return Err(InklingCompilerError::InvalidSpec {
                context: "D1StatesTensors::with_final_input_alpha_f32",
                reason: "cols must be >= 1".to_string(),
            });
        }
        if alpha.len() != self.n_anchors * cols {
            return Err(InklingCompilerError::DimensionMismatch {
                context: "D1StatesTensors::with_final_input_alpha_f32",
                expected: self.n_anchors * cols,
                actual: alpha.len(),
            });
        }
        if alpha.iter().any(|v| !v.is_finite()) {
            return Err(InklingCompilerError::NonFinite {
                context: "D1StatesTensors::with_final_input_alpha_f32",
            });
        }
        let mask = match present {
            Some(m) => {
                if m.len() != self.n_anchors {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "D1StatesTensors::with_final_input_alpha_f32::present",
                        expected: self.n_anchors,
                        actual: m.len(),
                    });
                }
                m
            }
            None => vec![true; self.n_anchors],
        };
        if !mask.iter().any(|&b| b) {
            self.final_input_alpha_bf16 = None;
            self.final_input_alpha_cols = 0;
            self.final_input_alpha_present = None;
            return Ok(self);
        }
        let mut buf: Vec<bf16> = alpha.iter().copied().map(bf16::from_f32).collect();
        for (row_idx, &is_present) in mask.iter().enumerate() {
            if !is_present {
                let start = row_idx * cols;
                buf[start..start + cols].fill(bf16::ZERO);
            }
        }
        self.final_input_alpha_bf16 = Some(buf);
        self.final_input_alpha_cols = cols;
        self.final_input_alpha_present = Some(mask);
        Ok(self)
    }

    /// Validate and return the effective per-anchor `h_final_present` mask (`None` iff zero rows have `h_final`).
    pub fn effective_h_final_present(&self) -> Result<Option<Vec<bool>>, InklingCompilerError> {
        match (&self.h_final_bf16, &self.h_final_present) {
            (None, None) => Ok(None),
            (None, Some(mask)) => {
                if mask.len() != self.n_anchors {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "D1StatesTensors::h_final_present",
                        expected: self.n_anchors,
                        actual: mask.len(),
                    });
                }
                if mask.iter().any(|&b| b) {
                    return Err(InklingCompilerError::InvalidSpec {
                        context: "D1StatesTensors::h_final_present",
                        reason: "h_final_present has true entries while h_final_bf16 is None"
                            .to_string(),
                    });
                }
                Ok(None)
            }
            (Some(_), None) => Ok(Some(vec![true; self.n_anchors])),
            (Some(_), Some(mask)) => {
                if mask.len() != self.n_anchors {
                    return Err(InklingCompilerError::DimensionMismatch {
                        context: "D1StatesTensors::h_final_present",
                        expected: self.n_anchors,
                        actual: mask.len(),
                    });
                }
                if !mask.iter().any(|&b| b) {
                    Ok(None)
                } else {
                    Ok(Some(mask.clone()))
                }
            }
        }
    }

    /// Construct zero-initialized `BF16` state tensors (`[n_anchors, n_sites, hidden_size]`).
    pub fn zeros(
        site_visits: Vec<i16>,
        n_anchors: usize,
        hidden_size: usize,
    ) -> Result<Self, InklingCompilerError> {
        let len = n_anchors * site_visits.len() * hidden_size;
        Self::from_f32_slices(
            site_visits,
            n_anchors,
            hidden_size,
            &vec![0.0_f32; len],
            &vec![0.0_f32; len],
            None,
        )
    }

    /// Truncate trailing anchor rows down to `max_anchors` in-place.
    pub fn truncate_anchors(&mut self, max_anchors: usize) {
        if max_anchors < self.n_anchors {
            let stride = self.site_visits.len() * self.hidden_size;
            self.mlp_in_bf16.truncate(max_anchors * stride);
            self.resid_post_bf16.truncate(max_anchors * stride);
            if let Some(ref mut hf) = self.h_final_bf16 {
                hf.truncate(max_anchors * self.hidden_size);
            }
            if let Some(ref mut mask) = self.h_final_present {
                mask.truncate(max_anchors);
                if !mask.iter().any(|&b| b) {
                    self.h_final_bf16 = None;
                    self.h_final_present = None;
                }
            }
            if let Some(ref mut alpha) = self.final_input_alpha_bf16 {
                alpha.truncate(max_anchors * self.final_input_alpha_cols);
            }
            if let Some(ref mut amask) = self.final_input_alpha_present {
                amask.truncate(max_anchors);
                if !amask.iter().any(|&b| b) {
                    self.final_input_alpha_bf16 = None;
                    self.final_input_alpha_cols = 0;
                    self.final_input_alpha_present = None;
                }
            }
            if max_anchors == 0 {
                self.captured_lm_head_token_ids.clear();
                self.captured_lm_head_rows_bf16.clear();
            }
            self.n_anchors = max_anchors;
        }
    }

    /// Read raw `BF16` tensors and `__metadata__` losslessly from an existing `states.safetensors`.
    pub fn read_from_safetensors_path(path: &Path) -> Result<Self, InklingCompilerError> {
        let file = File::open(path).map_err(|e| bundle_io_err(path, e.to_string()))?;
        Self::read_from_safetensors_file(&file, path)
    }

    /// Read raw `BF16` tensors and `__metadata__` from an already-opened `File` handle.
    pub fn read_from_safetensors_file(
        file: &File,
        path: &Path,
    ) -> Result<Self, InklingCompilerError> {
        let meta = file
            .metadata()
            .map_err(|e| bundle_io_err(path, e.to_string()))?;
        if meta.len() == 0 {
            return Err(bundle_io_err(path, "empty states.safetensors"));
        }
        // SAFETY: Read-only mapping of an immutable states.safetensors file scoped strictly to this function.
        let mmap = unsafe { MmapOptions::new().map(file) }
            .map_err(|e| bundle_io_err(path, e.to_string()))?;
        let views = StateTensorViews::read(&mmap, path)?;
        let n_anchors = views.mlp_in.shape()[0];
        let hidden_size = views.mlp_in.shape()[2];

        let decode_bf16_vec =
            |view: &TensorView<'_>, ctx: &'static str| -> Result<Vec<bf16>, InklingCompilerError> {
                match view.dtype() {
                    Dtype::BF16 => {
                        let mut out = Vec::with_capacity(view.data().len() / 2);
                        for c in view.data().chunks_exact(2) {
                            let val = bf16::from_bits(u16::from_le_bytes([c[0], c[1]]));
                            if !val.to_f32().is_finite() {
                                return Err(InklingCompilerError::NonFinite { context: ctx });
                            }
                            out.push(val);
                        }
                        Ok(out)
                    }
                    Dtype::F32 => {
                        let mut out = Vec::with_capacity(view.data().len() / 4);
                        for c in view.data().chunks_exact(4) {
                            let val = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            if !val.is_finite() {
                                return Err(InklingCompilerError::NonFinite { context: ctx });
                            }
                            out.push(bf16::from_f32(val));
                        }
                        Ok(out)
                    }
                    other => Err(bundle_io_err(
                        path,
                        format!("unsupported dtype {other:?} in {ctx}"),
                    )),
                }
            };

        let mlp_in_bf16 = decode_bf16_vec(&views.mlp_in, "D1StatesTensors::mlp_in")?;
        let resid_post_bf16 = decode_bf16_vec(&views.resid_post, "D1StatesTensors::resid_post")?;
        let h_final_bf16 = views
            .h_final
            .as_ref()
            .map(|h| decode_bf16_vec(h, "D1StatesTensors::h_final"))
            .transpose()?;
        let h_final_present = match (&h_final_bf16, views.h_final_present) {
            (Some(_), Some(mask)) => Some(mask),
            (Some(_), None) => Some(vec![true; n_anchors]),
            (None, _) => None,
        };
        let final_input_alpha_bf16 = views
            .final_input_alpha
            .as_ref()
            .map(|a| decode_bf16_vec(a, "D1StatesTensors::final_input_alpha"))
            .transpose()?;
        let final_input_alpha_cols = if final_input_alpha_bf16.is_some() {
            views.final_input_alpha_cols
        } else {
            0
        };
        let final_input_alpha_present =
            match (&final_input_alpha_bf16, views.final_input_alpha_present) {
                (Some(_), Some(mask)) => Some(mask),
                (Some(_), None) => Some(vec![true; n_anchors]),
                (None, _) => None,
            };
        let captured_lm_head_rows_bf16 = match views.captured_lm_head_rows.as_ref() {
            Some(rows_v) => {
                decode_bf16_vec(rows_v, "D1StatesTensors::d1_captured_lm_head_rows")?
            }
            None => Vec::new(),
        };
        Ok(Self {
            site_visits: views.site_visits,
            n_anchors,
            hidden_size,
            mlp_in_bf16,
            resid_post_bf16,
            h_final_bf16,
            h_final_present,
            final_input_alpha_bf16,
            final_input_alpha_cols,
            final_input_alpha_present,
            captured_lm_head_token_ids: views.captured_lm_head_token_ids,
            captured_lm_head_rows_bf16,
            extra_metadata: views.metadata.into_iter().collect(),
        })
    }
}
