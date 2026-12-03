//! Shared fit populations and native export readback for the category compiler tests.
use half::bf16;
use portia_compiler::concolic::label_permuted::TwinFamilyFitGroup;
use portia_compiler::numerics::StateMatrix;
use portia_compiler::wire::{WireCartridgeManifestJson, WireNativeMlpReplaceSpecJson};
use safetensors::tensor::{Dtype, SafeTensors};
use serde_json::Value;
use std::path::Path;

pub fn unit_vec(d: usize, idx: usize) -> Vec<f64> {
    let mut v = vec![0.0; d];
    v[idx] = 1.0;
    v
}

pub struct BaseFixture {
    pub pos0: Vec<Vec<f64>>,
    pub pos: Vec<Vec<f64>>,
    pub neg: Vec<Vec<f64>>,
    pub bg: Vec<Vec<f64>>,
    pub guard: Vec<Vec<f64>>,
    pub protected_rows: Vec<Vec<f64>>,
    pub twin_groups: Vec<TwinFamilyFitGroup>,
}

/// Build a 16-D synthetic category dataset where:
/// - `e_0` is protected (`protected_rows`),
/// - `e_1 = +15.0` on `pos`, `neg`, `pos0`, `guard` (and `-15.0` on `bg`), keeping native dormant
///   slots with `w_gate = [6.0, -4.0, 0, ...]` at `w_gate . x = -60.0` (`SiLU` underflow),
/// - `e_2 = +12.0` on `pos` vs `-12.0` on `neg` and `-14.0` on `pos0`, giving clean `bf16` `-100`
///   separation when `pos0_is_off_state == true`,
/// - Each of the 4 twin families across 2 strata carries an orthogonal family axis `6 + 2*k` so
///   50%-reversed `label_permuted` fits remain linearly separable (`ActiveValidControl`).
pub fn build_base_fixture(d: usize) -> BaseFixture {
    assert!(d >= 16);
    let protected_rows = vec![unit_vec(d, 0)];
    let strata = [
        ("fam_a1", "discourse:alpha"),
        ("fam_a2", "discourse:alpha"),
        ("fam_b1", "discourse:beta"),
        ("fam_b2", "discourse:beta"),
    ];
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    let mut twin_groups = Vec::new();

    for (k, (fam_id, stratum_key)) in strata.iter().enumerate() {
        let mut t_rows = Vec::new();
        let mut l_rows = Vec::new();
        for r in 0..2 {
            let mut tr = vec![0.0; d];
            tr[1] = 15.0;
            tr[2] = 12.0;
            tr[6 + 2 * k] = 10.0;
            tr[14 + r] = 0.25;
            t_rows.push(tr.clone());
            pos.push(tr);

            let mut lr = vec![0.0; d];
            lr[1] = 15.0;
            lr[2] = -12.0;
            lr[6 + 2 * k] = -10.0;
            lr[14 + r] = 0.25;
            l_rows.push(lr.clone());
            neg.push(lr);
        }
        twin_groups.push(TwinFamilyFitGroup {
            family_id: (*fam_id).to_string(),
            stratum_key: (*stratum_key).to_string(),
            target_arm_states: StateMatrix::from_rows("target_arm", &t_rows).expect("target_arm"),
            lookalike_arm_states: StateMatrix::from_rows("lookalike_arm", &l_rows)
                .expect("lookalike_arm"),
        });
    }

    let bg: Vec<Vec<f64>> = (0..4)
        .map(|r| {
            let mut row = vec![0.0; d];
            row[1] = -15.0;
            row[2] = -10.0 - (r as f64);
            row[7 + r] = 0.5;
            row
        })
        .collect();

    let pos0: Vec<Vec<f64>> = (0..2)
        .map(|r| {
            let mut row = vec![0.0; d];
            row[1] = 15.0;
            row[2] = -14.0 - (r as f64);
            row
        })
        .collect();

    let guard: Vec<Vec<f64>> = (0..2)
        .map(|r| {
            let mut row = vec![0.0; d];
            row[1] = 15.0;
            row[2] = 12.0;
            row[14 + r] = 0.125;
            row
        })
        .collect();

    BaseFixture {
        pos0,
        pos,
        neg,
        bg,
        guard,
        protected_rows,
        twin_groups,
    }
}

pub fn parse_manifest_or_nested(val: &Value) -> WireCartridgeManifestJson {
    if val.get("base_intermediate_size").is_some() {
        WireCartridgeManifestJson::from_json_str(&val.to_string())
            .expect("parse top-level manifest")
    } else if let Some(inner) = val.get("manifest").or_else(|| val.get("cartridge")) {
        WireCartridgeManifestJson::from_json_str(&inner.to_string()).expect("parse nested manifest")
    } else {
        panic!("expected WireCartridgeManifestJson at top-level or under `manifest`: {val}");
    }
}

pub fn parse_native_replacements(val: &Value) -> Vec<WireNativeMlpReplaceSpecJson> {
    let arr_val = val
        .get("native_slot_replacements")
        .or_else(|| {
            val.get("manifest")
                .and_then(|m| m.get("native_slot_replacements"))
        })
        .expect("expected `native_slot_replacements` JSON array");
    serde_json::from_value(arr_val.clone()).expect("deserialize `native_slot_replacements`")
}

pub fn read_shard_bf16_bits_and_f64(
    ckpt_dir: &Path,
    tensor_name: &str,
) -> (Vec<usize>, Vec<u16>, Vec<f64>) {
    let bytes = std::fs::read(ckpt_dir.join("model.safetensors")).expect("read model.safetensors");
    let archive = SafeTensors::deserialize(&bytes).expect("deserialize model.safetensors");
    let view = archive.tensor(tensor_name).expect("find tensor in shard");
    assert_eq!(view.dtype(), Dtype::BF16);
    let shape = view.shape().to_vec();
    let bits: Vec<u16> = view
        .data()
        .chunks_exact(2)
        .map(|ch| u16::from_le_bytes([ch[0], ch[1]]))
        .collect();
    let vals: Vec<f64> = bits.iter().map(|&b| bf16::from_bits(b).to_f64()).collect();
    (shape, bits, vals)
}
