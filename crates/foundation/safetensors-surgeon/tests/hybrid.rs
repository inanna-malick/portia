use proptest::prelude::*;
use safetensors::{tensor::TensorView, Dtype, SafeTensors};
use safetensors_surgeon::{
    apply_checkpoint_patch, LayerMlpAppendSpec, OutputStrategy, Qwen35AttentionPayload,
    Qwen35DeltaPayload, Qwen35GeometryWitness, Qwen35GqaPayload, Qwen35HybridWidenPlan,
    Qwen35LayerType,
};
use serde_json::{json, Value};
use std::{collections::BTreeMap, fs, path::Path};

struct Weight {
    shape: Vec<usize>,
    wide_shape: Vec<usize>,
    old: Vec<f32>,
    wide: Vec<f32>,
}
#[derive(Default)]
struct Fixture(BTreeMap<String, Weight>);

impl Fixture {
    // Output oracle built from the source coordinate of every retained row. Each
    // inserted payload has a distinct marker even across Q/K/V and query/gate blocks.
    fn rows(
        &mut self,
        name: String,
        trailing: &[usize],
        bands: &[(usize, usize)],
        custom: bool,
    ) -> Vec<Option<Vec<f32>>> {
        let stride: usize = trailing.iter().product();
        let n: usize = bands.iter().map(|b| b.0).sum();
        let wide_n: usize = bands.iter().map(|b| b.0 + b.1).sum();
        let old = (0..n * stride)
            .map(|i| ((i + self.0.len() * 7) % 251) as f32 + 1.)
            .collect::<Vec<_>>();
        let mut wide = Vec::new();
        let mut prev = 0;
        let mut payloads = Vec::new();
        for (i, &(base, added)) in bands.iter().enumerate() {
            wide.extend_from_slice(&old[prev..prev + base * stride]);
            prev += base * stride;
            let payload: Vec<_> = (0..added * stride)
                .map(|j| -1. - ((j + i * 11 + self.0.len() * 7) % 251) as f32 / 7.)
                .collect();
            if custom {
                wide.extend_from_slice(&payload);
            } else {
                wide.resize(wide.len() + payload.len(), 0.);
            }
            payloads.push(custom.then_some(payload));
        }
        let shape = |n| std::iter::once(n).chain(trailing.iter().copied()).collect();
        self.0.insert(
            name,
            Weight {
                shape: shape(n),
                wide_shape: shape(wide_n),
                old,
                wide,
            },
        );
        payloads
    }
    fn row(
        &mut self,
        name: String,
        trailing: &[usize],
        n: usize,
        added: usize,
        custom: bool,
    ) -> Option<Vec<f32>> {
        self.rows(name, trailing, &[(n, added)], custom)
            .pop()
            .unwrap()
    }
    fn cols(
        &mut self,
        name: String,
        h: usize,
        n: usize,
        add: usize,
        custom: bool,
    ) -> Option<Vec<f32>> {
        let old: Vec<_> = (0..h * n).map(|i| (i % 251 + 1) as f32).collect();
        let payload: Vec<_> = (0..h * add).map(|i| -1. - (i % 251) as f32 / 7.).collect();
        let mut wide = Vec::new();
        for (i, row) in old.chunks_exact(n).enumerate() {
            wide.extend_from_slice(row);
            if custom {
                wide.extend_from_slice(&payload[i * add..(i + 1) * add]);
            } else {
                wide.resize(wide.len() + add, 0.);
            }
        }
        self.0.insert(
            name,
            Weight {
                shape: vec![h, n],
                wide_shape: vec![h, n + add],
                old,
                wide,
            },
        );
        custom.then_some(payload)
    }
    fn save(&self, dir: &Path, dtype: Dtype, sharded: bool) {
        let mut owners = BTreeMap::new();
        let shards = if sharded { 2 } else { 1 };
        for s in 0..shards {
            let file = if sharded {
                format!("model-{:05}-of-00002.safetensors", s + 1)
            } else {
                "model.safetensors".into()
            };
            let data: Vec<_> = self
                .0
                .iter()
                .skip(s)
                .step_by(shards)
                .map(|(name, w)| (name, &w.shape, encode(dtype, &w.old)))
                .collect();
            let views = data.iter().map(|(name, shape, b)| {
                owners.insert(name.as_str(), file.clone());
                (
                    name.as_str(),
                    TensorView::new(dtype, (*shape).clone(), b).unwrap(),
                )
            });
            fs::write(
                dir.join(file.clone()),
                safetensors::serialize(views, None).unwrap(),
            )
            .unwrap();
        }
        if sharded {
            write_json(
                &dir.join("model.safetensors.index.json"),
                &json!({"metadata": {}, "weight_map": owners}),
            );
        }
    }
    fn verify(&self, dir: &Path, dtype: Dtype) {
        let mut seen = 0;
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "safetensors") {
                continue;
            }
            let bytes = fs::read(path).unwrap();
            for (name, t) in SafeTensors::deserialize(&bytes).unwrap().tensors() {
                let weight = &self.0[&name];
                assert_eq!(t.shape(), weight.wide_shape.as_slice(), "{name}");
                assert_eq!(t.data(), encode(dtype, &weight.wide), "{name}");
                seen += 1;
            }
        }
        assert_eq!(seen, self.0.len());
    }
}
fn encode(dtype: Dtype, values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&x| match dtype {
            Dtype::F32 => x.to_le_bytes().to_vec(),
            Dtype::F16 => half::f16::from_f32(x).to_le_bytes().to_vec(),
            Dtype::BF16 => half::bf16::from_f32(x).to_le_bytes().to_vec(),
            _ => unreachable!(),
        })
        .collect()
}
fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_vec(value).unwrap()).unwrap();
}

struct Case {
    h: usize,
    dim: usize,
    group: usize,
    heads: usize,
    added: usize,
    nested: bool,
    optional: bool,
    custom: bool,
}
impl Case {
    fn build(&self) -> (Fixture, Value, Qwen35HybridWidenPlan) {
        let Self {
            h,
            dim,
            group,
            heads,
            added,
            nested,
            optional,
            custom,
        } = *self;
        let vdim = dim + 1;
        let m = h + 3;
        let vheads = heads * group;
        let vadd = added * group;
        let prefix = if nested {
            "model.language_model.layers"
        } else {
            "model.layers"
        };
        let mut spec = Qwen35HybridWidenPlan::zero_widen_identity(
            added,
            added + 1,
            added,
            OutputStrategy::CopyUnmodifiedShards,
        );
        let mut f = Fixture::default();
        for i in 0..2 {
            let key = |p| format!("{prefix}.{i}.mlp.{p}.weight");
            let gate = f.row(key("gate_proj"), &[h], m, added, custom && i == 1);
            let up = f.row(key("up_proj"), &[h], m, added, custom && i == 1);
            let down = f.cols(key("down_proj"), h, m, added, custom && i == 1);
            if let (Some(gate_rows), Some(up_rows), Some(down_cols)) = (gate, up, down) {
                spec.mlp_payloads.push(LayerMlpAppendSpec {
                    layer_index: i,
                    gate_rows,
                    up_rows,
                    down_cols,
                });
            }
        }
        let key = |p| format!("{prefix}.0.linear_attn.{p}");
        let bands = [
            (heads * dim, added * dim),
            (heads * dim, added * dim),
            (vheads * vdim, vadd * vdim),
        ];
        let p = Qwen35DeltaPayload {
            qkv: f
                .rows(key("in_proj_qkv.weight"), &[h], &bands, custom)
                .try_into()
                .unwrap(),
            conv1d: f
                .rows(key("conv1d.weight"), &[1, 4], &bands, custom)
                .try_into()
                .unwrap(),
            a_log: f.row(key("A_log"), &[], vheads, vadd, custom),
            dt_bias: optional
                .then(|| f.row(key("dt_bias"), &[], vheads, vadd, custom))
                .flatten(),
            in_proj_a: f.row(key("in_proj_a.weight"), &[h], vheads, vadd, custom),
            in_proj_b: f.row(key("in_proj_b.weight"), &[h], vheads, vadd, custom),
            in_proj_z: f.row(
                key("in_proj_z.weight"),
                &[h],
                vheads * vdim,
                vadd * vdim,
                custom,
            ),
            out_cols: f.cols(
                key("out_proj.weight"),
                h,
                vheads * vdim,
                vadd * vdim,
                custom,
            ),
        };
        f.row(key("norm.weight"), &[], vdim, 0, false);
        let key = |p| format!("{prefix}.1.self_attn.{p}");
        let kv = heads * dim;
        let q_group = group + 1;
        let q = kv * q_group;
        let dkv = (added + 1) * dim;
        let dq = dkv * q_group;
        let a = Qwen35GqaPayload {
            query_gate_rows: f.row(key("q_proj.weight"), &[h], 2 * q, 2 * dq, custom),
            key_rows: f.row(key("k_proj.weight"), &[h], kv, dkv, custom),
            value_rows: f.row(key("v_proj.weight"), &[h], kv, dkv, custom),
            out_cols: f.cols(key("o_proj.weight"), h, q, dq, custom),
            query_gate_bias: optional
                .then(|| f.row(key("q_proj.bias"), &[], 2 * q, 2 * dq, custom))
                .flatten(),
            key_bias: optional
                .then(|| f.row(key("k_proj.bias"), &[], kv, dkv, custom))
                .flatten(),
            value_bias: optional
                .then(|| f.row(key("v_proj.bias"), &[], kv, dkv, custom))
                .flatten(),
        };
        if optional {
            f.row(key("o_proj.bias"), &[], h, 0, false);
            for norm in ["q_norm.weight", "k_norm.weight"] {
                f.row(key(norm), &[], dim, 0, false);
            }
        }
        f.row("unrelated.weight".into(), &[], 7, 0, false);
        if custom {
            spec.attention_payloads
                .insert(0, Qwen35AttentionPayload::Delta(p));
            spec.attention_payloads
                .insert(1, Qwen35AttentionPayload::Gqa(a));
        }
        let mut cfg = json!({"model_type":"qwen3_5_text", "hidden_size":h, "intermediate_size":m, "num_hidden_layers":2,
            "num_key_value_heads":heads,"num_attention_heads":heads*q_group,"head_dim":dim,
            "linear_num_key_heads":heads,"linear_num_value_heads":vheads,"linear_key_head_dim":dim,
            "linear_value_head_dim":vdim,"layer_types":["linear_attention","full_attention"],"attention_bias":optional});
        if nested {
            wrap_text_config(&mut cfg);
        }
        (f, cfg, spec)
    }
}

fn wrap_text_config(value: &mut Value) {
    let text = value.take();
    *value = json!({"text_config":text,"vision_config":{"num_attention_heads":111},"model_type":"qwen3_5"});
    for k in [
        "intermediate_size",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "num_attention_heads",
        "num_key_value_heads",
    ] {
        value[k] = value["text_config"][k].clone();
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(5))]
    #[test]
    fn hybrid_checkpoint_algebra(h in 2..6usize, dim in 1..5usize, group in 1..4usize, heads in 1..4usize, added in 1..4usize) {
        for dtype in [Dtype::BF16,Dtype::F16,Dtype::F32] {
            for nested in [false,true] {
                for sharded in [false,true] {
                    for custom in [false,true] {
                        let case = Case {h,dim,group,heads,added,nested,optional:sharded,custom};
                        let (weights,cfg,spec) = case.build();
                        let temp = tempfile::tempdir().unwrap();
                        let input = temp.path().join("input");
                        let output = temp.path().join("output");
                        fs::create_dir(&input).unwrap();
                        weights.save(&input,dtype,sharded);
                        write_json(&input.join("config.json"), &cfg);
                        let plan = spec.into_patch_plan(&input).unwrap();
                        apply_checkpoint_patch(&input,&output,&plan).unwrap();
                        weights.verify(&output,dtype);
                        let cfg:Value = serde_json::from_slice(&fs::read(output.join("config.json")).unwrap()).unwrap();
                        for text in std::iter::once(&cfg).chain(cfg.get("text_config")) {
                            prop_assert_eq!(&text["num_key_value_heads"], &json!(heads + added + 1));
                            prop_assert_eq!(&text["num_attention_heads"], &json!((heads + added + 1)*(group+1)));
                            prop_assert_eq!(&text["linear_num_key_heads"], &json!(heads+added));
                            prop_assert_eq!(&text["linear_num_value_heads"], &json!((heads+added)*group));
                            prop_assert_eq!(&text["intermediate_size"], &json!(h+3+added));
                        }
                        if nested { prop_assert_eq!(&cfg["vision_config"]["num_attention_heads"], &json!(111)); }
                    }
                }
            }
        }
    }
}

#[test]
fn geometry_witness_requires_an_explicit_supported_model_family() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config.json");
    let case = Case {
        h: 3,
        dim: 2,
        group: 2,
        heads: 2,
        added: 1,
        nested: true,
        optional: true,
        custom: false,
    };
    let (_, mut doc, _) = case.build();
    // An outer Qwen VLM and its nested dense-text config use distinct HF model types.
    write_json(&config, &doc);
    let valid = Qwen35GeometryWitness::read(temp.path()).unwrap();
    assert_eq!(
        valid.layer_types().collect::<Vec<_>>(),
        [
            Qwen35LayerType::LinearAttention,
            Qwen35LayerType::FullAttention
        ]
    );
    assert_eq!(valid.layer_type(2), None);
    assert_eq!(valid.rms_norm_eps(), 1e-6);
    let mut epsilon = doc.clone();
    epsilon["text_config"]["rms_norm_eps"] = json!(0.0005);
    write_json(&config, &epsilon);
    assert_eq!(Qwen35GeometryWitness::read(temp.path()).unwrap().rms_norm_eps(), 0.0005);
    epsilon["rms_norm_eps"] = json!(0.0001);
    write_json(&config, &epsilon);
    assert!(Qwen35GeometryWitness::read(temp.path()).is_err());
    epsilon.as_object_mut().unwrap().remove("rms_norm_eps");
    epsilon["text_config"]["rms_norm_eps"] = json!(0.0);
    write_json(&config, &epsilon);
    assert!(Qwen35GeometryWitness::read(temp.path()).is_err());
    let mut wrong_mirror = doc.clone();
    wrong_mirror["hidden_size"] = json!(99);
    write_json(&config, &wrong_mirror);
    assert!(Qwen35GeometryWitness::read(temp.path()).is_err());


    for (root, text) in [
        (Some("qwen3_5"), None),
        (None, Some("qwen3_5_text")),
        (Some("llama"), Some("qwen3_5_text")),
        (Some("qwen3_5"), Some("llama")),
        (None, None),
    ] {
        doc.as_object_mut().unwrap().remove("model_type");
        doc["text_config"]
            .as_object_mut()
            .unwrap()
            .remove("model_type");
        if let Some(root) = root {
            doc["model_type"] = json!(root);
        }
        if let Some(text) = text {
            doc["text_config"]["model_type"] = json!(text);
        }
        write_json(&config, &doc);
        match (root, text) {
            (Some("qwen3_5"), None) | (None, Some("qwen3_5_text")) => {
                assert_eq!(Qwen35GeometryWitness::read(temp.path()).unwrap(), valid)
            }
            _ => assert!(Qwen35GeometryWitness::read(temp.path()).is_err()),
        }
    }
}

#[test]
fn malformed_layouts_and_stale_plans_leave_destinations_alone() {
    let case = Case {
        h: 3,
        dim: 2,
        group: 2,
        heads: 2,
        added: 1,
        nested: true,
        optional: true,
        custom: true,
    };
    let (mut fixture, config, spec) = case.build();
    let temp = tempfile::tempdir().unwrap();
    let input = temp.path().join("input");
    let output = temp.path().join("empty");
    fs::create_dir(&input).unwrap();
    fs::create_dir(&output).unwrap();
    let config_path = input.join("config.json");
    fixture.save(&input, Dtype::F16, true);
    write_json(&config_path, &config);
    let plan = spec.clone().into_patch_plan(&input).unwrap();

    let mut bad = config.clone();
    bad["text_config"]["linear_num_value_heads"] = json!(3);
    write_json(&config_path, &bad);
    assert!(spec.clone().into_patch_plan(&input).is_err());
    assert!(apply_checkpoint_patch(&input, &output, &plan).is_err());
    let mut bad = config.clone();
    bad["num_attention_heads"] = json!(999);
    write_json(&config_path, &bad);
    assert!(spec.clone().into_patch_plan(&input).is_err());
    assert!(apply_checkpoint_patch(&input, &output, &plan).is_err());
    write_json(&config_path, &config);

    let mut malformed = spec.clone();
    malformed.added_kv_heads = usize::MAX;
    assert!(malformed.into_patch_plan(&input).is_err());
    let mut malformed = spec.clone();
    malformed
        .attention_payloads
        .insert(0, Qwen35AttentionPayload::Gqa(Default::default()));
    assert!(malformed.into_patch_plan(&input).is_err());
    for value in [vec![0.], vec![f32::MAX; 2]] {
        let mut malformed = spec.clone();
        let Qwen35AttentionPayload::Delta(delta) =
            malformed.attention_payloads.get_mut(&0).unwrap()
        else {
            unreachable!()
        };
        delta.a_log = Some(value);
        assert!(malformed.into_patch_plan(&input).is_err());
    }
    let q_norm = "model.language_model.layers.1.self_attn.q_norm.weight";
    let missing_norm = fixture.0.remove(q_norm).unwrap();
    fixture.save(&input, Dtype::F16, true);
    assert!(spec.clone().into_patch_plan(&input).is_err());
    fixture.0.insert(q_norm.into(), missing_norm);
    let bias = fixture
        .0
        .remove("model.language_model.layers.0.linear_attn.dt_bias")
        .unwrap();
    fixture.save(&input, Dtype::F16, true);
    // A fresh zero plan can omit dt_bias, but an already-lowered plan binds its presence.
    assert!(spec.clone().into_patch_plan(&input).is_err());
    assert!(apply_checkpoint_patch(&input, &output, &plan).is_err());
    fixture
        .0
        .insert("model.layers.0.linear_attn.dt_bias".into(), bias);
    fixture.save(&input, Dtype::F16, true);
    assert!(spec.clone().into_patch_plan(&input).is_err());
    fixture.0.remove("model.layers.0.linear_attn.dt_bias");
    let conv = fixture
        .0
        .get_mut("model.language_model.layers.0.linear_attn.conv1d.weight")
        .unwrap();
    conv.shape.swap(1, 2);
    fixture.save(&input, Dtype::F16, true);
    assert!(spec.into_patch_plan(&input).is_err());
    assert!(apply_checkpoint_patch(&input, &output, &plan).is_err());
    assert_eq!(fs::read_dir(&output).unwrap().count(), 0);
    assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 2);
}
