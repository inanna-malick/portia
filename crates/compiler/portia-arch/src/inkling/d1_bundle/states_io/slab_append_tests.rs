use super::*;

#[derive(Clone, Copy)]
struct Slab {
    dtype: Dtype,
    visits: [i16; 2],
    metadata_only_visits: bool,
    hidden: usize,
    h_final: bool,
}

impl Slab {
    fn write(self, path: &Path, rows: usize, batch: u32) {
        let make_cells = |count: usize, channel: u32| {
            let mut bytes = Vec::new();
            for i in 0..count as u32 {
                let value = batch * 32 + channel * 8 + i;
                match self.dtype {
                    // A round trip through BF16 erases the low-order F32 bits.
                    Dtype::F32 => bytes.extend_from_slice(&(0x3f80_0001 + value).to_le_bytes()),
                    Dtype::BF16 => bytes.extend_from_slice(&(0x3f80 + value as u16).to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            bytes
        };
        let shape = vec![rows, self.visits.len(), self.hidden];
        let mlp = make_cells(shape.iter().product(), 0);
        let resid = make_cells(shape.iter().product(), 1);
        let h_final = make_cells(rows * self.hidden, 2);
        let visits: Vec<_> = self.visits.into_iter().flat_map(i16::to_le_bytes).collect();
        let mut tensors = vec![
            (
                "mlp_in",
                TensorView::new(self.dtype, shape.clone(), &mlp).unwrap(),
            ),
            (
                "resid_post",
                TensorView::new(self.dtype, shape, &resid).unwrap(),
            ),
        ];
        let mut meta = HashMap::from([
            (format!("source_{batch}"), format!("batch {batch}")),
            ("n_anchors".to_owned(), rows.to_string()),
        ]);
        if self.metadata_only_visits {
            meta.insert(
                "site_visits".to_owned(),
                serde_json::to_string(&self.visits).unwrap(),
            );
        } else {
            tensors.push((
                "site_visits",
                TensorView::new(Dtype::I16, vec![2], &visits).unwrap(),
            ));
        }
        if self.h_final {
            tensors.push((
                "h_final",
                TensorView::new(self.dtype, vec![rows, self.hidden], &h_final).unwrap(),
            ));
        }
        serialize_to_file(tensors, Some(meta), path).unwrap();
    }
}

const BASE: Slab = Slab {
    dtype: Dtype::F32,
    visits: [47, 41],
    metadata_only_visits: false,
    hidden: 2,
    h_final: true,
};

#[test]
fn append_preserves_native_dtype_payloads_visit_order_and_metadata() {
    for dtype in [Dtype::F32, Dtype::BF16] {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("states.safetensors");
        let staged = tmp.path().join("incoming.safetensors");
        let slab = Slab { dtype, ..BASE };
        slab.write(&staged, 2, 0);
        let old_bytes = std::fs::read(&staged).unwrap();
        assert_eq!(
            append_d1_states_safetensors(&dest, &staged).unwrap(),
            (0, 2)
        );
        Slab {
            metadata_only_visits: true,
            ..slab
        }
        .write(&staged, 1, 1);
        let new_bytes = std::fs::read(&staged).unwrap();
        assert_eq!(
            append_d1_states_safetensors(&dest, &staged).unwrap(),
            (2, 1)
        );

        let merged = std::fs::read(&dest).unwrap();
        let tensors = SafeTensors::deserialize(&merged).unwrap();
        let before = SafeTensors::deserialize(&old_bytes).unwrap();
        let after = SafeTensors::deserialize(&new_bytes).unwrap();
        for (name, shape) in [
            ("mlp_in", vec![3, 2, 2]),
            ("resid_post", vec![3, 2, 2]),
            ("h_final", vec![3, 2]),
        ] {
            let tensor = tensors.tensor(name).unwrap();
            let left = before.tensor(name).unwrap();
            let right = after.tensor(name).unwrap();
            assert_eq!(tensor.dtype(), dtype, "{name}");
            assert_eq!(tensor.shape(), shape, "{name}");
            assert_eq!(
                tensor.data(),
                [left.data(), right.data()].concat(),
                "{name}"
            );
        }
        let visits = tensors.tensor("site_visits").unwrap();
        assert_eq!(visits.dtype(), Dtype::I16);
        assert_eq!(visits.shape(), &[2]);
        assert_eq!(visits.data(), &[47, 0, 41, 0]);
        let (_, header) = SafeTensors::read_metadata(&merged).unwrap();
        let meta = header.metadata().as_ref().unwrap();
        assert_eq!(meta["source_0"], "batch 0");
        assert_eq!(meta["source_1"], "batch 1");
        assert_eq!(meta["n_anchors"], "3");
    }
}

#[test]
fn partial_h_final_append_preserves_measured_rows_with_bool_mask_and_native_dtype() {
    for dtype in [Dtype::F32, Dtype::BF16] {
        // Case A: existing has h_final (2 rows), incoming lacks h_final (1 sibling row).
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("states_a.safetensors");
        let staged = tmp.path().join("incoming_a.safetensors");
        Slab { dtype, ..BASE }.write(&staged, 2, 0);
        let old_bytes = std::fs::read(&staged).unwrap();
        assert_eq!(
            append_d1_states_safetensors(&dest, &staged).unwrap(),
            (0, 2)
        );
        Slab {
            dtype,
            h_final: false,
            ..BASE
        }
        .write(&staged, 1, 1);
        assert_eq!(
            append_d1_states_safetensors(&dest, &staged).unwrap(),
            (2, 1)
        );

        let merged = std::fs::read(&dest).unwrap();
        let st = SafeTensors::deserialize(&merged).unwrap();
        let before = SafeTensors::deserialize(&old_bytes).unwrap();
        let hf = st.tensor("h_final").unwrap();
        let hf_mask = st.tensor("h_final_present").unwrap();
        assert_eq!(hf.dtype(), dtype);
        assert_eq!(hf.shape(), &[3, 2]);
        assert_eq!(hf_mask.dtype(), Dtype::BOOL);
        assert_eq!(hf_mask.shape(), &[3]);
        assert_eq!(hf_mask.data(), &[1, 1, 0]);
        let left_hf = before.tensor("h_final").unwrap().data();
        let pad_len = if dtype == Dtype::F32 { 8 } else { 4 };
        assert_eq!(hf.data(), [left_hf, &vec![0u8; pad_len][..]].concat());

        let hyd = HydratedLabStatesBundle::from_safetensors_path(&dest).unwrap();
        assert!(hyd.h_final_row(0).unwrap().is_some());
        assert!(hyd.h_final_row(1).unwrap().is_some());
        assert!(hyd.h_final_row(2).unwrap().is_none());

        // Case B: existing lacks h_final (1 row), incoming has h_final (2 rows).
        let dest_b = tmp.path().join("states_b.safetensors");
        Slab {
            dtype,
            h_final: false,
            ..BASE
        }
        .write(&staged, 1, 0);
        assert_eq!(
            append_d1_states_safetensors(&dest_b, &staged).unwrap(),
            (0, 1)
        );
        Slab { dtype, ..BASE }.write(&staged, 2, 1);
        let right_bytes = std::fs::read(&staged).unwrap();
        assert_eq!(
            append_d1_states_safetensors(&dest_b, &staged).unwrap(),
            (1, 2)
        );
        let merged_b = std::fs::read(&dest_b).unwrap();
        let st_b = SafeTensors::deserialize(&merged_b).unwrap();
        let right_st = SafeTensors::deserialize(&right_bytes).unwrap();
        assert_eq!(st_b.tensor("h_final_present").unwrap().data(), &[0, 1, 1]);
        assert_eq!(
            st_b.tensor("h_final").unwrap().data(),
            [
                &vec![0u8; pad_len][..],
                right_st.tensor("h_final").unwrap().data()
            ]
            .concat()
        );
        let hyd_b = HydratedLabStatesBundle::from_safetensors_path(&dest_b).unwrap();
        assert!(hyd_b.h_final_row(0).unwrap().is_none());
        assert!(hyd_b.h_final_row(1).unwrap().is_some());
        assert!(hyd_b.h_final_row(2).unwrap().is_some());
    }
}

#[test]
fn incompatible_slabs_leave_both_files_intact() {
    for (base, incoming) in [
        (
            BASE,
            Slab {
                dtype: Dtype::BF16,
                ..BASE
            },
        ),
        (BASE, Slab { hidden: 3, ..BASE }),
        (
            BASE,
            Slab {
                visits: [41, 47],
                ..BASE
            },
        ),
        (
            BASE,
            Slab {
                visits: [41, 47],
                metadata_only_visits: true,
                ..BASE
            },
        ),
        (
            Slab {
                metadata_only_visits: true,
                visits: [47, 41],
                ..BASE
            },
            Slab {
                visits: [41, 47],
                ..BASE
            },
        ),
    ] {
        let tmp = tempfile::tempdir().unwrap();
        let dest = tmp.path().join("states.safetensors");
        let staged = tmp.path().join("incoming.safetensors");
        base.write(&dest, 2, 0);
        incoming.write(&staged, 1, 1);
        let old = std::fs::read(&dest).unwrap();
        let new = std::fs::read(&staged).unwrap();
        assert!(append_d1_states_safetensors(&dest, &staged).is_err());
        assert_eq!(std::fs::read(&dest).unwrap(), old);
        assert_eq!(std::fs::read(&staged).unwrap(), new);
    }
}
