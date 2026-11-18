use super::*;
use serde_json::{json, Value};

fn relation(rows: &str) -> TypedRelation {
    let objects: Vec<ResultRowObject> = serde_json::from_str(rows).unwrap();
    TypedRelation::try_from(objects.as_slice()).unwrap()
}

#[test]
fn object_keys_define_columns_across_rows() {
    let actual = relation(r#"[{"z":1,"a":2},{"a":3,"z":4}]"#);
    assert_eq!(actual.columns, ["z", "a"]);
    assert_eq!(actual.rows[1], [SqlScalar::Int(4), SqlScalar::Int(3)]);
    for input in [
        r#"{"rows":[{"v":1,"v":2}],"summary":""}"#,
        r#"{"rows":[{"x":1},{"y":2}],"summary":""}"#,
        r#"{"rows":[{"v":[]}],"summary":""}"#,
        r#"{"rows":[{"v":{"Int":2}}],"summary":""}"#,
        r#"{"rows":[],"summary":"","extra":false}"#,
    ] {
        assert!(
            serde_json::from_str::<ResultPayload>(input).is_err(),
            "{input}"
        );
    }
}

#[test]
fn native_values_round_trip_and_terminal_cells_are_flat() {
    use SqlScalar::*;
    let values = [
        Null,
        Bool(true),
        Int(-3),
        UInt(u64::MAX),
        Real(2.75.into()),
        Text("NULL".into()),
        Blob(vec![0, 255]),
        Real(f64::INFINITY.into()),
        Real(f64::NAN.into()),
        Text("1000000000000000000000.000000000001".into()),
    ];
    for v in &values {
        assert_eq!(
            &serde_json::from_str::<SqlScalar>(&serde_json::to_string(v).unwrap()).unwrap(),
            v
        );
    }
    let row = ResultRowObject::try_from(
        values
            .into_iter()
            .enumerate()
            .map(|(i, v)| (i.to_string(), v))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let encoded = serde_json::to_value(&row).unwrap();
    assert_eq!(
        encoded,
        json!({"0":null, "1":true, "2":-3, "3":u64::MAX, "4":2.75, "5":"NULL",
        "6":"<blob: 2 bytes, hex=00ff>", "7":"inf", "8":"NaN", "9":"1000000000000000000000.000000000001"})
    );
    assert_eq!(row, serde_json::from_value(encoded).unwrap());
    assert_eq!(CanonicalF64::from(-0.0), CanonicalF64::from(0.0));
    assert_eq!(
        CanonicalF64::from(f64::NAN),
        CanonicalF64::from(f64::from_bits(0x7ff0000000000001))
    );
    assert_ne!(
        SqlScalar::Null,
        SqlScalar::try_from(Value::String("NULL".into())).unwrap()
    );
}

#[test]
fn integer_keys_are_exact_across_numeric_kinds() {
    use SqlScalar::*;
    assert!(Int(3).approx_eq(&Real(3.0.into()), 1e-6));
    assert!(Int(3).key_eq(&UInt(3)));
    assert!(!UInt(u64::MAX).approx_eq(&Real((u64::MAX as f64).into()), 1e-6));
    assert!(!UInt(9_007_199_254_740_993).key_eq(&Real(9_007_199_254_740_992.0.into())));
    assert!(!UInt(u64::MAX).approx_eq(&UInt(u64::MAX - 1), 1e-6));
    assert!(!Int(1).key_eq(&Bool(true)));
    let x = Real(1.0000001.into());
    let y = Real(1.0000002.into());
    assert!(x.approx_eq(&y, 1e-6));
    assert!(!x.key_eq(&y));
}

#[test]
fn aliases_keep_position_after_named_columns_are_bound() {
    let expected = relation(r#"[{"a":1,"b":2,"c":3}]"#);
    assert!(relation(r#"[{"b":2,"foo":1,"bar":3}]"#).cells_sequence_eq(&expected));
    assert!(relation(r#"[{"foo":1,"bar":2,"baz":3}]"#).cells_sequence_eq(&expected));
    assert!(!relation(r#"[{"foo":3,"b":2,"bar":1}]"#).cells_sequence_eq(&expected));
    assert!(!relation(r#"[{"a":2,"b":1,"c":3}]"#).cells_sequence_eq(&expected));
    assert!(TypedRelation::default().cells_sequence_eq(&TypedRelation {
        columns: vec!["known".into()],
        rows: vec![],
    }));
}

#[test]
fn multiset_matches_overlapping_real_neighborhoods_without_reusing_rows() {
    let actual = relation(r#"[{"x":0.0000008},{"x":0.0},{"x":0.0}]"#);
    let expected = relation(r#"[{"y":0.0},{"y":0.0000016},{"y":0.0}]"#);
    assert!(!actual.cells_sequence_eq(&expected));
    assert!(actual.cells_multiset_eq(&expected));
    // Lexicographic pairing also fails when tolerance windows overlap across
    // one dimension and another cell determines the row correspondence.
    let crossed = relation(r#"[{"x":0.0,"n":1},{"x":0.0000001,"n":2}]"#);
    let reversed = relation(r#"[{"x":0.0,"n":2},{"x":0.0000001,"n":1}]"#);
    assert!(crossed.cells_multiset_eq(&reversed));
    let wrong = relation(r#"[{"y":0.0},{"y":0.0000016},{"y":0.0000016}]"#);
    assert!(!actual.cells_multiset_eq(&wrong));
}

#[test]
fn projection_returns_an_injective_witness_for_whole_rows() {
    let actual = relation(r#"[{"pk":12,"b":5,"other":3},{"pk":11,"b":6,"other":2}]"#);
    let expected = relation(r#"[{"a":2,"b":6},{"a":3,"b":5}]"#);
    assert_eq!(
        actual
            .projection_subsumes(&expected, false)
            .unwrap()
            .column_indices,
        [2, 1]
    );
    assert!(actual.projection_subsumes(&expected, true).is_none());
    let reused = relation(r#"[{"a":3,"z":3},{"a":2,"z":2}]"#);
    assert!(actual.projection_subsumes(&reused, false).is_none());
    let scrambled = relation(r#"[{"a":2,"b":5},{"a":3,"b":6}]"#);
    assert!(actual.projection_subsumes(&scrambled, false).is_none());
}
