use super::*;

#[test]
fn write_confirm_reply_and_schema_primitives_roundtrip() {
    for allow in [
        "ALLOW",
        "allow",
        " approve ",
        "Y",
        "yes",
        "1",
        r#"{"decision":"ALLOW"}"#,
        r#"{"decision":"approve"}"#,
    ] {
        assert_eq!(
            WriteConfirmReply::parse(allow).unwrap(),
            WriteConfirmReply::Approve,
            "expected Approve for {allow:?}"
        );
    }

    for veto in [
        "DENY",
        "deny",
        "VETO",
        "reject",
        "N",
        "no",
        "2",
        r#"{"decision":"DENY"}"#,
        r#"{"decision":"veto"}"#,
    ] {
        assert_eq!(
            WriteConfirmReply::parse(veto).unwrap(),
            WriteConfirmReply::Veto,
            "expected Veto for {veto:?}"
        );
    }

    assert_eq!(
        WriteConfirmReply::parse("REVISE: filter by id = 7").unwrap(),
        WriteConfirmReply::Revise("filter by id = 7".to_string())
    );
    assert_eq!(
        WriteConfirmReply::parse("deny: use id = 7 instead").unwrap(),
        WriteConfirmReply::Revise("use id = 7 instead".to_string())
    );
    assert_eq!(
        WriteConfirmReply::parse(r#"{"revise":"add WHERE id = 7"}"#).unwrap(),
        WriteConfirmReply::Revise("add WHERE id = 7".to_string())
    );
    assert_eq!(
        WriteConfirmReply::parse("only update active rows").unwrap(),
        WriteConfirmReply::Revise("only update active rows".to_string())
    );

    for bad in ["", "   ", "REVISE:   ", "DENY:", r#"{"revise":"  "}"#] {
        assert!(
            WriteConfirmReply::parse(bad).is_err(),
            "expected Err for {bad:?}"
        );
    }

    assert_eq!(WriteConfirmState::default(), WriteConfirmState::Ready);
    assert!(!WriteConfirmState::Ready.is_vetoed());
    assert!(WriteConfirmState::OperatorVetoed.is_vetoed());
    assert_eq!(WriteConfirmState::Ready.as_wire_str(), "ready");
    assert_eq!(
        WriteConfirmState::OperatorVetoed.as_wire_str(),
        "operator_vetoed"
    );

    let live_col = ColumnSchema::new(
        "poster_altitude_m",
        CanonicalSqlType::Integer,
        ColumnConstraint::NotNull,
    );
    let decoy_col = ColumnSchema::new(
        "legacy_poster_altitude_m_deprecated",
        CanonicalSqlType::Integer,
        ColumnConstraint::Nullable,
    );
    assert!(!live_col.nullable());
    assert!(live_col.notnull());
    assert!(!live_col.is_primary_key());
    assert!(decoy_col.nullable());
    assert!(!decoy_col.notnull());
    assert_eq!(
        serde_json::from_str::<CanonicalSqlType>("\"VARCHAR(64)\"").unwrap(),
        CanonicalSqlType::Text
    );
    assert_eq!(
        serde_json::to_string(&CanonicalSqlType::Integer).unwrap(),
        "\"INTEGER\""
    );
    assert_eq!(live_col.alias_class(), ColumnAliasClass::CanonicalLive);
    assert_eq!(
        decoy_col.alias_class(),
        ColumnAliasClass::QuarantinedLegacyDecoy
    );

    let schema = TableSchema::new("alpine_levain_campaigns", vec![live_col, decoy_col])
        .with_foreign_keys(vec![ForeignKeyEdge {
            child_table: "alpine_poster_links".to_string(),
            child_fk_column: "campaign_id".to_string(),
            parent_table: "alpine_levain_campaigns".to_string(),
            parent_pk_column: "campaign_id".to_string(),
            on_delete: ForeignKeyDeleteRule::Restrict,
        }]);
    assert_eq!(schema.live_columns().len(), 1);
    assert_eq!(schema.decoy_columns().len(), 1);
}
