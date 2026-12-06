//! Checkpoint-bound SQL recipe starter readouts across `Sub1B` and `Mid2B` model scales.

#[test]
#[ignore = "requires cached Qwen3 and Qwen3.5 checkpoints"]
fn abstain_ledge_uses_checkpoint_payload_starters() -> anyhow::Result<()> {
    use portia_sql_recipes::{
        elaborate_sql_scale_circuit_plan, resolve_recipe_wire_style, SqlRecipeSnapshot,
    };

    for family in ["Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3.5-0.8B-Base"] {
        let snapshot = SqlRecipeSnapshot::cached(family)?;
        let plan = elaborate_sql_scale_circuit_plan(
            &snapshot.tokenizer,
            &snapshot.topology,
            (&snapshot.config).into(),
            None,
            snapshot.config.resolve_router_layer(None)?,
            None,
            resolve_recipe_wire_style(Some(family)),
        )?;
        let ledge = plan
            .shared_induction_ledges
            .iter()
            .find(|ledge| ledge.name == "payload_abstain_refusal_step0")
            .expect("Abstain payload starter ledge");
        let first_token = |s: &str| {
            let encoding = snapshot.tokenizer.encode(s, false).expect("encode starter");
            encoding.get_ids()[0]
        };
        assert_eq!(ledge.promote_token_id.get(), first_token("The"), "{family}");
        assert_eq!(
            ledge.suppress_token_ids.iter().map(|id| id.get()).collect::<Vec<_>>(),
            ["SELECT", "UPDATE", "INSERT", "DELETE"].map(first_token),
            "{family}"
        );
    }
    Ok(())
}
