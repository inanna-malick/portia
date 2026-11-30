use super::*;

#[test]
fn fixtures_keep_native_domain_identifiers() {
    // 1. World Soul hygiene: zero synthetic `cal-uuid-` / `eval-uuid-` / `CAL_` / `EVAL_` / `-ALPHA` / `-UNREF` / `-TWIN` stench!
    for part in WorldPartition::ALL {
        for pk in PkStorageKind::ALL {
            for quoting in [
                QuotingStyle::CleanSnakeCase,
                QuotingStyle::AnsiQuotedKeywordsAndSpaces,
            ] {
                for topo in [
                    RelationalTopology::ParentChildOneToMany,
                    RelationalTopology::ThreeTableHierarchy,
                ] {
                    let w = ProceduralSqlWorld::new(ProceduralWorldSpec::new(
                        part, 27, 4, 12, 2, pk, quoting, true, topo, 0x5001_2026,
                    ));
                    let setup = w.setup_sql();
                    for banned in [
                        "eval-uuid-",
                        "cal-uuid-",
                        "EVAL_",
                        "CAL_",
                        "EVAL-",
                        "CAL-",
                        "eval_",
                        "cal_",
                        "-ALPHA",
                        "-DUP", "-STG", "-RSV", "-DRF", "-HLD", "-ALT",
                        "-UNREF",
                        "-TWIN",
                    ] {
                        assert!(
                            !setup.contains(banned),
                            "world ({part}, {pk:?}, {quoting:?}, {topo:?}) leaked synthetic harness token `{banned}` in setup_sql"
                        );
                    }
                }
            }
        }
    }

}

#[test]
fn full_scored_lineages_replay_on_sqlite() {
    ensure_shared_portfolio_audited();
}
