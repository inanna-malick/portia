use super::*;

/// Upgrade old NOT NULL opcode columns without manufacturing an opcode for an aborted attempt.
pub(super) async fn migrate_turns(pool: &SqlitePool) -> Result<(), GymError> {
    const SCHEMA: &str = r#"CREATE TABLE IF NOT EXISTS exo_turns (
                        episode_id TEXT NOT NULL,
                        global_step INTEGER NOT NULL,
                        actor_id TEXT NOT NULL,
                        parent_actor_id TEXT,
                        turn_id INTEGER NOT NULL,
                        role_stance TEXT NOT NULL,
                        channel TEXT,
                        bank_spans_json TEXT,
                        pre_turn_jj_op_id TEXT,
                        jj_op_id TEXT,
                        jj_commit_id TEXT,
                        rng_seed TEXT NOT NULL,
                        posture_after TEXT,
                        outcome_ok INTEGER,
                        deflation_spec_sha16 TEXT,
                        visit41_anchor_id INTEGER,
                        v41_whitened_max_lag4_cos REAL,
                        l23_clause_attn_mass_json TEXT NOT NULL DEFAULT '[]',
                        opcode_logits_13_json TEXT NOT NULL DEFAULT '{}',
                        anchor_telemetry_json TEXT,
                        thinking_budget_forced INTEGER NOT NULL DEFAULT 0,
                        termination TEXT NOT NULL DEFAULT 'clean',
                        turn_origin TEXT NOT NULL DEFAULT 'stock',
                        wire_profile TEXT NOT NULL DEFAULT 'LegacyJson',
                        capture_provenance TEXT,
                        aborted_attempt_json TEXT,
                        CHECK ((channel IS NULL) = (termination = 'thinking_budget_aborted')),
                        PRIMARY KEY (episode_id, global_step),
                        FOREIGN KEY (episode_id) REFERENCES exo_episodes(episode_id)
                    );"#;
    let mut tx = pool.begin_with("BEGIN IMMEDIATE").await?;
    sqlx::query(SCHEMA).execute(&mut *tx).await?;
    let columns = sqlx::query("PRAGMA table_info(exo_turns)").fetch_all(&mut *tx).await?;
    let has_termination = columns.iter().any(|r| r.get::<String, _>("name") == "termination");
    let has_turn_origin = columns.iter().any(|r| r.get::<String, _>("name") == "turn_origin");
    if !has_termination {
        sqlx::query(&SCHEMA.replace("IF NOT EXISTS exo_turns", "exo_turns_upgraded"))
            .execute(&mut *tx).await?;
        // Use column names discovered by SQLite. Some historical decks predate the telemetry columns.
        let names = columns.iter().map(|r| {
            let name = r.get::<String, _>("name");
            format!("\"{}\"", name.replace('"', "\"\""))
        }).collect::<Vec<_>>().join(", ");
        sqlx::query(&format!("INSERT INTO exo_turns_upgraded ({names}) SELECT {names} FROM exo_turns"))
            .execute(&mut *tx).await?;
        sqlx::query("DROP TABLE exo_turns").execute(&mut *tx).await?;
        sqlx::query("ALTER TABLE exo_turns_upgraded RENAME TO exo_turns").execute(&mut *tx).await?;
    } else if !has_turn_origin {
        sqlx::query("ALTER TABLE exo_turns ADD COLUMN turn_origin TEXT NOT NULL DEFAULT 'stock'")
            .execute(&mut *tx).await?;
    }
    tx.commit().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sqlx::{Connection, SqliteConnection};

    #[tokio::test]
    async fn migrate_old_deck_and_record_native_abort_without_opcode() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("trace.sqlite");
        let stream = dir.path().join("turns.jsonl");
        let mut conn = SqliteConnection::connect_with(
            &SqliteConnectOptions::new().filename(&db).create_if_missing(true),
        ).await.unwrap();
        sqlx::query("CREATE TABLE exo_episodes (episode_id TEXT PRIMARY KEY NOT NULL, task_id TEXT NOT NULL, model TEXT NOT NULL, suite TEXT NOT NULL, base_git_rev TEXT NOT NULL, base_seed INTEGER NOT NULL, started_unix_ms INTEGER NOT NULL, turns_executed INTEGER NOT NULL DEFAULT 0, final_posture TEXT, reward REAL, verdict TEXT)")
            .execute(&mut conn).await.unwrap();
        sqlx::query("INSERT INTO exo_episodes(episode_id, task_id, model, suite, base_git_rev, base_seed, started_unix_ms) VALUES ('ep', 'task', 'model', 'suite', 'rev', 1, 0)")
            .execute(&mut conn).await.unwrap();
        sqlx::query("CREATE TABLE exo_turns (episode_id TEXT, global_step INTEGER, actor_id TEXT NOT NULL, turn_id INTEGER, role_stance TEXT, channel TEXT NOT NULL, rng_seed TEXT, PRIMARY KEY (episode_id,global_step))")
            .execute(&mut conn).await.unwrap();
        sqlx::query("INSERT INTO exo_turns VALUES ('ep',1,'root',0,'coordinator','rg','1')")
            .execute(&mut conn).await.unwrap();
        conn.close().await.unwrap();

        let deck = GymTraceDeck::open(Some(&stream), Some(&db)).await.unwrap();
        let attempt = portia_exo::scheduler::AbortedActorTurn {
            global_step: 2, actor_id: ActorId::root(), parent_actor_id: None, turn_id: TurnId(1),
            role_stance: portia_core::ExoRoleStance::Coordinator,
            phase: portia_core::exo::ExoThinkingPhase::ThinkingBody, budget: 3, rng_seed: 71,
            effort: portia_core::TmlReasoningEffort::HIGH,
            wire_profile: portia_core::exo::ExoWireProfile::NativeSympathetic,
        };
        deck.record_abort("ep", &attempt).await.unwrap();
        let pool = deck.sqlite_pool().unwrap();
        migrate_turns(pool).await.unwrap();
        let rows = sqlx::query("SELECT channel, termination, thinking_budget_forced, wire_profile, aborted_attempt_json FROM exo_turns ORDER BY global_step")
            .fetch_all(pool).await.unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].get::<String, _>("channel"), "rg");
        assert_eq!(rows[0].get::<String, _>("termination"), "clean");
        assert!(!rows[0].get::<bool, _>("thinking_budget_forced"));
        assert_eq!(rows[0].get::<String, _>("wire_profile"), "LegacyJson");
        assert!(rows[1].get::<Option<String>, _>("channel").is_none());
        assert_eq!(rows[1].get::<String, _>("termination"), "thinking_budget_aborted");
        assert_eq!(rows[1].get::<String, _>("wire_profile"), "NativeSympathetic");
        let restored: portia_exo::scheduler::AbortedActorTurn =
            serde_json::from_str(&rows[1].get::<String, _>("aborted_attempt_json")).unwrap();
        assert_eq!(restored, attempt);
        let envelope: serde_json::Value = serde_json::from_slice(&std::fs::read(stream).unwrap()).unwrap();
        assert!(envelope.get("channel").is_none());
        assert_eq!(envelope["episode_id"], "ep");
        assert_eq!(envelope["termination"], "thinking_budget_aborted");
    }
}
