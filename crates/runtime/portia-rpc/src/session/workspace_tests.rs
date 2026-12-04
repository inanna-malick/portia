use super::*;
use anyhow::anyhow;
use portia_sql::DbTarget;

#[test]
fn redact_db_url_credentials_scrubs_userinfo_and_percent_encoded_query_keys() {
    assert_eq!(
        redact_db_url_credentials("postgres://user:secret@localhost:5432/db?sslmode=disable"),
        "postgres://user:***@localhost:5432/db?sslmode=disable"
    );
    assert_eq!(
        redact_db_url_credentials(
            "mysql://admin:p@ss:w0rd@10.0.0.5:3306/shop?password=topsecret&timeout=5"
        ),
        "mysql://admin:***@10.0.0.5:3306/shop?password=***&timeout=5"
    );
    assert_eq!(
        redact_db_url_credentials(
            "postgres://probe:fake_secret@127.0.0.1:1/db.sqlite?%70assword=encoded_key_secret&sslmode=invalid"
        ),
        "postgres://probe:***@127.0.0.1:1/db.sqlite?%70assword=***&sslmode=invalid"
    );
    assert_eq!(
        redact_db_url_credentials(
            "postgres://localhost/db?%53slPassword=s1&%74oken=s2&access_token=s3&api_key=s4&apikey=s5&%73ecret=s6"
        ),
        "postgres://localhost/db?%53slPassword=***&%74oken=***&access_token=***&api_key=***&apikey=***&%73ecret=***"
    );
}

#[test]
fn scrub_secret_from_error_removes_both_encoded_and_decoded_secret_forms() {
    let url = "postgres://probe:s3cr%40t@127.0.0.1:1/db?%70assword=k%3Aey_secret";
    let err = anyhow!(
        "connect failed for {url}: auth rejected s3cr@t and s3cr%40t plus k:ey_secret and k%3Aey_secret"
    );
    let msg = format!("{:#}", scrub_secret_from_error(err, url));
    for forbidden in ["s3cr@t", "s3cr%40t", "k:ey_secret", "k%3Aey_secret"] {
        assert!(!msg.contains(forbidden), "leaked {forbidden:?} in {msg:?}");
    }
}

#[test]
fn failed_postgres_or_mysql_urls_never_fall_back_to_local_sqlite_file() {
    let td = tempfile::tempdir().unwrap();
    let trap_file = td.path().join("db.sqlite");
    portia_sql::SqlxMultiDbBackend::open_with_mode(DbTarget::SqliteFile(trap_file.clone()), false)
        .unwrap()
        .execute_raw_setup("CREATE TABLE local_only_witness(id INTEGER PRIMARY KEY);")
        .unwrap();

    for scheme in ["postgres", "mysql"] {
        let raw_url = format!(
            "{scheme}://probe:fake_secret@127.0.0.1:1{}?%70assword=encoded_key_secret&sslmode=invalid",
            trap_file.display()
        );
        let err = match open_rpc_session_driver(&raw_url, false, DbAccessMode::ReadOnly) {
            Ok(drv) => panic!(
                "expected {scheme} failure without SQLite fallback, got dialect {}",
                drv.dialect().as_str()
            ),
            Err(e) => e,
        };
        let msg = format!("{err:#}");
        assert!(
            !msg.contains("fake_secret"),
            "leaked userinfo secret in {msg}"
        );
        assert!(
            !msg.contains("encoded_key_secret"),
            "leaked query secret in {msg}"
        );
    }
}

#[test]
fn open_rpc_session_driver_rejects_missing_local_sqlite_file_without_creating_empty_db() {
    let td = tempfile::tempdir().unwrap();
    let missing = td.path().join("mistyped_nonexistent.sqlite");
    assert!(!missing.exists());

    for access in [
        DbAccessMode::ReadOnly,
        DbAccessMode::ReadWrite,
    ] {
        let err = match open_rpc_session_driver(&missing.display().to_string(), false, access) {
            Ok(_) => panic!("expected missing SQLite file to fail closed"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("SQLite database file not found"),
            "unexpected error: {err:#}"
        );
        assert!(
            !missing.exists(),
            "open_rpc_session_driver must never create an empty SQLite file on disk"
        );
    }

    let mem_drv = open_rpc_session_driver(":memory:", false, DbAccessMode::ReadOnly)
        .expect(":memory: target must open cleanly");
    assert_eq!(mem_drv.dialect().as_str(), "sqlite");
    assert!(
        mem_drv.current_date().is_some(),
        "live RPC session driver must stamp UTC IsoDate on open"
    );
}

#[test]
fn open_rpc_session_driver_scrubs_secrets_from_open_connection_errors() {
    let td = tempfile::tempdir().unwrap();
    let missing = td.path().join("missing_for_isolate.sqlite");
    let raw_url = format!("sqlite://{}?%70assword=s3cr%40t", missing.display());
    let err = match open_rpc_session_driver(&raw_url, true, DbAccessMode::ReadOnly) {
        Ok(_) => panic!("expected isolated copy of missing SQLite file to fail"),
        Err(e) => e,
    };
    let msg = format!("{err:#}");
    for forbidden in ["s3cr@t", "s3cr%40t"] {
        assert!(!msg.contains(forbidden), "leaked {forbidden:?} in {msg:?}");
    }
}
