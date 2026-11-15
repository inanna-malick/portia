use super::*;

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
    let ws = DbWorkspace::RemoteUrl {
        dialect: "postgres".to_string(),
        redacted_url: redact_db_url_credentials("postgresql://alice:s3cr3t@db.internal/prod"),
        raw_url: "postgresql://alice:s3cr3t@db.internal/prod".to_string(),
    };
    assert_eq!(ws.source_db_display(), "postgresql://alice:***@db.internal/prod");
    assert_eq!(ws.working_db_display(), "postgresql://alice:***@db.internal/prod");
    assert!(!ws.source_db_display().contains("s3cr3t"));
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
    portia_sql::SqlxMultiDbBackend::open_with_mode(
        DbTarget::SqliteFile(trap_file.clone()),
        false,
    )
    .unwrap()
    .execute_raw_setup("CREATE TABLE local_only_witness(id INTEGER PRIMARY KEY);")
    .unwrap();

    for scheme in ["postgres", "mysql"] {
        let raw_url = format!(
            "{scheme}://probe:fake_secret@127.0.0.1:1{}?%70assword=encoded_key_secret&sslmode=invalid",
            trap_file.display()
        );
        let target = DbTarget::parse(&raw_url).unwrap();
        assert_eq!(local_path_from_sqlite_url(&target), None);
        let err = match resolve_workspace_and_open_driver(&raw_url, false, 10, true) {
            Ok((ws, _)) => panic!(
                "expected {scheme} failure without SQLite fallback, got workspace {}",
                ws.dialect_str()
            ),
            Err(e) => e,
        };
        let msg = format!("{err:#}");
        assert!(!msg.contains("fake_secret"), "leaked userinfo secret in {msg}");
        assert!(!msg.contains("encoded_key_secret"), "leaked query secret in {msg}");
    }
}
