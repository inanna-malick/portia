//! Live GPU/MPS Roguelite Stress Limits integration suite (`<= 350` LOC per file, pure
//! `portia-runtime` + `portia-sql` dependencies).

mod roguelite_stress_ladders;

use portia_runtime::StdioQwenWorkerClient;

#[test]
#[ignore = "requires live PyTorch GPU/MPS worker; run with --ignored --nocapture"]
fn live_gpu_roguelite_stress_limits() {
    let model_id = std::env::var("PORTIA_STRESS_MODEL")
        .unwrap_or_else(|_| "Qwen/Qwen3.5-0.8B-Base".to_string());
    let ladder_filter = std::env::var("PORTIA_STRESS_LADDER").unwrap_or_default();
    let should_run = |name: &str| {
        ladder_filter.is_empty() || name.contains(&ladder_filter) || ladder_filter.starts_with(name)
    };
    eprintln!("=== [ROGUELITE LIVE STRESS LIMITS] model={model_id} filter={ladder_filter:?} ===");
    let mut worker =
        StdioQwenWorkerClient::spawn_default(&model_id, None).expect("spawn live stdio worker");

    let mut results = Vec::new();
    roguelite_stress_ladders::ladders_1_to_5::run_ladders_1_to_5(
        &mut worker,
        &should_run,
        &mut results,
    );
    roguelite_stress_ladders::ladder_6_torture::run_ladder_6(
        &mut worker,
        &ladder_filter,
        &should_run,
        &mut results,
    );
    roguelite_stress_ladders::ladder_7_frontier::run_ladder_7(
        &mut worker,
        &should_run,
        &mut results,
    );

    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "model": model_id,
            "results": results,
        }))
        .unwrap()
    );
}
