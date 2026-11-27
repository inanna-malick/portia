//! Standalone weight-space micromachine experiments.
pub mod category;
pub mod wsm_cli;
pub mod wsm_cmd;
pub use portia_arch::report::write_json_atomic_persist;
pub use wsm_cli::{execute_wsm_subcommand, WsmSubcommand};

#[derive(clap::Parser, Debug)]
#[command(name = "portia-wsm", version, about = "Weight-space micromachine experiments")]
pub struct WsmCli {
    #[command(subcommand)]
    pub command: WsmSubcommand,
}
