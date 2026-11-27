use clap::Parser;
use portia_wsm::{execute_wsm_subcommand, WsmCli};

fn main() -> anyhow::Result<()> {
    execute_wsm_subcommand(WsmCli::parse().command)
}
