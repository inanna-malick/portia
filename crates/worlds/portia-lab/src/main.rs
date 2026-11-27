//! `portia-lab` binary entry point (single unified `nursery` branching scenario-tree subcommand).

use anyhow::Result;
use clap::Parser;
use portia_lab::{execute_lab_command, LabCli};

fn main() {
    if let Err(err) = try_main() {
        eprintln!("\x1b[1;31merror:\x1b[0m {err:#}");
        std::process::exit(1);
    }
}

fn try_main() -> Result<()> {
    let cli = LabCli::parse();
    execute_lab_command(cli.command)
}
