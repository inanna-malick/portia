//! `portia-lab` binary entry point (`nursery` & `sql-matrix`).

use anyhow::Result;
use clap::Parser;
use portia_cli::format_surfaced_error_ansi;
use portia_lab::{execute_lab_command, LabCli};

fn main() {
    if let Err(err) = try_main() {
        eprintln!("{}", format_surfaced_error_ansi(&err));
        std::process::exit(1);
    }
}

fn try_main() -> Result<()> {
    let cli = LabCli::parse();
    execute_lab_command(cli.command)
}
