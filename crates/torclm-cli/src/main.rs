//! The `torclm` command.
//!
//! - `torclm check`: does this machine run TorcLM, and how fast does it stream memory.
//! - `torclm inspect <model-dir>`: what a checkpoint holds and whether it fits in memory.
//! - `torclm load <model-dir>`: load the weights onto the GPU and check them against the files.
//! - `torclm tokenize <model-dir> --messages <file>`: the prompt and token ids of a conversation.
//!
//! Output is plain text, one fact a line. Errors go to standard error. Exit codes: 0 done,
//! 1 failed, 2 the model does not fit in memory, 3 unsupported hardware or driver, 64 wrong
//! command line.

mod check;
mod config;
mod error;
mod fmt;
mod inspect;
mod load;
mod tokenize;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};

use crate::config::Config;
use crate::error::CliError;

/// Exit code for a wrong command line (`EX_USAGE`); 2 is taken by "does not fit".
const EXIT_USAGE: u8 = 64;

/// Tokens On Rust and CUDA, for language models.
#[derive(Debug, Parser)]
#[command(name = "torclm", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Check this machine: device, driver, memory, and the streaming read ceiling.
    Check,
    /// Show what a checkpoint holds and whether it fits in memory.
    Inspect {
        /// Folder with the model's `.safetensors` files.
        model_dir: PathBuf,
    },
    /// Load a checkpoint onto the GPU and check three tensors against the files.
    Load {
        /// Folder with the model's `.safetensors` files.
        model_dir: PathBuf,
    },
    /// Show the prompt a conversation becomes and its token ids.
    Tokenize {
        /// Folder with the model's tokenizer and chat template.
        model_dir: PathBuf,
        /// JSON file: a list of `{"role", "content"}` messages, or an object with a `messages` list.
        #[arg(long)]
        messages: PathBuf,
        /// Do not end the prompt with the start of an assistant turn.
        #[arg(long)]
        no_generation_prompt: bool,
        /// Set the template's thinking switch (left unset when not given).
        #[arg(long, value_enum)]
        thinking: Option<Switch>,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum Switch {
    On,
    Off,
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(e) => {
            let _ = e.print();
            return ExitCode::from(if e.use_stderr() { EXIT_USAGE } else { 0 });
        }
    };
    match run(cli.command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {}", e.message());
            ExitCode::from(e.exit_code())
        }
    }
}

fn run(command: Command) -> Result<(), CliError> {
    match command {
        Command::Check => check::run(),
        Command::Inspect { model_dir } => inspect::run(&model_dir, &Config::from_env()?),
        Command::Load { model_dir } => load::run(&model_dir, &Config::from_env()?),
        Command::Tokenize {
            model_dir,
            messages,
            no_generation_prompt,
            thinking,
        } => tokenize::run(
            &model_dir,
            &messages,
            tokenize::Options {
                generation_prompt: !no_generation_prompt,
                thinking: thinking.map(|s| matches!(s, Switch::On)),
            },
        ),
    }
}
