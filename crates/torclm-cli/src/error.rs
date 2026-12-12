//! What a command can fail with, and the exit code each failure gets.
//!
//! Exit codes: 0 done, 1 failed, 2 the model does not fit in memory, 3 unsupported hardware or
//! driver (including no GPU at all), 64 wrong command line.

use std::fmt::Display;

use torclm_api::ApiError;
use torclm_engine::EngineError;
use torclm_gpu::{GpuError, PlanError};
use torclm_model::{LoadError, ModelError};

/// Exit code for a wrong command line (`EX_USAGE`); 2 is taken by "does not fit".
pub const EXIT_USAGE: u8 = 64;

/// A failed command: the message for the user and the exit code that goes with it.
#[derive(Debug, PartialEq, Eq)]
pub enum CliError {
    /// The machine is not supported (exit 3).
    Unsupported(String),
    /// The model does not fit in the memory the plan allows (exit 2).
    DoesNotFit(String),
    /// A value on the command line is out of range (exit 64, like the rest of a wrong command
    /// line).
    Usage(String),
    /// Anything else (exit 1).
    Failed(String),
}

impl CliError {
    /// The process exit code.
    pub fn exit_code(&self) -> u8 {
        match self {
            CliError::Failed(_) => 1,
            CliError::DoesNotFit(_) => 2,
            CliError::Unsupported(_) => 3,
            CliError::Usage(_) => EXIT_USAGE,
        }
    }

    /// The message, without the `error:` prefix.
    pub fn message(&self) -> &str {
        match self {
            CliError::Unsupported(m)
            | CliError::DoesNotFit(m)
            | CliError::Usage(m)
            | CliError::Failed(m) => m,
        }
    }

    /// A failure that is none of the special kinds.
    pub fn failed(message: impl Display) -> Self {
        CliError::Failed(message.to_string())
    }
}

impl From<GpuError> for CliError {
    fn from(e: GpuError) -> Self {
        match e {
            GpuError::UnsupportedDevice { .. }
            | GpuError::DriverTooOld { .. }
            | GpuError::NoGpu { .. } => CliError::Unsupported(e.to_string()),
            other => CliError::Failed(other.to_string()),
        }
    }
}

impl From<PlanError> for CliError {
    fn from(e: PlanError) -> Self {
        CliError::DoesNotFit(e.to_string())
    }
}

impl From<LoadError> for CliError {
    fn from(e: LoadError) -> Self {
        match e {
            LoadError::Gpu(gpu) => gpu.into(),
            other => CliError::Failed(other.to_string()),
        }
    }
}

impl From<ModelError> for CliError {
    fn from(e: ModelError) -> Self {
        match e {
            ModelError::Gpu(gpu) => gpu.into(),
            ModelError::Load(load) => load.into(),
            precision @ ModelError::Precision(_) => CliError::Usage(precision.to_string()),
            other => CliError::Failed(other.to_string()),
        }
    }
}

impl From<EngineError> for CliError {
    fn from(e: EngineError) -> Self {
        match e {
            EngineError::Gpu(gpu) => gpu.into(),
            EngineError::Plan(plan) => plan.into(),
            EngineError::Model(model) => model.into(),
            other => CliError::Failed(other.to_string()),
        }
    }
}

impl From<ApiError> for CliError {
    fn from(e: ApiError) -> Self {
        CliError::Failed(e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_codes_follow_the_kind_of_failure() {
        let unsupported = CliError::from(GpuError::UnsupportedDevice { found: (9, 0) });
        assert_eq!(unsupported.exit_code(), 3);
        assert!(unsupported.message().contains("12.1"));
        let too_old = CliError::from(LoadError::Gpu(GpuError::DriverTooOld {
            found: 12080,
            required: 13000,
        }));
        assert_eq!(too_old.exit_code(), 3);
        let none = CliError::from(GpuError::NoGpu {
            detail: "no driver library".to_string(),
        });
        assert_eq!(none.exit_code(), 3);
        assert!(none.message().contains("no supported GPU found"));
        assert_eq!(
            CliError::from(PlanError::DoesNotFit {
                needed: 2,
                usable: 1,
                reserve: 0,
                device: None
            })
            .exit_code(),
            2
        );
        assert_eq!(CliError::failed("x").exit_code(), 1);
        assert_eq!(CliError::Usage("x".to_string()).exit_code(), 64);
    }
}
