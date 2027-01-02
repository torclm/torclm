//! The device sampler's inputs in the workspace (0.9.0 W7).

use torclm_gpu::Gpu;

use super::Workspace;
use crate::ModelError;

impl Workspace {
    /// Stages the device sampler's parameters for the first `words.len() / PARAM_WORDS` logit
    /// rows and queues their copy to [`sample_params`](Workspace::sample_params) on the step's
    /// stream (work queued after it reads them). Refused past `MAX_LOGIT_ROWS` rows.
    pub fn upload_sample_params(&mut self, gpu: &Gpu, words: &[u32]) -> Result<(), ModelError> {
        if words.len() > self.sample_params_host.len() {
            return Err(ModelError::Shape {
                block: "workspace",
                detail: format!(
                    "upload_sample_params: {} words, the buffer holds {}",
                    words.len(),
                    self.sample_params_host.len()
                ),
            });
        }
        self.sample_params_host.as_mut_slice()?[..words.len()].copy_from_slice(words);
        self.sample_params_host
            .copy_to_device(gpu.stream(), &mut self.sample_params)?;
        Ok(())
    }
}
