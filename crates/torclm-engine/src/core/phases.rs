//! Where the host's time goes in one engine step, for the bench (`torclm bench`): switched on
//! by the bench only, so `serve` and `chat` take no clock reading for it.

use std::time::{Duration, Instant};

use crate::StepPhases;

/// Host time by phase, summed over `steps` steps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PhaseTimes {
    /// Choosing each next id and sending the events (`next_id`, the stops and the endings).
    pub sampling: Duration,
    /// Cancels, `schedule`, `build_batch` and `check_writes`.
    pub schedule: Duration,
    /// Laying out the step's inputs and copying them to the device.
    pub stage: Duration,
    /// Launching the kernels (or replaying their graph).
    pub launch: Duration,
    /// Waiting for the logits to reach the host.
    pub wait: Duration,
    /// Steps counted.
    pub steps: u64,
    /// Steps that replayed a captured graph.
    pub replays: u64,
}

impl PhaseTimes {
    /// Each duration divided by the steps (the mean a step); `steps` and `replays` kept.
    pub fn per_step(&self) -> PhaseTimes {
        let n = u32::try_from(self.steps.max(1)).unwrap_or(u32::MAX);
        PhaseTimes {
            sampling: self.sampling / n,
            schedule: self.schedule / n,
            stage: self.stage / n,
            launch: self.launch / n,
            wait: self.wait / n,
            ..*self
        }
    }

    /// The mean of `times`, field by field (an empty list gives zeros); `steps` and `replays`
    /// are integer means, truncated when the windows differ.
    pub fn mean(times: &[PhaseTimes]) -> PhaseTimes {
        let n = u32::try_from(times.len().max(1)).unwrap_or(u32::MAX);
        let sum = |f: fn(&PhaseTimes) -> Duration| times.iter().map(f).sum::<Duration>() / n;
        PhaseTimes {
            sampling: sum(|t| t.sampling),
            schedule: sum(|t| t.schedule),
            stage: sum(|t| t.stage),
            launch: sum(|t| t.launch),
            wait: sum(|t| t.wait),
            steps: times.iter().map(|t| t.steps).sum::<u64>() / u64::from(n),
            replays: times.iter().map(|t| t.replays).sum::<u64>() / u64::from(n),
        }
    }

    /// Adds one step: the host time before the model ran (`schedule`), the model step's own
    /// (`model`, and the phases it reported, if it did: else all of it counts as launch) and
    /// the time after (`sampling`).
    pub(crate) fn record(
        &mut self,
        schedule: Duration,
        model: Duration,
        inner: Option<StepPhases>,
        sampling: Duration,
    ) {
        self.schedule += schedule;
        self.sampling += sampling;
        match inner {
            Some(p) => {
                self.stage += p.stage;
                self.launch += p.launch;
                self.wait += p.wait;
                self.replays += u64::from(p.replayed);
            }
            None => self.launch += model,
        }
        self.steps += 1;
    }
}

/// A stopwatch that reads no clock when off.
pub(crate) struct Lap(Option<Instant>);

impl Lap {
    /// Starts now when `on`.
    pub(crate) fn new(on: bool) -> Lap {
        Lap(on.then(Instant::now))
    }

    /// Time since the last lap (or the start); zero when off.
    pub(crate) fn lap(&mut self) -> Duration {
        match &mut self.0 {
            Some(t) => {
                let now = Instant::now();
                now.duration_since(std::mem::replace(t, now))
            }
            None => Duration::ZERO,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_without_phases_counts_all_its_step_as_launch() {
        let ms = Duration::from_millis;
        let mut t = PhaseTimes::default();
        t.record(ms(1), ms(10), None, ms(2));
        let inner = StepPhases {
            stage: ms(1),
            launch: ms(2),
            wait: ms(3),
            replayed: true,
        };
        t.record(ms(1), ms(6), Some(inner), ms(2));
        assert_eq!((t.steps, t.replays), (2, 1));
        assert_eq!((t.schedule, t.sampling), (ms(2), ms(4)));
        assert_eq!((t.stage, t.launch, t.wait), (ms(1), ms(12), ms(3)));
    }
}
