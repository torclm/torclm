//! The counts the engine thread publishes after each step ([`crate::EngineStats`]): the pool's
//! blocks, the queue's lengths, and each request's wait in the queue (for the server's metrics).

use std::time::{Duration, Instant};

use super::EngineCore;
use crate::Step;
use crate::scheduler::Plan;

/// A request's wait in the queue: from its submission to its first step.
#[derive(Debug, Clone, Copy)]
pub(super) struct QueueClock {
    submitted: Instant,
    queued: Option<Duration>,
}

impl QueueClock {
    /// A request submitted now.
    pub(super) fn new() -> QueueClock {
        QueueClock {
            submitted: Instant::now(),
            queued: None,
        }
    }

    /// Its wait, once it had a step.
    pub(super) fn queued(&self) -> Option<Duration> {
        self.queued
    }
}

impl<S: Step> EngineCore<S> {
    /// Stops the clock of each request at its first step: one clock read a request.
    pub(super) fn stamp_queued(&mut self, plan: &Plan) {
        for entry in &plan.entries {
            if let Some(request) = self.requests.get_mut(&entry.id) {
                let clock = &mut request.clock;
                if clock.queued.is_none() {
                    clock.queued = Some(clock.submitted.elapsed());
                }
            }
        }
    }

    /// Requests running (admitted, not finished).
    pub fn running(&self) -> usize {
        self.queue.running.len()
    }

    /// Requests waiting (not admitted yet, or preempted).
    pub fn waiting(&self) -> usize {
        self.queue.waiting.len()
    }

    /// Blocks free in the allocator (with the prefix cache on, not counting the cached ones).
    /// Idle, the pool is whole when [`referenced_blocks`](EngineCore::referenced_blocks) is 0:
    /// `free + cached == total`.
    pub fn free_blocks(&self) -> usize {
        self.alloc.free_blocks() as usize
    }

    /// Blocks cached and unreferenced (prefix cache on): findable by a later request, evictable.
    pub fn cached_blocks(&self) -> usize {
        self.alloc.cached_blocks() as usize
    }

    /// Blocks held by at least one request.
    pub fn referenced_blocks(&self) -> usize {
        self.alloc.referenced_blocks() as usize
    }

    /// Blocks the allocator holds.
    pub fn total_blocks(&self) -> usize {
        self.alloc.total_blocks() as usize
    }

    /// Cached blocks evicted to make room since the core was made.
    pub fn evictions(&self) -> u64 {
        self.alloc.evictions()
    }
}
