//! The scheduler: which rows of which requests the next step computes (design §3.3).
//!
//! One budget of [`EngineConfig::step_rows`] rows per step, no prefill and decode phases: each
//! request has `computed` tokens in the cache and receives its next rows from what is left of
//! the budget. Running requests come first, in admission order: every decoding request its one
//! row, then every prefilling request its next chunk (prompt rows, or a resumed request's
//! recomputed tokens). Then waiting requests are admitted, first come first served, while fewer
//! than [`EngineConfig::max_running`] run. A chunk is capped at [`EngineConfig::prefill_cap`]
//! rows while any other request runs, so a long prompt does not hold back the others' tokens;
//! alone, it takes the whole budget. A request that is the only one running, with none waiting,
//! takes [`EngineConfig::prompt_rows_alone`] rows instead (0.9.0 W2, the model's step rows); a
//! request arriving brings the next step back to `step_rows`.
//!
//! Blocks are allocated on demand, for exactly the rows a step computes. When a running request
//! cannot get a block, the last admitted request is preempted by recompute: its blocks go back to
//! the pool, its `computed` to 0, and it goes back to the front of the waiting queue with its
//! generated tokens, which it recomputes with its prompt once readmitted. A waiting request is
//! admitted only when its first chunk's blocks are free: admission never preempts.
//!
//! Why the queue always moves: the first admitted request is preempted only when it is alone
//! (it is then the last admitted too), and alone it fits, by the contract on [`schedule`]; a
//! lone request that does not fit anyway is reported in [`Plan::never_fits`] and leaves the
//! queue, rather than preempting itself and coming back forever. Every step gives it a row
//! (the budget is at least the running limit, [`EngineConfig::check`]), so it finishes, and the
//! next one becomes the first. A step that preempted admits nobody, so the request just preempted
//! is not readmitted at once to be preempted again.
//!
//! With the prefix cache on (design note of 5 December, §2.2-2.3), admission first looks the
//! request's prompt up: the longest chain of its full blocks already in the pool, capped so at
//! least one token is computed (its logits choose the next token). The request starts with those
//! blocks in its table (their counts raised) and `computed` at the end of the hit; it is admitted
//! only when its first chunk's new blocks fit in what is free or evictable once the hit blocks are
//! taken out of the evictable set. A request then writes only positions at or after `computed`,
//! so never a shared block. After the step, the engine publishes the blocks completed as prompt
//! rows ([`Seq::publish`]); a released request's published blocks stay cached (a preempted one
//! finds them again at readmission, unless they were evicted). With the cache off, the lookup is
//! empty and every step is M3's.
//!
//! With speculation on (0.7.0), a request that speculates ([`Seq::speculates`]) never shares a
//! step with a prompt chunk (V1's ruling (b)): over 16 rows a step leaves the row-invariant
//! decode route, so its rows would not reproduce plain decoding. While such a request decodes,
//! steps take turns: a decode step (every decoding request, verify entries included, no chunk
//! and no admission), then, when chunk work waits, a chunk step (the chunks, the admissions and
//! the requests that do not speculate; the speculating decoders sit it out), and so on. A
//! speculating request's drafts never wait on another's: every one is verified in the decode
//! step it was drafted for. With no speculating request decoding, every step is 0.6.0's.
//!
//! The scheduler is a pure function of the queue and the allocator: the same state gives the
//! same plan. It does not advance `computed` or append tokens; the engine does once the step ran.

use torclm_cache::{BLOCK_SIZE, BlockAllocator, CacheError, blocks_for, chain_hashes};
use torclm_model::{BatchError, RequestId, Row, SeqBlocks, StepBatch};

use crate::config::EngineConfig;
use crate::request::{Queue, Seq};

/// The rows one request computes in a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanEntry {
    /// The request.
    pub id: RequestId,
    /// The position of its first row (its `computed` when planned).
    pub start: usize,
    /// Rows computed, at positions `start .. start + rows`; at least 1.
    pub rows: usize,
    /// Whether the last row's logits are wanted: it is the request's last token
    /// (`start + rows == tokens.len()`), so the step chooses the next one; or a verify entry.
    pub wants_logits: bool,
    /// Drafts verified after the request's last token (speculative decoding): the entry's rows
    /// are `[last token, d1..d_drafts]`, every one a logit row; 0 for any other entry.
    pub drafts: usize,
}

/// What one step computes, and who was preempted to make room.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plan {
    /// The entries, in row order: decoding requests, then chunks, then admitted requests.
    pub entries: Vec<PlanEntry>,
    /// Requests preempted this step, in the order they were preempted (they are now at the front
    /// of the waiting queue, first preempted last).
    pub preempted: Vec<RequestId>,
    /// Requests that can never get their next block: alone, with every other block of the pool
    /// free, they still lack one (they outgrew the pool, which the contract on [`schedule`] rules
    /// out). They are out of the queue, their blocks released; the engine fails them.
    pub never_fits: Vec<RequestId>,
    /// Requests admitted this step with a prefix-cache hit, and the prompt tokens hit, in
    /// admission order (a miss is not listed).
    pub cached: Vec<(RequestId, usize)>,
}

/// Plans the next step: moves admitted requests from `waiting` to `running`, preempted ones back
/// to the front of `waiting`, and allocates from `alloc` the blocks the planned rows need. An
/// empty plan means nothing can run now (no request, or the first waiting one waits for blocks).
///
/// # Contract
///
/// `config` passed [`EngineConfig::check`]. The engine stops a request before its next position
/// reaches `min(context cap, allocator blocks × 16)` and refuses at submit a prompt that does not
/// fit that bound, so a request alone always fits the pool. One that breaks it is reported in
/// [`Plan::never_fits`], never left to loop. Cancels and finished requests are removed (and their
/// blocks released) before `schedule`, never between `schedule` and [`build_batch`].
///
/// # Panics
///
/// When the allocator refuses a preempted request's blocks: a table holding a block the allocator
/// does not count as allocated is a bug, not a state to recover from.
pub fn schedule(queue: &mut Queue, alloc: &mut BlockAllocator, config: &EngineConfig) -> Plan {
    debug_assert!(config.check().is_ok(), "{:?}", config.check());
    let first = if !speculating_decoder(queue) {
        Mix::All
    } else {
        let chunks = chunk_work(queue, config);
        let turn = chunks && queue.chunk_turn;
        queue.chunk_turn = chunks && !turn;
        if turn { Mix::Chunks } else { Mix::Decode }
    };
    // A pass can plan nothing: every request it may hold was preempted (a request can preempt
    // itself), or none of them can run (the chunks' turn while the first waiting request waits
    // for blocks). Then the other kind of step is planned in the same call, its preemptions added,
    // so a plan is empty only when nothing at all can run: the engine never sees an empty plan
    // beside running requests. Each further pass either plans rows or takes a request out of
    // `running`, so the loop ends.
    let mut plan = Plan::default();
    let mut mix = first;
    let mut idle_passes = 0;
    loop {
        // A step that preempted admits nobody (the request just preempted would come back at
        // once), unless nobody runs any more: then admission is the only way forward.
        let admit_ok = plan.preempted.is_empty() || queue.running.is_empty();
        let pass = plan_step(queue, alloc, config, mix, admit_ok);
        let progress = !pass.preempted.is_empty() || !pass.never_fits.is_empty();
        plan.preempted.extend(pass.preempted);
        plan.never_fits.extend(pass.never_fits);
        plan.cached.extend(pass.cached);
        plan.entries = pass.entries;
        if !plan.entries.is_empty() {
            return plan;
        }
        idle_passes = if progress { 0 } else { idle_passes + 1 };
        if idle_passes == 2 || (queue.running.is_empty() && queue.waiting.is_empty()) {
            return plan;
        }
        mix = match mix {
            _ if !speculating_decoder(queue) => Mix::All,
            Mix::Decode => Mix::Chunks,
            Mix::Chunks | Mix::All => Mix::Decode,
        };
    }
}

/// Whether a request that speculates is decoding.
fn speculating_decoder(queue: &Queue) -> bool {
    queue.running.iter().any(|s| s.speculates && is_decoding(s))
}

/// Which rows a step may hold (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mix {
    /// Every request, as in 0.6.0: no speculating request decodes.
    All,
    /// Decoding requests only, verify entries included: no chunk, no admission.
    Decode,
    /// Chunks, admissions and the decoding requests that do not speculate.
    Chunks,
}

/// Whether a chunk could run: a running request prefills (or recomputes), or a request waits
/// below the running limit.
fn chunk_work(queue: &Queue, config: &EngineConfig) -> bool {
    queue
        .running
        .iter()
        .any(|s| s.remaining() > 0 && !is_decoding(s))
        || (!queue.waiting.is_empty() && queue.running.len() < config.max_running)
}

/// The plan of a step holding the rows `mix` allows.
fn plan_step(
    queue: &mut Queue,
    alloc: &mut BlockAllocator,
    config: &EngineConfig,
    mix: Mix,
    admit_ok: bool,
) -> Plan {
    let mut plan = Plan::default();
    // A request alone (running or waiting, nobody else) takes the larger budget for its prompt
    // chunk (0.9.0 W2); any second request brings the step back to `step_rows`.
    let alone = queue.running.len() + queue.waiting.len() == 1;
    let mut budget = if alone {
        config.model_rows()
    } else {
        config.step_rows
    };
    let order: Vec<RequestId> = queue.running.iter().map(|s| s.id).collect();
    // Decoding requests first, then the chunks, each pass in admission order.
    for decode_pass in [true, false] {
        if !decode_pass && mix == Mix::Decode {
            break;
        }
        for &id in &order {
            if budget == 0 {
                break;
            }
            // A request preempted earlier in this step is no longer running.
            let Some(seq) = queue.running.iter().find(|s| s.id == id) else {
                continue;
            };
            if seq.remaining() == 0 || is_decoding(seq) != decode_pass {
                continue;
            }
            if mix == Mix::Chunks && seq.speculates && decode_pass {
                continue;
            }
            let cap = if queue.running.len() > 1 {
                config.prefill_cap
            } else {
                usize::MAX
            };
            let planned = match verify_entry(seq, budget) {
                Some(verify) => verify,
                None => entry(seq, seq.remaining().min(budget).min(cap)),
            };
            if planned.rows == 0 {
                continue;
            }
            if reserve(queue, id, planned.rows, alloc, &mut plan, &mut budget) {
                plan.entries.push(planned);
                budget -= planned.rows;
            }
        }
    }
    if (admit_ok && plan.preempted.is_empty() || queue.running.is_empty()) && mix != Mix::Decode {
        admit(queue, alloc, config, &mut plan, budget);
    }
    plan
}

/// A request whose only row to compute is a generated token: it decodes. A request recomputing
/// after a preemption is a chunk until it reaches its last token.
fn is_decoding(seq: &Seq) -> bool {
    seq.computed >= seq.prompt_len && seq.remaining() == 1
}

/// The verify entry of a decoding `seq` holding drafts ([`Seq::drafts`]): its last token and its
/// drafts, when they fit the budget. Otherwise `None`: the drafts are ignored and the request
/// decodes one row. The engine drafts only for a speculating request, and [`schedule`] plans a
/// speculating decoder only in a step without chunks, so no prompt chunk ever shares a step with
/// verify rows (V1's ruling).
fn verify_entry(seq: &Seq, budget: usize) -> Option<PlanEntry> {
    let drafts = seq.drafts.len();
    (drafts > 0 && is_decoding(seq) && drafts < budget).then_some(PlanEntry {
        id: seq.id,
        start: seq.computed,
        rows: 1 + drafts,
        wants_logits: true,
        drafts,
    })
}

/// The blocks `seq` lacks to compute `rows` more rows.
fn blocks_lacking(seq: &Seq, rows: usize) -> u32 {
    let lacking = blocks_for(seq.computed + rows).saturating_sub(seq.table.blocks().len());
    // More than `u32::MAX` blocks is more than any pool: the allocation is refused.
    u32::try_from(lacking).unwrap_or(u32::MAX)
}

/// The next `rows` rows of `seq`.
fn entry(seq: &Seq, rows: usize) -> PlanEntry {
    PlanEntry {
        id: seq.id,
        start: seq.computed,
        rows,
        wants_logits: seq.computed + rows == seq.tokens.len(),
        drafts: 0,
    }
}

/// Gives the running request `id` the blocks for `rows` more rows, preempting the last admitted
/// request until they are free or `id` itself was preempted (then `false`). When `id` is the
/// only request running and still lacks blocks, it can never fit: it goes to `never_fits`.
fn reserve(
    queue: &mut Queue,
    id: RequestId,
    rows: usize,
    alloc: &mut BlockAllocator,
    plan: &mut Plan,
    budget: &mut usize,
) -> bool {
    loop {
        let Some(seq) = queue.running.iter_mut().find(|s| s.id == id) else {
            return false;
        };
        if let Ok(blocks) = alloc.allocate(blocks_lacking(seq, rows)) {
            seq.table.extend(blocks);
            return true;
        }
        // `id` is running, so there is a last admitted request.
        let Some(victim) = queue.running.pop() else {
            return false;
        };
        let preempted_self = victim.id == id;
        if preempted_self && queue.running.is_empty() {
            never_fits(victim, alloc, plan);
            return false;
        }
        preempt(victim, queue, alloc, plan, budget);
        if preempted_self {
            return false;
        }
    }
}

/// Preempts `victim` by recompute: its blocks back to the pool, nothing computed, its tokens
/// kept, at the front of the waiting queue; its rows planned this step, if any, are taken back.
///
/// With the prefix cache on, its published blocks stay cached (tail first in the LRU queue), so
/// its readmission most likely finds its prompt again.
fn preempt(
    mut victim: Seq,
    queue: &mut Queue,
    alloc: &mut BlockAllocator,
    plan: &mut Plan,
    budget: &mut usize,
) {
    release(&mut victim, alloc);
    victim.computed = 0;
    victim.drafts.clear();
    if let Some(at) = plan.entries.iter().position(|e| e.id == victim.id) {
        *budget += plan.entries.remove(at).rows;
    }
    plan.preempted.push(victim.id);
    queue.waiting.push_front(victim);
}

/// Takes `seq` out for good: alone with the whole pool, it still lacks a block.
fn never_fits(mut seq: Seq, alloc: &mut BlockAllocator, plan: &mut Plan) {
    release(&mut seq, alloc);
    plan.never_fits.push(seq.id);
}

/// Releases `seq`'s blocks; a refusal is a bug (see [`Seq::release`]).
fn release(seq: &mut Seq, alloc: &mut BlockAllocator) {
    if let Err(err) = seq.release(alloc) {
        panic!(
            "request {}'s table holds a block the allocator refuses: {err}",
            seq.id.0
        );
    }
}

/// Admits waiting requests in order while the running limit, the budget and the blocks allow
/// (free, or cached and not part of the request's own hit); the first one that does not fit stops
/// admission (nobody overtakes it). Each starts after its prefix-cache hit, if any.
fn admit(
    queue: &mut Queue,
    alloc: &mut BlockAllocator,
    config: &EngineConfig,
    plan: &mut Plan,
    mut budget: usize,
) {
    while queue.running.len() < config.max_running && budget > 0 {
        let Some(seq) = queue.waiting.front_mut() else {
            return;
        };
        let cap = if queue.running.is_empty() {
            usize::MAX
        } else {
            config.prefill_cap
        };
        debug_assert!(
            seq.computed == 0 && seq.table.blocks().is_empty(),
            "a waiting request holds blocks"
        );
        let hit = cache_hit(seq, alloc);
        let computed = hit.len() * BLOCK_SIZE;
        let rows = seq
            .tokens
            .len()
            .saturating_sub(computed)
            .min(budget)
            .min(cap);
        if rows == 0 {
            return;
        }
        let new = blocks_for(computed + rows).saturating_sub(hit.len());
        let new = u32::try_from(new).unwrap_or(u32::MAX);
        let blocks = match alloc.acquire(&hit, new) {
            Ok(blocks) => blocks,
            // Not enough free or evictable blocks: it waits, and nobody overtakes it.
            Err(CacheError::Exhausted { .. }) => return,
            // A hit the pool refuses (a lookup and the index disagree): a bug, as a refused
            // release is.
            Err(err) => panic!(
                "request {}'s prefix-cache hit is refused by the pool: {err}",
                seq.id.0
            ),
        };
        let Some(mut seq) = queue.waiting.pop_front() else {
            return;
        };
        seq.computed = computed;
        seq.published = hit.len();
        seq.cached_tokens.get_or_insert(computed);
        if computed > 0 {
            plan.cached.push((seq.id, computed));
        }
        seq.table.extend(hit);
        seq.table.extend(blocks);
        plan.entries.push(entry(&seq, rows));
        queue.running.push(seq);
        budget -= rows;
    }
}

/// The blocks of `seq`'s prompt already in the prefix cache (none with the cache off), at most
/// `(tokens - 1) / 16` of them, so at least one token is computed: its logits choose the next.
/// Names the prompt's full blocks first, once per request, from the root salted with the
/// request's `cache_salt` if it has one.
fn cache_hit(seq: &mut Seq, alloc: &BlockAllocator) -> Vec<u32> {
    let Some(root) = alloc.chain_root() else {
        return Vec::new();
    };
    let prompt = &seq.tokens[..seq.prompt_len.min(seq.tokens.len())];
    let salt = seq.cache_salt.as_ref();
    // A salted request's chain starts from the root salted with it: it shares only its salt's.
    let names = seq.prompt_names.get_or_insert_with(|| {
        let root = salt.map_or(root, |salt| root.salted(salt));
        chain_hashes(root, prompt)
    });
    let cap = seq.tokens.len().saturating_sub(1) / BLOCK_SIZE;
    alloc.lookup(names, cap)
}

/// The step batch of `plan`: each entry's rows in plan order (positions `start .. start + rows`,
/// [`RowKind::Prompt`](torclm_model::RowKind::Prompt) before the request's `prompt_len`,
/// [`RowKind::Decode`](torclm_model::RowKind::Decode) after, also when recomputed), its table,
/// and the logit rows of the entries that want logits, in plan order.
///
/// An entry for a request no longer running is refused as [`BatchError::MissingTable`]; it does
/// not happen when cancels are applied before [`schedule`], never between it and `build_batch`.
/// An entry whose rows go past its request's tokens (a stale plan) is refused as
/// [`BatchError::PastContext`], with the request's token count as the capacity.
pub fn build_batch(queue: &Queue, plan: &Plan) -> Result<StepBatch, BatchError> {
    let total: usize = plan.entries.iter().map(|e| e.rows).sum();
    let mut rows = Vec::with_capacity(total);
    let mut logit_rows = Vec::new();
    let mut tables = Vec::with_capacity(plan.entries.len());
    for entry in &plan.entries {
        let seq = queue
            .running
            .iter()
            .find(|s| s.id == entry.id)
            .ok_or(BatchError::MissingTable { request: entry.id })?;
        let end = entry.start.saturating_add(entry.rows);
        // A verify entry's last rows are its drafts, past the request's tokens.
        let past = |end: usize| BatchError::PastContext {
            position: u32::try_from(end.saturating_sub(1)).unwrap_or(u32::MAX),
            capacity: seq.tokens.len(),
        };
        let real_end = end.saturating_sub(entry.drafts);
        let tokens = seq.tokens.get(entry.start..real_end).ok_or(past(end))?;
        let drafts = seq.drafts.get(..entry.drafts).ok_or(past(end))?;
        if entry.drafts > 0 && real_end != seq.tokens.len() {
            return Err(past(end));
        }
        let first_logit = rows.len() + tokens.len().saturating_sub(1);
        for (i, &token) in tokens.iter().chain(drafts).enumerate() {
            let position = entry.start + i;
            rows.push(Row {
                request: seq.id,
                // A position past `u32` is past any table: refused below as `PastTable`.
                position: u32::try_from(position).unwrap_or(u32::MAX),
                token,
                kind: seq.kind(position),
            });
        }
        if entry.drafts > 0 {
            logit_rows.extend(first_logit..rows.len());
        } else if entry.wants_logits && entry.rows > 0 {
            logit_rows.push(rows.len() - 1);
        }
        tables.push(SeqBlocks {
            request: seq.id,
            blocks: seq.table.blocks().to_vec(),
        });
    }
    StepBatch::with_tables(rows, logit_rows, tables)
}
