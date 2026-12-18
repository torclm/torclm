//! The launch mechanisms against the plain loop on the whole model (0.5.0): every reference
//! prompt alone, greedy, with its logits captured, once with programmatic dependent launch and
//! once without, on the one load; the ids and every logit bit must be the same.

use super::judge::bitwise;
use super::{Bench, TOP, finished, verdict};

/// `pdl_tokens_on_and_off`: PDL changes when a kernel may start, never a bit.
pub(super) fn pdl_tokens_on_and_off(b: &mut Bench<'_, '_>) -> Result<(), String> {
    let options = b.free_options(TOP, true);
    let was = b.session.launch_mode().pdl;
    b.session.set_pdl(true);
    let on = b.solo(false, &options);
    b.session.set_pdl(false);
    let off = b.solo(false, &options);
    b.session.set_pdl(was);
    let (on, off) = (on?, off?);
    let mut failures = Vec::new();
    let mut rows = 0;
    for ((r, x), y) in b.references.iter().zip(&on).zip(&off) {
        match finished(x)
            .and_then(|_| finished(y))
            .and_then(|_| bitwise(x, y))
        {
            Ok(()) => rows += x.logits.len(),
            Err(e) => failures.push(format!("{}: {e}", r.id)),
        }
    }
    println!(
        "INFO pdl_tokens_on_and_off: {} prompts alone, PDL on then off: {} of {} bit-identical \
         ({rows} rows of logits)",
        b.references.len(),
        b.references.len() - failures.len(),
        b.references.len()
    );
    verdict(failures)
}
