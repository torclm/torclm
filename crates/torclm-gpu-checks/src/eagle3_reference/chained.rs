//! The chained pass of `eagle3_draft_matches_cpu_reference` (0.8.0 W5): one row after the
//! catch-up, eager and graphed, against the reference and against each other.

use torclm_engine::spec::{DraftPass, DraftSource};
use torclm_engine::{Session, Step};
use torclm_gpu::Gpu;
use torclm_model::draft::{ChainRow, Stage};
use torclm_model::{RequestId, Row, RowKind, SeqBlocks, StepBatch};
use torclm_reference::compare::bounds::dot_mma_output;

use super::{
    CatchUpOut, Verdict, bf16, compare, norm_bounds, product, rms_norm, rms_norm_bf16, rope_bf16,
    split, ulp,
};
use crate::eagle3::{CPU_REF, text};

/// A chained pass's path, its buffers and its draft.
type Seen = (&'static str, Vec<Vec<f64>>, Option<u32>);

/// Every stage buffer of a one-row pass, in [`STAGES`] order, then its logits and its stored
/// key and value: what the eager and the graphed chained pass must give bit for bit.
const STAGES: [Stage; 14] = [
    Stage::H,
    Stage::Cat,
    Stage::Q,
    Stage::K,
    Stage::V,
    Stage::QRot,
    Stage::Att,
    Stage::O,
    Stage::X,
    Stage::N,
    Stage::GateUp,
    Stage::Act,
    Stage::Down,
    Stage::Out,
];

/// The chained pass after the catch-up (0.8.0 W5): one row at position `n` with the catch-up's
/// draft `first`, its input the frontier the catch-up kept in slot 0. Run eager (one pass, as
/// the 0.7.0 chain) and graphed (`Step::draft_chain`), each after the catch-up is run again
/// (which restores the frontier); each compared stage by stage with the reference fed the
/// device's stage before, its attention over the catch-up's stored keys and values, and the
/// graphed pass's every buffer equal to the eager pass's, bit for bit. The failures.
pub(super) fn chained(
    gpu: &Gpu,
    session: &mut Session<'_>,
    c: &CatchUpOut,
    first: u32,
) -> Result<Vec<String>, String> {
    let n = c.n;
    let request = RequestId(1);
    let table: Vec<u32> = (0..(n + 1).div_ceil(16) as u32).collect();
    let row = Row {
        request,
        position: n as u32,
        token: first,
        kind: RowKind::Decode,
    };
    let tables = vec![SeqBlocks {
        request,
        blocks: table.clone(),
    }];
    let mut failures = Vec::new();
    let mut seen: Vec<Seen> = Vec::new();
    for graphed in [false, true] {
        session.draft(&c.pass).map_err(text)?;
        let path = if graphed { "graphed" } else { "eager" };
        let draft = if graphed {
            if session.chain_replays().1 == 0 {
                println!("INFO {CPU_REF}: chained pass, graphed: skipped (no chain graph)");
                continue;
            }
            let chain = ChainRow {
                request,
                slot: 0,
                start: n,
                drafts: 2,
                first,
                table: table.clone(),
            };
            let out = session
                .draft_chain(std::slice::from_ref(&chain))
                .map_err(text)?
                .ok_or("the chain did not replay")?;
            out[0][0]
        } else {
            let pass = DraftPass {
                batch: StepBatch::with_tables(vec![row], Vec::new(), tables.clone())
                    .map_err(text)?,
                source: DraftSource::Slots(vec![0]),
                outs: vec![(0, 0)],
            };
            session.draft(&pass).map_err(text)?[0]
        };
        let emb = session
            .shared_embedding_rows(&[first])
            .map_err(text)?
            .ok_or("the embedding is not shared")?;
        let head = session.draft_head_ref().ok_or("no drafter")?;
        let mut bufs = Vec::new();
        for stage in STAGES {
            bufs.push(head.stage_to_host(gpu, stage, 1).map_err(text)?);
        }
        bufs.push(head.logits_to_host(gpu, 1).map_err(text)?);
        let (k_cache, v_cache) = head.kv_prefix_to_host(gpu, n + 1).map_err(text)?;
        bufs.push(k_cache);
        bufs.push(v_cache);
        let verdicts = chained_verdicts(gpu, head, n, &c.last_out, &emb, &bufs)?;
        for s in &verdicts {
            println!(
                "INFO {CPU_REF}: chained pass, {path}: stage {}: {} past the bound; worst {:.3} \
                 of its bound at channel {}",
                s.name, s.over, s.worst, s.channel
            );
            if s.over > 0 {
                failures.push(format!(
                    "chained pass, {path}: stage {}: {} past the bound (worst {:.3} at channel {})",
                    s.name, s.over, s.worst, s.channel
                ));
            }
        }
        println!("INFO {CPU_REF}: chained pass, {path}: draft {draft:?}");
        seen.push((path, bufs, draft));
    }
    if let [(_, eager, d_eager), (_, graphed, d_graphed)] = &seen[..] {
        let names = STAGES.iter().map(|s| format!("{s:?}")).chain([
            "logits".to_string(),
            "k cache".to_string(),
            "v cache".to_string(),
        ]);
        for ((name, e), g) in names.zip(eager).zip(graphed) {
            // Bit for bit: equal as f64 from BF16 values (and both NaN-free by the bounds).
            if let Some(at) = e
                .iter()
                .zip(g)
                .position(|(a, b)| a.to_bits() != b.to_bits())
            {
                failures.push(format!(
                    "chained pass: graphed {name} differs from eager at {at} ({} vs {})",
                    g[at], e[at]
                ));
            }
        }
        if d_eager != d_graphed {
            failures.push(format!(
                "chained pass: graphed draft {d_graphed:?}, eager {d_eager:?}"
            ));
        }
    }
    Ok(failures)
}

/// The stage verdicts of a chained pass of one row at position `n` from its buffers `bufs`
/// ([`STAGES`], logits, the cache's first `n + 1` keys and values): its input is the frontier
/// `h_want` (a copy, bound zero), its embedding `emb`.
fn chained_verdicts(
    gpu: &Gpu,
    head: &torclm_model::draft::DraftHead,
    n: usize,
    h_want: &[f64],
    emb: &[f64],
    bufs: &[Vec<f64>],
) -> Result<Vec<Verdict>, String> {
    let l = head.layout().clone();
    let w = |name: &str| -> Result<Vec<f64>, String> {
        head.weight_to_host(gpu, name)
            .map_err(text)?
            .ok_or_else(|| format!("no `{name}`"))
    };
    let layer = |name: &str| w(&format!("layers.0.{name}.weight"));
    let (h, hd, heads, kvh) = (l.fc[0] as usize, l.head_dim, l.heads, l.kv_heads);
    let (q_w, kv_w, inter, vocab) = (
        heads * hd,
        kvh * hd,
        l.mlp[0][0] as usize,
        l.head[0] as usize,
    );
    let eps = l.rms_norm_eps;
    let [
        h_dev,
        cat_dev,
        q_dev,
        k_dev,
        v_dev,
        q_rot_dev,
        att_dev,
        o_dev,
        x_dev,
        n_dev,
        gu_dev,
        act_dev,
        down_dev,
        out_dev,
        logits_dev,
        k_cache,
        v_cache,
    ] = bufs
    else {
        return Err(format!("{} buffers, 17 expected", bufs.len()));
    };
    let zeros = |len: usize| vec![0.0; len];
    let mut v = Vec::new();
    v.push(compare("h (frontier)", h_dev, h_want, &zeros(h), h));
    let (en_dev, hn_dev) = split(cat_dev, h);
    let want = rms_norm_bf16(h_dev, &layer("hidden_norm")?, eps);
    v.push(compare("hn", &hn_dev, &want, &norm_bounds(&want), h));
    let want = rms_norm_bf16(emb, &layer("input_layernorm")?, eps);
    v.push(compare("en", &en_dev, &want, &norm_bounds(&want), h));
    for (name, got, wname, width) in [
        ("q", q_dev, "self_attn.q_proj", q_w),
        ("k", k_dev, "self_attn.k_proj", kv_w),
        ("v", v_dev, "self_attn.v_proj", kv_w),
    ] {
        let (want, bound) = product(cat_dev, &layer(wname)?, 1, width, 2 * h);
        v.push(compare(name, got, &want, &bound, width));
    }
    // RoPE at position n: the table's row n.
    let table = torclm_model::rope::rope_table(l.rope_theta, hd, None, n + 1);
    let at = &table[n * hd..(n + 1) * hd];
    let want = rope_bf16(q_dev, heads, hd, 1, at);
    v.push(compare("q rope", q_rot_dev, &want, &zeros(want.len()), q_w));
    let k_rot = rope_bf16(k_dev, kvh, hd, 1, at);
    let k_stored = &k_cache[n * kv_w..(n + 1) * kv_w];
    v.push(compare(
        "k after rope (cache)",
        k_stored,
        &k_rot,
        &zeros(kv_w),
        kv_w,
    ));
    let v_stored = &v_cache[n * kv_w..(n + 1) * kv_w];
    v.push(compare("v (cache)", v_stored, v_dev, &zeros(kv_w), kv_w));
    // Attention of the row over the stored keys and values of positions 0..=n.
    let (want, bound) = attend(q_rot_dev, k_cache, v_cache, n + 1, heads, kvh, hd);
    v.push(compare("att", att_dev, &want, &bound, q_w));
    let (want, bound) = product(att_dev, &layer("self_attn.o_proj")?, 1, h, q_w);
    v.push(compare("o", o_dev, &want, &bound, h));
    let want: Vec<f64> = hn_dev.iter().zip(o_dev).map(|(a, b)| a + b).collect();
    let bound: Vec<f64> = want.iter().map(|x| ulp(*x)).collect();
    v.push(compare("x", x_dev, &want, &bound, h));
    let want = rms_norm_bf16(x_dev, &layer("post_attention_layernorm")?, eps);
    v.push(compare("n", n_dev, &want, &norm_bounds(&want), h));
    let (g_dev, u_dev) = split(gu_dev, inter);
    for (name, got, wname) in [
        ("gate", &g_dev, "mlp.gate_proj"),
        ("up", &u_dev, "mlp.up_proj"),
    ] {
        let (want, bound) = product(n_dev, &layer(wname)?, 1, inter, h);
        v.push(compare(name, got, &want, &bound, inter));
    }
    let want: Vec<f64> = g_dev
        .iter()
        .zip(&u_dev)
        .map(|(g, u)| bf16(g / (1.0 + (-g).exp())) * u)
        .collect();
    let bound: Vec<f64> = want.iter().map(|x| 2.0 * ulp(*x)).collect();
    v.push(compare("act", act_dev, &want, &bound, inter));
    let (want, bound) = product(act_dev, &layer("mlp.down_proj")?, 1, h, inter);
    v.push(compare("down", down_dev, &want, &bound, h));
    let want: Vec<f64> = x_dev.iter().zip(down_dev).map(|(a, b)| a + b).collect();
    let bound: Vec<f64> = want.iter().map(|x| ulp(*x)).collect();
    v.push(compare("out", out_dev, &want, &bound, h));
    let normed = rms_norm(out_dev, &w("norm.weight")?, eps);
    let head_w = w("lm_head.weight")?;
    let mut head_v = Verdict {
        name: "logits",
        over: 0,
        worst: 0.0,
        row: 0,
        channel: 0,
    };
    for c in 0..vocab {
        let row = &head_w[c * h..(c + 1) * h];
        let want: f64 = row.iter().zip(&normed).map(|(a, b)| a * b).sum();
        let sum_abs: f64 = row.iter().zip(&normed).map(|(a, b)| (a * b).abs()).sum();
        let bound = dot_mma_output(want, h, sum_abs) + sum_abs * 2f64.powi(-9);
        let d = (logits_dev[c] - want).abs();
        head_v.over += usize::from(d > bound);
        if d / bound > head_v.worst {
            (head_v.worst, head_v.channel) = (d / bound, c);
        }
    }
    v.push(head_v);
    Ok(v)
}

/// One query row's grouped-query attention over `ctx` stored positions (`[pos][kv heads ·
/// head_dim]` keys and values), with [`attention`]'s bounds.
fn attend(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    ctx: usize,
    heads: usize,
    kvh: usize,
    hd: usize,
) -> (Vec<f64>, Vec<f64>) {
    let kw = kvh * hd;
    let scale = 1.0 / (hd as f64).sqrt();
    let (mut out, mut bound) = (vec![0.0; heads * hd], vec![0.0; heads * hd]);
    for hh in 0..heads {
        let g = hh / (heads / kvh);
        let qv = &q[hh * hd..(hh + 1) * hd];
        let s: Vec<f64> = (0..ctx)
            .map(|t| {
                qv.iter()
                    .zip(&k[t * kw + g * hd..t * kw + (g + 1) * hd])
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
                    * scale
            })
            .collect();
        let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
        let z: f64 = e.iter().sum();
        for d in 0..hd {
            let (mut want, mut mag) = (0.0, 0.0);
            for t in 0..ctx {
                let pv = e[t] / z * v[t * kw + g * hd + d];
                want += pv;
                mag += pv.abs();
            }
            out[hh * hd + d] = want;
            bound[hh * hd + d] = mag * 2f64.powi(-7) + ulp(want);
        }
    }
    (out, bound)
}
