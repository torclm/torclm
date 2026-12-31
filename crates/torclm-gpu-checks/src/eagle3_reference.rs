//! `eagle3_draft_matches_cpu_reference` (0.7.0 V11, rebuilt in its fix round 1): one catch-up
//! pass of the draft head over a short prompt, compared stage by stage with a float64 reference
//! on the host. Each reference stage is fed the device's BF16 output of the stage before it, so
//! each bound covers that stage alone:
//!
//! - products (`fc`, q/k/v, `o`, gate/up, `down`): `dot_mma_output(want, k, sum_abs)`, the
//!   FP32-accumulated product rounded to BF16 (a serial truncating depth `k`, which covers the
//!   GEMV's and the tensor-core kernel's orders alike);
//! - norms: the kernel's own two roundings (`round(round(x · rsqrt) · w)`, `kernels::rmsnorm`)
//!   in the reference, then one BF16 ulp of `|want|` (the FP32 inverse may move the inner
//!   rounding by one step) plus 2^-20 relative;
//! - RoPE: zero, from the engine's own BF16 table with the kernel's three roundings (its module
//!   documents it bit-exact against float64);
//! - attention: 2^-7 of `Σ p·|v|` (P rounded to BF16, 2^-9 relative, doubled for FP32's exp and
//!   sum) plus one ulp of `|want|`;
//! - residual adds and SwiGLU: one (adds) or two (SwiGLU, two roundings) ulps of `|want|`.
//!
//! Each stage prints its worst element's ratio to its bound and its channel. The draft id is
//! then checked from a float64 forward that rounds nowhere (`out_ref`, from the aux rows and the
//! embeddings only): it must be the device's wherever the reference's two best draft logits are
//! more than [`MARGIN`] apart. The end-to-end drift of `out` is printed with its channel, for
//! information. The keys the pass stored in the draft cache are RoPE of its keys, bit for bit,
//! and the values its values (0.8.0 W5: K after RoPE, the V11 review's informative item).
//!
//! Then one chained pass after it (0.8.0 W5), eager and graphed: one row at the next position
//! with the catch-up's draft, its input the frontier slot, compared stage by stage the same way
//! (its attention over the catch-up's stored keys and values), and the graphed pass's every
//! buffer, logits and stored key and value equal to the eager pass's, bit for bit.

use torclm_engine::spec::{DraftPass, DraftSource};
use torclm_engine::{Session, Step};
use torclm_gpu::Gpu;
use torclm_kernels::Bf16;
use torclm_model::draft::Stage;
use torclm_model::{RequestId, Row, RowKind, StepBatch};
use torclm_reference::compare::bounds::dot_mma_output;

use crate::eagle3::{CPU_REF, argmax, batch, text};

mod chained;

use chained::chained;

/// Prompt rows of the reference.
const REF_ROWS: usize = 24;
/// The reference's top-2 draft-logit gap above which the device's draft must be its argmax:
/// the end-to-end drift of a BF16 layer moves logits by far less than one unit.
const MARGIN: f64 = 1.0;

/// One BF16 ulp at `x` (8 significant bits).
fn ulp(x: f64) -> f64 {
    if x == 0.0 {
        f64::MIN_POSITIVE
    } else {
        2f64.powi(x.abs().log2().floor() as i32 - 7)
    }
}

/// `x` rounded to BF16 (through FP32, as the kernels round).
fn bf16(x: f64) -> f64 {
    f64::from(Bf16::from_f32(x as f32).to_f32())
}

/// One stage's comparison: elements past their bound, the worst ratio and its row and channel.
struct Verdict {
    name: &'static str,
    over: usize,
    worst: f64,
    row: usize,
    channel: usize,
}

fn compare(name: &'static str, got: &[f64], want: &[f64], bound: &[f64], width: usize) -> Verdict {
    let mut v = Verdict {
        name,
        over: 0,
        worst: 0.0,
        row: 0,
        channel: 0,
    };
    for (i, ((g, w), b)) in got.iter().zip(want).zip(bound).enumerate() {
        let d = (g - w).abs();
        if d > *b {
            v.over += 1;
        }
        let r = if *b > 0.0 {
            d / b
        } else if d > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        if r > v.worst {
            (v.worst, v.row, v.channel) = (r, i / width, i % width);
        }
    }
    v
}

/// A product stage: `x . wᵀ` with its `dot_mma_output` bounds.
fn product(x: &[f64], w: &[f64], rows: usize, n: usize, k: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut y, mut b) = (vec![0.0; rows * n], vec![0.0; rows * n]);
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        for c in 0..n {
            let wr = &w[c * k..(c + 1) * k];
            let (mut want, mut sum_abs) = (0.0, 0.0);
            for (a, q) in xr.iter().zip(wr) {
                want += a * q;
                sum_abs += (a * q).abs();
            }
            y[r * n + c] = want;
            b[r * n + c] = dot_mma_output(want, k, sum_abs);
        }
    }
    (y, b)
}

/// RMSNorm as the kernel rounds it: the normalized value to BF16, then its product with the
/// weight to BF16.
fn rms_norm_bf16(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let width = w.len();
    x.chunks(width)
        .flat_map(|row| {
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f64>() / width as f64 + eps).sqrt();
            row.iter()
                .zip(w)
                .map(move |(v, g)| bf16(bf16(v * inv) * g))
                .collect::<Vec<_>>()
        })
        .collect()
}

fn norm_bounds(want: &[f64]) -> Vec<f64> {
    want.iter()
        .map(|w| ulp(*w) + w.abs() * 2f64.powi(-20))
        .collect()
}

/// Rows `[a | b]` split from interleaved `[rows][2 width]`.
fn split(x: &[f64], width: usize) -> (Vec<f64>, Vec<f64>) {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for row in x.chunks(2 * width) {
        a.extend_from_slice(&row[..width]);
        b.extend_from_slice(&row[width..]);
    }
    (a, b)
}

/// RoPE as the kernel does it: the engine's BF16 table, each product rounded, the sum rounded.
fn rope_bf16(x: &[f64], heads: usize, hd: usize, rows: usize, table: &[Bf16]) -> Vec<f64> {
    let mut out = x.to_vec();
    for p in 0..rows {
        let t = &table[p * hd..(p + 1) * hd];
        for h in 0..heads {
            let at = p * heads * hd + h * hd;
            for i in 0..hd / 2 {
                let (c, s) = (f64::from(t[i].to_f32()), f64::from(t[hd / 2 + i].to_f32()));
                let (a, b) = (x[at + i], x[at + i + hd / 2]);
                out[at + i] = bf16(bf16(a * c) + bf16(-b * s));
                out[at + i + hd / 2] = bf16(bf16(b * c) + bf16(a * s));
            }
        }
    }
    out
}

/// Causal grouped-query attention over `rows` positions of one request, and its bounds.
#[allow(clippy::too_many_arguments)]
fn attention(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    rows: usize,
    heads: usize,
    kvh: usize,
    hd: usize,
) -> (Vec<f64>, Vec<f64>) {
    let (qw, kw) = (heads * hd, kvh * hd);
    let scale = 1.0 / (hd as f64).sqrt();
    let (mut out, mut bound) = (vec![0.0; rows * qw], vec![0.0; rows * qw]);
    for p in 0..rows {
        for h in 0..heads {
            let g = h / (heads / kvh);
            let qv = &q[p * qw + h * hd..p * qw + (h + 1) * hd];
            let s: Vec<f64> = (0..=p)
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
                for t in 0..=p {
                    let pv = e[t] / z * v[t * kw + g * hd + d];
                    want += pv;
                    mag += pv.abs();
                }
                out[p * qw + h * hd + d] = want;
                bound[p * qw + h * hd + d] = mag * 2f64.powi(-7) + ulp(want);
            }
        }
    }
    (out, bound)
}

/// Row-major `[rows][k]` times the transposed `[n][k]` weight, in `f64`.
fn matmul(x: &[f64], w: &[f64], rows: usize, n: usize, k: usize) -> Vec<f64> {
    let mut y = vec![0.0; rows * n];
    for r in 0..rows {
        let xr = &x[r * k..(r + 1) * k];
        for c in 0..n {
            y[r * n + c] = xr
                .iter()
                .zip(&w[c * k..(c + 1) * k])
                .map(|(a, b)| a * b)
                .sum();
        }
    }
    y
}

fn rms_norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let width = w.len();
    x.chunks(width)
        .flat_map(|row| {
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f64>() / width as f64 + eps).sqrt();
            row.iter()
                .zip(w)
                .map(move |(v, g)| v * inv * g)
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Rotate-half RoPE of `heads` heads of `hd` at `position`, base `theta`, in place.
fn rope(x: &mut [f64], heads: usize, hd: usize, position: usize, theta: f64) {
    for h in 0..heads {
        let v = &mut x[h * hd..(h + 1) * hd];
        for i in 0..hd / 2 {
            let f = position as f64 / theta.powf(2.0 * i as f64 / hd as f64);
            let (s, c) = f.sin_cos();
            let (a, b) = (v[i], v[i + hd / 2]);
            v[i] = a * c - b * s;
            v[i + hd / 2] = b * c + a * s;
        }
    }
}

/// What the catch-up pass left for the chained pass's check: its pass (run again to restore the
/// frontier), its rows, its draft and the device's pre-norm output of its last row.
struct CatchUpOut {
    pass: DraftPass,
    n: usize,
    draft: Option<u32>,
    last_out: Vec<f64>,
}

/// The check on `session` (a drafter open, its embedding shared): the catch-up pass, then one
/// chained pass after it, eager and graphed (0.8.0 W5).
pub fn check(gpu: &Gpu, session: &mut Session<'_>, prompt: &[u32]) -> Result<(), String> {
    let (mut failures, c) = catch_up(gpu, session, prompt)?;
    match c.draft {
        Some(d) => failures.extend(chained(gpu, session, &c, d)?),
        None => failures.push("the catch-up draft is not finite".to_string()),
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

/// The catch-up pass's check: its failures and what the chained pass needs.
fn catch_up(
    gpu: &Gpu,
    session: &mut Session<'_>,
    prompt: &[u32],
) -> Result<(Vec<String>, CatchUpOut), String> {
    let prompt = &prompt[..prompt.len().min(REF_ROWS)];
    let n = prompt.len();
    let next = argmax(
        &session
            .step(&batch(prompt, 0, RowKind::Prompt)?)
            .map_err(text)?[0],
    );
    let aux = session.aux_to_host(n).map_err(text)?.ok_or("no aux rows")?;
    let mut tokens: Vec<u32> = prompt[1..].to_vec();
    tokens.push(next);
    let rows: Vec<Row> = (0..n)
        .map(|p| Row {
            request: RequestId(1),
            position: p as u32,
            token: tokens[p],
            kind: RowKind::Prompt,
        })
        .collect();
    let pass = DraftPass {
        batch: StepBatch::new(rows, Vec::new()).map_err(text)?,
        source: DraftSource::Aux((0..n as u32).collect()),
        outs: vec![(n - 1, 0)],
    };
    let draft = session.draft(&pass).map_err(text)?[0];
    let emb = session
        .shared_embedding_rows(&tokens)
        .map_err(text)?
        .ok_or("the embedding is not shared")?;
    let head = session.draft_head_ref().ok_or("no drafter")?;
    let l = head.layout().clone();
    let w = |name: &str| -> Result<Vec<f64>, String> {
        head.weight_to_host(gpu, name)
            .map_err(text)?
            .ok_or_else(|| format!("no `{name}`"))
    };
    let layer = |n: &str| w(&format!("layers.0.{n}.weight"));
    let (h, hd, heads, kvh) = (l.fc[0] as usize, l.head_dim, l.heads, l.kv_heads);
    let (q_w, kv_w, inter, vocab) = (
        heads * hd,
        kvh * hd,
        l.mlp[0][0] as usize,
        l.head[0] as usize,
    );
    let eps = l.rms_norm_eps;
    // fc over [a2 | a18 | a33] row by row (the planes are `[plane][row][hidden]`).
    let mut a = Vec::with_capacity(n * 3 * h);
    for r in 0..n {
        for j in 0..3 {
            a.extend_from_slice(&aux[(j * n + r) * h..(j * n + r + 1) * h]);
        }
    }
    let hidden = matmul(&a, &w("fc.weight")?, n, h, 3 * h);
    let hn = rms_norm(&hidden, &layer("hidden_norm")?, eps);
    let en = rms_norm(&emb, &layer("input_layernorm")?, eps);
    let mut cat = Vec::with_capacity(n * 2 * h);
    for r in 0..n {
        cat.extend_from_slice(&en[r * h..(r + 1) * h]);
        cat.extend_from_slice(&hn[r * h..(r + 1) * h]);
    }
    let mut q = matmul(&cat, &layer("self_attn.q_proj")?, n, q_w, 2 * h);
    let mut k = matmul(&cat, &layer("self_attn.k_proj")?, n, kv_w, 2 * h);
    let v = matmul(&cat, &layer("self_attn.v_proj")?, n, kv_w, 2 * h);
    for p in 0..n {
        rope(&mut q[p * q_w..(p + 1) * q_w], heads, hd, p, l.rope_theta);
        rope(&mut k[p * kv_w..(p + 1) * kv_w], kvh, hd, p, l.rope_theta);
    }
    let scale = 1.0 / (hd as f64).sqrt();
    let mut att = vec![0.0; n * q_w];
    for p in 0..n {
        for hh in 0..heads {
            let g = hh / (heads / kvh);
            let qv = &q[p * q_w + hh * hd..p * q_w + (hh + 1) * hd];
            let s: Vec<f64> = (0..=p)
                .map(|t| {
                    let kv = &k[t * kv_w + g * hd..t * kv_w + (g + 1) * hd];
                    qv.iter().zip(kv).map(|(x, y)| x * y).sum::<f64>() * scale
                })
                .collect();
            let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
            let z: f64 = e.iter().sum();
            for d in 0..hd {
                att[p * q_w + hh * hd + d] = (0..=p)
                    .map(|t| e[t] / z * v[t * kv_w + g * hd + d])
                    .sum::<f64>();
            }
        }
    }
    let o = matmul(&att, &layer("self_attn.o_proj")?, n, h, q_w);
    let x: Vec<f64> = hn.iter().zip(&o).map(|(a, b)| a + b).collect();
    let n2 = rms_norm(&x, &layer("post_attention_layernorm")?, eps);
    let gate = matmul(&n2, &layer("mlp.gate_proj")?, n, inter, h);
    let up = matmul(&n2, &layer("mlp.up_proj")?, n, inter, h);
    let act: Vec<f64> = gate
        .iter()
        .zip(&up)
        .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
        .collect();
    let down = matmul(&act, &layer("mlp.down_proj")?, n, h, inter);
    let out_ref: Vec<f64> = x.iter().zip(&down).map(|(a, b)| a + b).collect();
    // Stage by stage, each reference stage fed the device's BF16 output of the stage before.
    let st = |stage: Stage| head.stage_to_host(gpu, stage, n).map_err(text);
    let mut v: Vec<Verdict> = Vec::new();
    let (h_dev, cat_dev) = (st(Stage::H)?, st(Stage::Cat)?);
    let (want, bound) = product(&a, &w("fc.weight")?, n, h, 3 * h);
    v.push(compare("h (fc)", &h_dev, &want, &bound, h));
    let (en_dev, hn_dev) = split(&cat_dev, h);
    let want = rms_norm_bf16(&h_dev, &layer("hidden_norm")?, eps);
    v.push(compare("hn", &hn_dev, &want, &norm_bounds(&want), h));
    let want = rms_norm_bf16(&emb, &layer("input_layernorm")?, eps);
    v.push(compare("en", &en_dev, &want, &norm_bounds(&want), h));
    let (q_dev, k_dev, v_dev) = (st(Stage::Q)?, st(Stage::K)?, st(Stage::V)?);
    for (name, got, wname, width) in [
        ("q", &q_dev, "self_attn.q_proj", q_w),
        ("k", &k_dev, "self_attn.k_proj", kv_w),
        ("v", &v_dev, "self_attn.v_proj", kv_w),
    ] {
        let (want, bound) = product(&cat_dev, &layer(wname)?, n, width, 2 * h);
        v.push(compare(name, got, &want, &bound, width));
    }
    let table = torclm_model::rope::rope_table(l.rope_theta, hd, None, n);
    let q_rot_dev = st(Stage::QRot)?;
    let want = rope_bf16(&q_dev, heads, hd, n, &table);
    v.push(compare(
        "q rope",
        &q_rot_dev,
        &want,
        &vec![0.0; want.len()],
        q_w,
    ));
    let k_rot = rope_bf16(&k_dev, kvh, hd, n, &table);
    let att_dev = st(Stage::Att)?;
    let (want, bound) = attention(&q_rot_dev, &k_rot, &v_dev, n, heads, kvh, hd);
    v.push(compare("att", &att_dev, &want, &bound, q_w));
    let o_dev = st(Stage::O)?;
    let (want, bound) = product(&att_dev, &layer("self_attn.o_proj")?, n, h, q_w);
    v.push(compare("o", &o_dev, &want, &bound, h));
    let x_dev = st(Stage::X)?;
    let want: Vec<f64> = hn_dev.iter().zip(&o_dev).map(|(a, b)| a + b).collect();
    let bound: Vec<f64> = want.iter().map(|w| ulp(*w)).collect();
    v.push(compare("x", &x_dev, &want, &bound, h));
    let n_dev = st(Stage::N)?;
    let want = rms_norm_bf16(&x_dev, &layer("post_attention_layernorm")?, eps);
    v.push(compare("n", &n_dev, &want, &norm_bounds(&want), h));
    let gu_dev = st(Stage::GateUp)?;
    let (g_dev, u_dev) = split(&gu_dev, inter);
    for (name, got, wname) in [
        ("gate", &g_dev, "mlp.gate_proj"),
        ("up", &u_dev, "mlp.up_proj"),
    ] {
        let (want, bound) = product(&n_dev, &layer(wname)?, n, inter, h);
        v.push(compare(name, got, &want, &bound, inter));
    }
    let act_dev = st(Stage::Act)?;
    let want: Vec<f64> = g_dev
        .iter()
        .zip(&u_dev)
        .map(|(g, u)| bf16(g / (1.0 + (-g).exp())) * u)
        .collect();
    let bound: Vec<f64> = want.iter().map(|w| 2.0 * ulp(*w)).collect();
    v.push(compare("act", &act_dev, &want, &bound, inter));
    let down_dev = st(Stage::Down)?;
    let (want, bound) = product(&act_dev, &layer("mlp.down_proj")?, n, h, inter);
    v.push(compare("down", &down_dev, &want, &bound, h));
    let out_gpu = st(Stage::Out)?;
    let want: Vec<f64> = x_dev.iter().zip(&down_dev).map(|(a, b)| a + b).collect();
    let bound: Vec<f64> = want.iter().map(|w| ulp(*w)).collect();
    v.push(compare("out", &out_gpu, &want, &bound, h));
    // K after RoPE (0.8.0 W5, the V11 review's informative item): the keys the kernel stored
    // in the draft cache are RoPE of the device's keys, bit for bit (RoPE's bound is zero), and
    // the values are the device's values.
    let (k_cache, v_cache) = head.kv_prefix_to_host(gpu, n).map_err(text)?;
    v.push(compare(
        "k after rope (cache)",
        &k_cache,
        &k_rot,
        &vec![0.0; k_rot.len()],
        kv_w,
    ));
    v.push(compare(
        "v (cache)",
        &v_cache,
        &v_dev,
        &vec![0.0; v_dev.len()],
        kv_w,
    ));
    // The head on the device's own last row: one product, bounded (the normed row is BF16 on
    // the device: each value within half an ulp, 2^-9 relative).
    let normed = rms_norm(&out_gpu[(n - 1) * h..n * h], &w("norm.weight")?, eps);
    let head_w = w("lm_head.weight")?;
    let logits_gpu = head.logits_to_host(gpu, 1).map_err(text)?;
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
        let d = (logits_gpu[c] - want).abs();
        head_v.over += usize::from(d > bound);
        if d / bound > head_v.worst {
            (head_v.worst, head_v.channel) = (d / bound, c);
        }
    }
    v.push(head_v);
    // The draft id from the float64 forward that rounds nowhere.
    let normed = rms_norm(&out_ref[(n - 1) * h..n * h], &w("norm.weight")?, eps);
    let mut best = (0usize, f64::NEG_INFINITY);
    let mut second = f64::NEG_INFINITY;
    for c in 0..vocab {
        let want: f64 = head_w[c * h..(c + 1) * h]
            .iter()
            .zip(&normed)
            .map(|(a, b)| a * b)
            .sum();
        if want > best.1 {
            second = best.1;
            best = (c, want);
        } else if want > second {
            second = want;
        }
    }
    let want_id = u32::try_from(best.0 as i64 + head.d2t()[best.0]).map_err(text)?;
    let margin = best.1 - second;
    // The end-to-end drift of `out` (no bound): its worst element and channel, for the record.
    let (mut drift, mut drift_at) = (0.0f64, (0, 0));
    for (i, (g, r)) in out_gpu.iter().zip(&out_ref).enumerate() {
        let row = &out_ref[(i / h) * h..(i / h + 1) * h];
        let rms = (row.iter().map(|x| x * x).sum::<f64>() / h as f64).sqrt();
        if (g - r).abs() / rms > drift {
            (drift, drift_at) = ((g - r).abs() / rms, (i / h, i % h));
        }
    }
    let at = drift_at.0 * h + drift_at.1;
    let row_rms = (out_ref[drift_at.0 * h..(drift_at.0 + 1) * h]
        .iter()
        .map(|x| x * x)
        .sum::<f64>()
        / h as f64)
        .sqrt();
    for s in &v {
        println!(
            "INFO {CPU_REF}: stage {}: {} past the bound; worst {:.3} of its bound at row {} channel {}",
            s.name, s.over, s.worst, s.row, s.channel
        );
    }
    println!(
        "INFO {CPU_REF}: {n} rows; end-to-end out drift {drift:.4} of the row's RMS at row {} channel {} (reference value {:.2}, row RMS {row_rms:.4}); draft {draft:?}, float64 reference {want_id} (margin {margin:.4})",
        drift_at.0, drift_at.1, out_ref[at]
    );
    let mut failures: Vec<String> = v
        .iter()
        .filter(|s| s.over > 0)
        .map(|s| {
            format!(
                "stage {}: {} past the bound (worst {:.3} at channel {})",
                s.name, s.over, s.worst, s.channel
            )
        })
        .collect();
    if margin > MARGIN && draft != Some(want_id) {
        failures.push(format!(
            "draft {draft:?}, float64 reference {want_id} (margin {margin:.3})"
        ));
    }
    let last_out = out_gpu[(n - 1) * h..n * h].to_vec();
    Ok((
        failures,
        CatchUpOut {
            pass,
            n,
            draft,
            last_out,
        },
    ))
}
