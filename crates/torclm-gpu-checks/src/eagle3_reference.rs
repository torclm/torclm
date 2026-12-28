//! `eagle3_draft_matches_cpu_reference` (0.7.0 V11): one catch-up pass of the draft head over
//! a short prompt against a float64 forward of the head on the host ([`crate::eagle3`]).

use torclm_engine::spec::{DraftPass, DraftSource};
use torclm_engine::{Session, Step};
use torclm_gpu::Gpu;
use torclm_model::{RequestId, Row, RowKind, StepBatch};
use torclm_reference::compare::bounds::dot_mma_output;

use crate::eagle3::{CPU_REF, argmax, batch, text};

/// Prompt rows of the reference.
const REF_ROWS: usize = 24;
/// The largest `|device − reference| / rms(reference row)` of the pass's pre-norm output: the
/// device rounds to BF16 (2^-8 relative) at each of the layer's twelve buffers and the RoPE
/// table is BF16, the reference rounds nowhere; 2^-4 is about sixteen such roundings, a bound
/// on the drift, not on a bug (a wrong plane, row or weight is off by the row's own size).
const OUT_BOUND: f64 = 1.0 / 16.0;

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

/// The largest `|got − want| / rms(want's row)` over rows of `width`.
fn worst(got: &[f64], want: &[f64], width: usize) -> f64 {
    got.chunks(width)
        .zip(want.chunks(width))
        .map(|(g, w)| {
            let rms = (w.iter().map(|x| x * x).sum::<f64>() / width as f64).sqrt();
            g.iter()
                .zip(w)
                .map(|(a, b)| (a - b).abs() / rms.max(f64::MIN_POSITIVE))
                .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max)
}

/// The check on `session` (a drafter open, its embedding shared).
pub fn check(gpu: &Gpu, session: &mut Session<'_>, prompt: &[u32]) -> Result<(), String> {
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
    let out_gpu = head.out_to_host(gpu, n).map_err(text)?;
    let drift = worst(&out_gpu, &out_ref, h);
    // The head from the device's own last row: one product, bounded.
    let last = &out_gpu[(n - 1) * h..n * h];
    let normed = rms_norm(last, &w("norm.weight")?, eps);
    let head_w = w("lm_head.weight")?;
    let logits_gpu = head.logits_to_host(gpu, 1).map_err(text)?;
    let mut over = 0;
    let mut best = (0usize, f64::NEG_INFINITY);
    let mut second = f64::NEG_INFINITY;
    let mut widest: f64 = 0.0;
    for c in 0..vocab {
        let row = &head_w[c * h..(c + 1) * h];
        let want: f64 = row.iter().zip(&normed).map(|(a, b)| a * b).sum();
        let sum_abs: f64 = row.iter().zip(&normed).map(|(a, b)| (a * b).abs()).sum();
        // The normed row is BF16 on the device: each value within half an ulp, 2^-9 relative.
        let bound = dot_mma_output(want, h, sum_abs) + sum_abs * 2f64.powi(-9);
        widest = widest.max(bound);
        if (logits_gpu[c] - want).abs() > bound {
            over += 1;
        }
        if want > best.1 {
            second = best.1;
            best = (c, want);
        } else if want > second {
            second = want;
        }
    }
    let want_id = u32::try_from(best.0 as i64 + head.d2t()[best.0]).map_err(text)?;
    println!(
        "INFO {CPU_REF}: {n} rows; pre-norm output drift {drift:.4} of a row's RMS (bound          {OUT_BOUND}); {over} of {vocab} logits past their bound (widest {widest:.4}); draft          {draft:?}, reference {want_id} (margin {:.4})",
        best.1 - second
    );
    let mut failures = Vec::new();
    if drift > OUT_BOUND {
        failures.push(format!("pre-norm output drift {drift:.4} > {OUT_BOUND}"));
    }
    if over > 0 {
        failures.push(format!("{over} draft logits past their bound"));
    }
    if best.1 - second > 2.0 * widest && draft != Some(want_id) {
        failures.push(format!("draft {draft:?}, reference {want_id}"));
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}
