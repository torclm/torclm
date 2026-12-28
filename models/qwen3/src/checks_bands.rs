//! The scale bands of the fused weights on a real per-tensor FP8 checkpoint (`nvidia/Qwen3-8B-FP8`,
//! review focus 1 of M4b): q/k/v and gate/up are stacked, and the ModelOpt layout gives each
//! member its own FP32 scalar, so each fused grid is made of bands. A row read with its
//! neighbour's scale gives fluent, wrong text, which no oracle prompt is sure to show.
//!
//! [`fused_bands_match`] loads the checkpoint and binds the forward pass as `serve` does, then:
//!
//! - **bands:** downloads every layer's four grids from the forward pass and compares each cell,
//!   bit for bit, with the scalar its row belongs to, read straight from the scale tensor's four
//!   bytes (not through the grid builder): q's, k's and v's bands of the q/k/v grid, gate's and
//!   up's of the gate/up grid, and the one scalar of `o_proj` and of `down_proj`;
//! - **products:** layer 0's fused q/k/v product (and gate/up), with the forward pass's own
//!   region and grid, against the separate products of each member with a grid built from its
//!   own scale tensor, for 1, 4 and 64 rows (the kernels' default route: `gemv_tc_fp8` for 1 and
//!   4 on the tc route, else `gemv_fp8_reference` and `gemv_fp8_rows`; `gemm_mma_fp8` for 64): every
//!   output equal bit for bit at the same split-k, the band edges (columns 4095/4096, 5119/5120
//!   and 6143; 12287/12288) printed. `gemv_tc_fp8` splits `k` by the weight's row count
//!   (`gemv_tc::splits`: 2 for the 6,144 rows of q/k/v, 4 for q's 4,096 and k's and v's 1,024),
//!   so its sums of q/k/v and of q alone are ordered differently and may round apart by one
//!   step; on that kernel each member runs at the fused weight's split count
//!   (`GemvTc::fp8_at_splits`), which leaves only the bands to tell the two sides apart;
//! - **planted:** the fused q/k/v product with q's scalar over the whole grid must differ from
//!   the separate products in k's band.

use std::path::Path;

use cuda_core::DeviceBuffer;
use torclm_gpu::{
    Arena, DEFAULT_HOST_RESERVE_BYTES, Gpu, MemoryRequest, mem_available_bytes, plan,
};
use torclm_kernels::Bf16;
use torclm_kernels::gemv_tc;
use torclm_kernels::registry::{Kernels, Projection};
use torclm_model::blocks::{
    A8Scratch, LinearFormat, LinearLaunch, LinearWeight, linear, linear_launch,
};
use torclm_model::fp8::{grid_cells, scale_grid};
use torclm_model::{Checkpoint, Dtype, Family, HfOverrides, WeightFormat, WeightMap, load};

use crate::checks::{Stream, text};
use crate::forward::Qwen3Forward;
use crate::weights::scale_name;
use crate::{LayerTensors, Qwen3, Qwen3Config, fused_names};

/// Row counts of the product comparison: one per FP8 kernel of the default route.
const ROWS: [usize; 3] = [1, 4, 64];

/// The checks above on the checkpoint in `model_dir`; `Ok(None)` when it is not a per-tensor FP8
/// checkpoint (nothing to check), `Ok(Some(summary))` when every comparison holds.
pub fn fused_bands_match(gpu: &Gpu, model_dir: &Path) -> Result<Option<String>, String> {
    let json = torclm_model::read_config(model_dir).map_err(text)?;
    let c = Qwen3Config::parse_with(&json, &HfOverrides::default()).map_err(text)?;
    if c.weight_format != WeightFormat::Fp8PerTensor {
        return Ok(None);
    }
    let family = Qwen3::new(c.clone());
    let ckpt = family
        .loadable(&Checkpoint::open(model_dir).map_err(text)?)
        .map_err(text)?;
    let request = MemoryRequest {
        weights: family.planned_weight_bytes(&ckpt),
        state: 0,
        workspace: 1 << 30,
        graphs: 0,
    };
    let available = mem_available_bytes().map_err(text)?;
    plan(available, DEFAULT_HOST_RESERVE_BYTES, request).map_err(text)?;
    let mut arena = Arena::new(gpu, ckpt.device_bytes()).map_err(text)?;
    let (weights, _) = load(&ckpt, gpu, &mut arena).map_err(text)?;
    let forward = Qwen3Forward::bind(&c, gpu, &weights).map_err(text)?;
    let kernels = Kernels::load(gpu.context()).map_err(text)?;

    let distinct = bands_hold_their_scalars(gpu, &c, &ckpt, &forward)?;
    let mut lines = vec![format!(
        "{} layers' grids hold their members' scalars, bit for bit (q, k, v three different \
         scalars in {distinct})",
        c.num_hidden_layers
    )];
    let fused = Fused {
        gpu,
        kernels: &kernels,
        arena: &arena,
        weights: &weights,
        ckpt: &ckpt,
        forward: &forward,
    };
    for rows in ROWS {
        let route = linear_launch(
            rows,
            (c.hidden_size, c.hidden_size),
            kernels.linear_route,
            LinearFormat::Fp8,
            false,
        )
        .kernel_name();
        let (qkv, qkv_splits) = fused.equals_members(&c, rows, FusedProduct::Qkv)?;
        let (gate_up, gate_up_splits) = fused.equals_members(&c, rows, FusedProduct::GateUp)?;
        let splits = match (qkv_splits, gate_up_splits) {
            (Some(a), Some(b)) => format!(", members at the fused {a} and {b} splits"),
            _ => String::new(),
        };
        lines.push(format!(
            "{rows} rows ({route}{splits}): equal; row 0 at the band edges, q/k/v {qkv}; \
             gate/up {gate_up}"
        ));
    }
    lines.push(fused.planted_one_band(&c)?);
    for line in &lines {
        println!("INFO fp8 fused bands: {line}");
    }
    Ok(Some(lines.join("; ")))
}

/// The FP32 scalar of the projection `weight` (`….weight`), from its scale tensor's own bytes.
fn scalar(ckpt: &Checkpoint, weight: &str) -> Result<f32, String> {
    let name = scale_name(weight, WeightFormat::Fp8PerTensor).ok_or("no scale name")?;
    let info = ckpt.tensors.get(&name).ok_or(format!("no `{name}`"))?;
    let bytes = info.read_bytes().map_err(text)?;
    match <[u8; 4]>::try_from(bytes.as_slice()) {
        Ok(word) if info.dtype == Dtype::F32 && info.shape.is_empty() => {
            Ok(f32::from_le_bytes(word))
        }
        _ => Err(format!("`{name}` is not one FP32 scalar")),
    }
}

/// Every layer's four grids downloaded from `forward` and compared with the members' scalars,
/// band by band; returns the number of layers whose q, k and v scalars all differ.
fn bands_hold_their_scalars(
    gpu: &Gpu,
    c: &Qwen3Config,
    ckpt: &Checkpoint,
    forward: &Qwen3Forward,
) -> Result<usize, String> {
    let grids = forward.grids().ok_or("the forward pass has no FP8 grids")?;
    let shapes = LayerTensors::shapes(c);
    let cells = |shape: &[u64]| grid_cells(shape[0] as usize, shape[1] as usize);
    let host = |buffer: &DeviceBuffer<f32>| -> Result<Vec<f32>, String> {
        let values = buffer.to_host_vec(gpu.stream()).map_err(text)?;
        gpu.stream().synchronize().map_err(text)?;
        Ok(values)
    };
    let mut distinct = 0;
    for (layer, g) in grids.iter().enumerate() {
        let n = LayerTensors::names(layer);
        let s = |w: &String| scalar(ckpt, w);
        let (q, k, v) = (s(&n.q_proj)?, s(&n.k_proj)?, s(&n.v_proj)?);
        distinct += usize::from(q != k && k != v && q != v);
        let (qkv, gate_up) = fused_names(layer);
        let expected = [
            (
                qkv,
                &g.qkv,
                vec![
                    (q, cells(&shapes.q_proj)),
                    (k, cells(&shapes.k_proj)),
                    (v, cells(&shapes.v_proj)),
                ],
            ),
            (
                n.o_proj.clone(),
                &g.o,
                vec![(s(&n.o_proj)?, cells(&shapes.o_proj))],
            ),
            (
                gate_up,
                &g.gate_up,
                vec![
                    (s(&n.gate_proj)?, cells(&shapes.gate_proj)),
                    (s(&n.up_proj)?, cells(&shapes.up_proj)),
                ],
            ),
            (
                n.down_proj.clone(),
                &g.down,
                vec![(s(&n.down_proj)?, cells(&shapes.down_proj))],
            ),
        ];
        for (name, buffer, bands) in expected {
            let got = host(buffer)?;
            let want: Vec<f32> = bands
                .iter()
                .flat_map(|&(value, count)| std::iter::repeat_n(value, count))
                .collect();
            if got.len() != want.len() {
                return Err(format!(
                    "`{name}`: a grid of {} cells, {} expected",
                    got.len(),
                    want.len()
                ));
            }
            if let Some(cell) = (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits()) {
                return Err(format!(
                    "`{name}`, cell {cell}: the forward pass's grid holds {}, its band's scalar is {}",
                    got[cell], want[cell]
                ));
            }
        }
    }
    Ok(distinct)
}

/// A fused product of layer 0: q/k/v or gate/up.
#[derive(Clone, Copy)]
enum FusedProduct {
    Qkv,
    GateUp,
}

/// What the product comparisons read: the loaded weights and the bound forward pass.
struct Fused<'a> {
    gpu: &'a Gpu,
    kernels: &'a Kernels,
    arena: &'a Arena,
    weights: &'a WeightMap,
    ckpt: &'a Checkpoint,
    forward: &'a Qwen3Forward,
}

impl Fused<'_> {
    /// `rows` rows of BF16 inputs of width `k`, made from `seed`, uploaded.
    fn input(&self, rows: usize, k: usize, seed: u64) -> Result<DeviceBuffer<Bf16>, String> {
        let mut stream = Stream(seed);
        let x: Vec<Bf16> = (0..rows * k)
            .map(|_| Bf16::from_f32(stream.next(1.0) as f32))
            .collect();
        torclm_gpu::alloc::from_host(self.gpu.stream(), &x).map_err(text)
    }

    /// The split count a member of the fused `[fused_n][k]` weight runs at for `rows` rows: the
    /// fused weight's (`gemv_tc::splits`) when both go to `gemv_tc_fp8` under the default route,
    /// else `None` (the kernel's order does not depend on `n`, nothing to pin).
    fn member_splits(&self, rows: usize, fused_n: usize, k: usize) -> Option<usize> {
        let on_tc = |n| {
            linear_launch(
                rows,
                (n, k),
                self.kernels.linear_route,
                LinearFormat::Fp8,
                false,
            ) == LinearLaunch::GemvTcFp8
        };
        on_tc(fused_n).then(|| gemv_tc::splits(fused_n, k))
    }

    /// `x · wᵀ` for the FP8 region `region` (`[n][k]`) and the device grid `grid`, as host bits;
    /// through `linear` as the forward pass runs it, or on `gemv_tc_fp8` at `at_splits` blocks a
    /// tile when given (a fused weight's member in the fused weight's order).
    fn product(
        &self,
        x: &DeviceBuffer<Bf16>,
        region: &torclm_gpu::Region,
        grid: &DeviceBuffer<f32>,
        (rows, n, k): (usize, usize, usize),
        at_splits: Option<usize>,
    ) -> Result<Vec<u16>, String> {
        let w = self.arena.view_as::<u8>(self.gpu, region).map_err(text)?;
        let mut y = torclm_gpu::alloc::zeroed::<Bf16>(self.gpu.stream(), rows * n).map_err(text)?;
        if let Some(splits) = at_splits {
            if linear_launch(
                rows,
                (n, k),
                self.kernels.linear_route,
                LinearFormat::Fp8,
                false,
            ) != LinearLaunch::GemvTcFp8
            {
                return Err(format!(
                    "{rows} rows of a [{n}][{k}] member do not take gemv_tc_fp8, its fused \
                     weight does"
                ));
            }
            self.kernels
                .gemv_tc
                .fp8_at_splits(
                    self.gpu.stream(),
                    x,
                    (&w, grid),
                    (rows, n, k),
                    &mut y,
                    splits,
                )
                .map_err(text)?;
            let host = y.to_host_vec(self.gpu.stream()).map_err(text)?;
            self.gpu.stream().synchronize().map_err(text)?;
            return Ok(host.into_iter().map(Bf16::to_bits).collect());
        }
        let weight = LinearWeight::Fp8 {
            w: &w,
            scales: grid,
        };
        // BF16 activations (the kernels' default `gemm_a`): the scratch stays empty.
        let mut a8 = A8Scratch::empty(self.gpu).map_err(text)?;
        let p = Projection::Qkv;
        linear(
            self.gpu,
            self.kernels,
            x,
            weight,
            p,
            &mut a8,
            rows,
            n,
            k,
            &mut y,
        )
        .map_err(text)?;
        let host = y.to_host_vec(self.gpu.stream()).map_err(text)?;
        self.gpu.stream().synchronize().map_err(text)?;
        Ok(host.into_iter().map(Bf16::to_bits).collect())
    }

    /// The fused weight's region, its members' names and its forward-pass grid.
    fn parts(
        &self,
        which: FusedProduct,
    ) -> Result<(torclm_gpu::Region, Vec<String>, &DeviceBuffer<f32>), String> {
        let grids = self
            .forward
            .grids()
            .ok_or("the forward pass has no FP8 grids")?;
        let (n, (qkv, gate_up)) = (LayerTensors::names(0), fused_names(0));
        let (name, members, grid) = match which {
            FusedProduct::Qkv => (qkv, vec![n.q_proj, n.k_proj, n.v_proj], &grids[0].qkv),
            FusedProduct::GateUp => (gate_up, vec![n.gate_proj, n.up_proj], &grids[0].gate_up),
        };
        let region = *self
            .weights
            .fused
            .get(&name)
            .ok_or(format!("no fused `{name}`"))?;
        Ok((region, members, grid))
    }

    /// Each member's separate product (its own region, a grid built from its own scale tensor,
    /// at `at_splits` blocks a tile when given), side by side as the fused product lays them out.
    fn members_side_by_side(
        &self,
        x: &DeviceBuffer<Bf16>,
        members: &[String],
        (rows, k): (usize, usize),
        at_splits: Option<usize>,
    ) -> Result<(Vec<u16>, Vec<usize>), String> {
        let mut parts = Vec::new();
        for member in members {
            let (region, info) = self
                .weights
                .entries
                .get(member)
                .ok_or(format!("no `{member}`"))?;
            let n = info.shape[0] as usize;
            let scale = scale_name(member, WeightFormat::Fp8PerTensor).ok_or("no scale name")?;
            let scale = self
                .ckpt
                .tensors
                .get(&scale)
                .ok_or(format!("no `{scale}`"))?;
            let grid = scale_grid(
                scale,
                &scale.read_bytes().map_err(text)?,
                WeightFormat::Fp8PerTensor,
                n,
                k,
            )
            .map_err(text)?;
            let grid = torclm_gpu::alloc::from_host(self.gpu.stream(), &grid).map_err(text)?;
            parts.push((n, self.product(x, region, &grid, (rows, n, k), at_splits)?));
        }
        let widths: Vec<usize> = parts.iter().map(|(n, _)| *n).collect();
        let joined = (0..rows)
            .flat_map(|r| {
                parts
                    .iter()
                    .flat_map(move |(n, y)| y[r * n..(r + 1) * n].iter().copied())
            })
            .collect();
        Ok((joined, widths))
    }

    /// The fused product against its members', every output bit (at the fused split count on
    /// `gemv_tc_fp8`, returned); the band edges of row 0, as `column: value` for the last and
    /// first column of each band.
    fn equals_members(
        &self,
        c: &Qwen3Config,
        rows: usize,
        which: FusedProduct,
    ) -> Result<(String, Option<usize>), String> {
        let k = c.hidden_size;
        let (region, members, grid) = self.parts(which)?;
        let n = self.fused_rows(&members)?;
        let at_splits = self.member_splits(rows, n, k);
        let x = self.input(rows, k, 0x6261_6e64 + rows as u64)?;
        let (want, _) = self.members_side_by_side(&x, &members, (rows, k), at_splits)?;
        let got = self.product(&x, &region, grid, (rows, n, k), None)?;
        if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
            return Err(format!(
                "{rows} rows, fused `{}` row {}, column {}: {:#06x}, the separate product {:#06x}",
                members[0],
                i / n,
                i % n,
                got[i],
                want[i]
            ));
        }
        let mut edges = Vec::new();
        let mut at = 0;
        for width in self.widths(&members)? {
            if at > 0 {
                edges.push(at);
            }
            at += width;
            edges.push(at - 1);
        }
        let edges = edges
            .iter()
            .map(|&j| format!("{j}: {}", Bf16::from_bits(got[j]).to_f32()))
            .collect::<Vec<_>>()
            .join(", ");
        Ok((edges, at_splits))
    }

    /// The members' row counts, from the loaded weights.
    fn widths(&self, members: &[String]) -> Result<Vec<usize>, String> {
        members
            .iter()
            .map(|m| {
                let (_, info) = self.weights.entries.get(m).ok_or(format!("no `{m}`"))?;
                Ok(info.shape[0] as usize)
            })
            .collect()
    }

    /// The fused weight's row count: its members' summed.
    fn fused_rows(&self, members: &[String]) -> Result<usize, String> {
        Ok(self.widths(members)?.iter().sum())
    }

    /// Planted: the fused q/k/v product with q's scalar over the whole grid differs from the
    /// separate products in k's band (1 row, the members at the fused split count as in
    /// [`equals_members`](Self::equals_members)), or the comparison could not see a band.
    fn planted_one_band(&self, c: &Qwen3Config) -> Result<String, String> {
        let k = c.hidden_size;
        let (region, members, _) = self.parts(FusedProduct::Qkv)?;
        let n = self.fused_rows(&members)?;
        let x = self.input(1, k, 0x6261_6e64)?;
        let at_splits = self.member_splits(1, n, k);
        let (want, widths) = self.members_side_by_side(&x, &members, (1, k), at_splits)?;
        let q = scalar(self.ckpt, &members[0])?;
        let one_band = torclm_gpu::alloc::from_host(self.gpu.stream(), &vec![q; grid_cells(n, k)])
            .map_err(text)?;
        let got = self.product(&x, &region, &one_band, (1, n, k), None)?;
        let k_band = widths[0]..widths[0] + widths[1];
        match k_band.clone().find(|&j| got[j] != want[j]) {
            Some(j) => Ok(format!(
                "planted fault (q's scalar over the whole q/k/v grid) caught at column {j}; {} of \
                 k's {} columns differ",
                k_band.filter(|&j| got[j] != want[j]).count(),
                widths[1]
            )),
            None => {
                Err("the planted fault (q's scalar over the whole q/k/v grid) passed".to_string())
            }
        }
    }
}
