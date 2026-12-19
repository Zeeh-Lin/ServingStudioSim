//! Logical work of the primary decode kernels, independent of profile-grid shapes.

use serde::Serialize;
use serde_json::{json, Value};

use crate::timing::kernels::{
    compressed_sparse_mla_decode as sparse, kv_compress_store as compress,
    DsaPagedMqaLogitsDecodeKernelConfig, DsaPersistentTopkDecodeKernelConfig,
    QnormRopeKvInsertKernelConfig,
};
use crate::timing::{DType, LeafDesc, SlotInput};

const BANDWIDTH_GBPS: f64 = 4307.0;
const BF16_TFLOPS: f64 = 694.0;
const FP8_TFLOPS: f64 = 1090.0;
const FIXED_US: f64 = 2.0;

#[derive(Default, Serialize)]
pub(super) struct Work {
    pub(super) flops: Option<f64>,
    pub(super) logical_bytes: Option<f64>,
    weight_bytes: Option<f64>,
    #[serde(skip)]
    extra_launches: u32,
    #[serde(skip)]
    tflops: Option<f64>,
}

impl Work {
    pub(super) fn estimate_us(&self) -> Option<f64> {
        let memory_us = self.logical_bytes? / (BANDWIDTH_GBPS * 1000.0);
        let compute_us = self
            .flops
            .zip(self.tflops)
            .map_or(0.0, |(flops, rate)| flops / (rate * 1_000_000.0));
        Some(compute_us.max(memory_us) + FIXED_US * (1.0 + f64::from(self.extra_launches)))
    }
}

fn gemm(m: u32, n: u32, k: u32, input: DType, output: DType) -> Work {
    let (m, n, k) = (f64::from(m), f64::from(n), f64::from(k));
    let b = f64::from(input.size_bytes());
    let weights = n * k * b;
    let tflops = match input {
        DType::Bf16 => Some(BF16_TFLOPS),
        DType::Fp8E4m3 => Some(FP8_TFLOPS),
        _ => None,
    };
    Work {
        flops: Some(2.0 * m * n * k),
        logical_bytes: Some(m * k * b + weights + m * n * f64::from(output.size_bytes())),
        weight_bytes: Some(weights),
        extra_launches: 0,
        tflops,
    }
}

/// Profile grids for ragged operators represent a synthetic shape. Determine
/// whether its physical inputs actually match, even when the coordinates do.
pub(super) fn describe_work(slot: &LeafDesc, input: &SlotInput, histories: &[u32]) -> (Work, bool) {
    match input {
        SlotInput::BatchedGemm(input) => {
            let cfg: crate::timing::kernels::BatchedGemmKernelConfig =
                serde_json::from_value(slot.kernel_config.clone())
                    .expect("grouped GEMM manifest config");
            let mut work = gemm(input.m, cfg.n.get(), cfg.k.get(), cfg.dtype, DType::Bf16);
            let groups = f64::from(cfg.num_batches.get());
            work.flops = work.flops.map(|v| v * groups);
            work.logical_bytes = work.logical_bytes.map(|v| v * groups);
            work.weight_bytes = work.weight_bytes.map(|v| v * groups);
            (work, true)
        }
        SlotInput::Gemm(input) => {
            let cfg: crate::timing::kernels::SingleGemmKernelConfig =
                serde_json::from_value(slot.kernel_config.clone()).expect("GEMM manifest config");
            let output = if cfg.dtype == DType::Fp8E4m3 {
                DType::Bf16
            } else {
                cfg.dtype
            };
            (
                gemm(input.m, cfg.n.get(), cfg.k.get(), cfg.dtype, output),
                true,
            )
        }
        SlotInput::GemmFp32Output(input) => {
            let cfg: crate::timing::kernels::GemmFp32OutputKernelConfig =
                serde_json::from_value(slot.kernel_config.clone())
                    .expect("FP32 output manifest config");
            (
                gemm(
                    input.m,
                    cfg.n.get(),
                    cfg.k.get(),
                    cfg.input_dtype,
                    DType::Fp32,
                ),
                true,
            )
        }
        SlotInput::CompressedSparseMlaDecode(input) => {
            let cfg: sparse::CompressedSparseMlaDecodeKernelConfig =
                serde_json::from_value(slot.kernel_config.clone())
                    .expect("sparse MLA manifest config");
            let selected: f64 = input
                .swa_valid_counts
                .iter()
                .chain(&input.extra_valid_counts)
                .map(|&count| f64::from(count))
                .sum();
            let flops = 2.0
                * f64::from(cfg.num_heads.get())
                * f64::from(cfg.head_dim.get() + cfg.value_dim.get())
                * selected;
            (
                Work {
                    flops: Some(flops),
                    logical_bytes: Some(sparse::logical_bytes(&cfg, input)),
                    tflops: Some(BF16_TFLOPS),
                    ..Work::default()
                },
                sparse::matches_profile_counts(input),
            )
        }
        SlotInput::KvCompressStore(input) => {
            let cfg: compress::KvCompressStoreKernelConfig =
                serde_json::from_value(slot.kernel_config.clone())
                    .expect("compressor manifest config");
            (
                Work {
                    extra_launches: u32::from(!input.save_only),
                    logical_bytes: Some(compress::logical_bytes(&cfg, input)),
                    ..Work::default()
                },
                compress::matches_profile_topology(&cfg, input),
            )
        }
        SlotInput::QnormRopeKvInsert(input) => {
            let cfg: QnormRopeKvInsertKernelConfig =
                serde_json::from_value(slot.kernel_config.clone())
                    .expect("KV insert manifest config");
            let rows = f64::from(input.num_tokens);
            let written = f64::from(input.num_insert_tokens);
            let query_and_kv = (cfg.num_heads + 1 + cfg.padded_heads) * cfg.head_dim.get();
            let bytes = 2.0 * rows * f64::from(query_and_kv)
                + 8.0 * (rows + written)
                + 4.0 * rows * f64::from(cfg.rope_dim.get())
                + written * f64::from(compress::FP8_DS_MLA_ROW_BYTES);
            (
                Work {
                    logical_bytes: Some(bytes),
                    ..Work::default()
                },
                true,
            )
        }
        SlotInput::DsaPagedMqaLogitsDecode(input) => {
            let cfg: DsaPagedMqaLogitsDecodeKernelConfig =
                serde_json::from_value(slot.kernel_config.clone())
                    .expect("CSA logits manifest config");
            // DeepGEMM works in cache blocks (including tails) and one pass
            // covers up to 128 query/head rows. The AFD decode has next_n=1.
            let pages: f64 = histories
                .iter()
                .map(|history| f64::from(((history + 1) / 4).div_ceil(cfg.block_size)))
                .sum();
            let heads = f64::from(cfg.num_heads.get());
            let dim = f64::from(cfg.head_dim.get());
            let queries = f64::from(input.batch_size * cfg.next_n);
            let keys = pages * f64::from(cfg.block_size);
            let cells = keys * f64::from(cfg.next_n);
            let passes = (heads * f64::from(cfg.next_n) / 128.0).ceil();
            let bytes = queries * heads * (dim + 4.0)
                + keys * (dim + 4.0) * passes
                + 4.0
                    * f64::from(input.batch_size)
                    * f64::from(input.context_len.div_ceil(cfg.block_size))
                + 4.0 * (queries + cells);
            (
                Work {
                    flops: Some(2.0 * cells * heads * dim),
                    logical_bytes: Some(bytes),
                    tflops: Some(FP8_TFLOPS),
                    ..Work::default()
                },
                index_profile_matches(histories, input.context_len, 1),
            )
        }
        SlotInput::DsaPersistentTopkDecode(input) => {
            let cfg: DsaPersistentTopkDecodeKernelConfig =
                serde_json::from_value(slot.kernel_config.clone())
                    .expect("CSA Top-K manifest config");
            let candidates: f64 = histories
                .iter()
                .map(|history| f64::from((history + 1) / 4))
                .sum();
            let bytes =
                4.0 * (candidates + f64::from(input.batch_size) * (1.0 + f64::from(cfg.top_k)));
            (
                Work {
                    logical_bytes: Some(bytes),
                    ..Work::default()
                },
                index_profile_matches(histories, input.context_len, 0),
            )
        }
        _ => (Work::default(), true),
    }
}

fn index_profile_matches(histories: &[u32], max_context: u32, min_profile_context: u32) -> bool {
    histories.iter().enumerate().all(|(index, history)| {
        (history + 1) / 4
            == max_context
                .saturating_sub(index as u32)
                .max(min_profile_context)
    })
}

pub(super) fn analytic_assumptions() -> Value {
    json!({
        "source": "gpu/spec.json H200-SXM-141GB sustained rates and assumed launch overhead",
        "gbps": BANDWIDTH_GBPS,
        "bf16_tflops": BF16_TFLOPS,
        "fp8_tflops": FP8_TFLOPS,
        "fixed_us": FIXED_US,
        "fixed_us_sensitivity_range": [1.0, 4.0],
        "bytes": "logical operand traffic, excluding FP8 GEMM scales and temporary allocations",
    })
}
