//! Explain the costs from the same evaluated slots that feed the standard log.

use std::{fs, path::Path};

use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::{json, Value};

use crate::arch::deepseek_v4_afd::DecodeCase;
use crate::timing::{CostManifest, CoverageFlags, FlatCostNode, LeafDesc, LeafMetrics, SlotInput};
use crate::worklet::deepseek_v4_attention_local::AfdAttentionActivity;

use super::work::{analytic_assumptions, describe_work, Work};

const US_PER_MS: f64 = 1000.0;

#[derive(Serialize)]
struct Leaf<'a> {
    name: &'a str,
    kind: &'a str,
    active: bool,
    input: &'a SlotInput,
    kernel_config: &'a Value,
    source: &'static str,
    backend: Option<&'a str>,
    profile_shape_matches: Option<bool>,
    time_us: Option<f64>,
    work: Work,
    profile_flops: Option<f64>,
    profile_bytes: Option<f64>,
    note: Option<&'static str>,
}

impl<'a> Leaf<'a> {
    fn new(
        desc: &'a LeafDesc,
        input: &'a SlotInput,
        active: bool,
        metric: &mut LeafMetrics,
        histories: &[u32],
        allow_h200_analytic: bool,
    ) -> Self {
        let mut work = Work::default();
        let mut backend = None;
        let mut profile_flops = None;
        let mut profile_bytes = None;
        let mut profile_shape_matches = None;
        let note = match desc.kind.as_str() {
            "kv_compress_store" if !active => None,
            "kv_compress_store" => match input {
                SlotInput::KvCompressStore(kv) if kv.save_only =>
                    Some("skip: save partial states only. No save-only profile."),
                SlotInput::KvCompressStore(kv) if desc.kernel_config["compress_ratio"] == 128
                    && kv.row_positions.iter().all(|p| p % 128 != 127) =>
                    Some("launch_zero_write: save partial states and launch compression with zero writes."),
                _ => Some("Compound save and compression profile."),
            },
            "mhc_terminal_head" => Some("Compound profile includes the measured MTP buffer copy."),
            "mhc_pre_rms_norm" => Some("Entry profile has no separate price for the first-layer residual broadcast."),
            _ => None,
        };
        let source = if !active {
            "skipped"
        } else {
            let (logical_work, matches_profile_shape) = describe_work(desc, input, histories);
            work = logical_work;
            if metric.coverage.contains(CoverageFlags::NO_COVERAGE) || metric.m.time_ms <= 0.0 {
                if allow_h200_analytic {
                    if let Some(us) = work.estimate_us() {
                        *metric = LeafMetrics::ZERO;
                        metric.coverage = CoverageFlags::ANALYTIC;
                        metric.m.time_ms = (us / US_PER_MS) as f32;
                        metric.m.flops = work.flops.unwrap_or_default() as f32;
                        metric.m.bytes = work.logical_bytes.unwrap_or_default() as f32;
                        "analytic"
                    } else {
                        *metric = LeafMetrics::MISS;
                        "missing"
                    }
                } else {
                    *metric = LeafMetrics::MISS;
                    "missing"
                }
            } else {
                backend = desc.kernel_config["backends"]
                    .get(usize::from(metric.backend_index))
                    .and_then(Value::as_str);
                profile_shape_matches = Some(matches_profile_shape);
                profile_flops = (metric.m.flops > 0.0).then_some(f64::from(metric.m.flops));
                profile_bytes = (metric.m.bytes > 0.0).then_some(f64::from(metric.m.bytes));
                if metric.coverage.contains(CoverageFlags::EXTRAPOLATED) {
                    "profile_extrapolated"
                } else if metric.coverage.contains(CoverageFlags::INTERPOLATED) {
                    "profile_interpolated"
                } else if !matches_profile_shape {
                    "profile_representative_shape"
                } else {
                    "profile_match"
                }
            }
        };
        Self {
            name: &desc.name,
            kind: &desc.kind,
            active,
            input,
            kernel_config: &desc.kernel_config,
            source,
            backend,
            profile_shape_matches,
            time_us: (source != "missing").then_some(f64::from(metric.m.time_ms) * US_PER_MS),
            work,
            profile_flops,
            profile_bytes,
            note,
        }
    }
}

pub(super) struct Segment<'a> {
    manifest: &'a CostManifest,
    leaves: Vec<Leaf<'a>>,
    activity_only: Vec<&'static str>,
}

impl<'a> Segment<'a> {
    pub(super) fn new(
        case: &DecodeCase,
        manifest: &'a CostManifest,
        inputs: &'a [SlotInput],
        active: Vec<bool>,
        metrics: &mut [LeafMetrics],
        activity: Option<&AfdAttentionActivity>,
        epilogue: bool,
        allow_h200_analytic: bool,
    ) -> Self {
        assert_eq!(manifest.slots.len(), inputs.len());
        assert_eq!(active.len(), inputs.len());
        let leaves = manifest
            .slots
            .iter()
            .zip(inputs)
            .zip(active)
            .zip(metrics)
            .map(|(((desc, input), active), metric)| {
                Leaf::new(
                    desc,
                    input,
                    active,
                    metric,
                    &case.group.decode_kv_lens,
                    allow_h200_analytic,
                )
            })
            .collect();
        let mut activity_only = Vec::new();
        if epilogue {
            activity_only.extend(["output_row_selection", "sampling", "decode_state_update"]);
        } else if case.layer == 0 {
            activity_only.push("first_layer_residual_broadcast");
        } else if manifest
            .slots
            .iter()
            .any(|slot| slot.kind == "dsa_persistent_topk_decode")
        {
            if activity.is_some_and(|activity| activity.csa_fill_rows > 0) {
                activity_only.push("csa_direct_index_fill");
            }
            activity_only.push("csa_global_index_conversion");
        }
        Self {
            manifest,
            leaves,
            activity_only,
        }
    }

    pub(super) fn finish(self, scratch: &[LeafMetrics]) -> Value {
        let nodes = &self.manifest.nodes;
        let mut path = Vec::new();
        trace_path(nodes, scratch, 0, 1.0, &mut path);
        let path: Vec<_> = path
            .into_iter()
            .filter_map(|(slot, factor)| {
                let leaf = &self.leaves[slot];
                leaf.active.then(|| {
                    json!({
                        "slot": slot, "name": leaf.name, "factor": factor,
                        "contribution_us": leaf.time_us.map(|us| us * factor),
                    })
                })
            })
            .collect();
        let known_us = f64::from(scratch[0].m.time_ms) * US_PER_MS;
        let missing_leaves: Vec<_> = self
            .leaves
            .iter()
            .filter(|leaf| leaf.source == "missing")
            .map(|leaf| leaf.name)
            .collect();
        let complete = missing_leaves.is_empty() && self.activity_only.is_empty();
        let serial_us: f64 = self.leaves.iter().filter_map(|leaf| leaf.time_us).sum();
        json!({
            "time_us": complete.then_some(known_us),
            "modeled_us": known_us,
            "modeled_serial_us": serial_us,
            "complete": complete,
            "critical_path": path,
            "leaves": self.leaves,
            "missing_leaves": missing_leaves,
            "activity_only": self.activity_only,
        })
    }
}

fn trace_path(
    nodes: &[FlatCostNode],
    scratch: &[LeafMetrics],
    node: usize,
    factor: f64,
    path: &mut Vec<(usize, f64)>,
) {
    match &nodes[node] {
        FlatCostNode::Leaf(slot) => path.push((*slot, factor)),
        FlatCostNode::Sum { children } => {
            for child in children.clone() {
                trace_path(nodes, scratch, child, factor, path);
            }
        }
        FlatCostNode::Scale { n, children } => {
            for child in children.clone() {
                trace_path(nodes, scratch, child, factor * f64::from(*n), path);
            }
        }
        FlatCostNode::Max { overlap, children } | FlatCostNode::Parallel { overlap, children } => {
            let longest = children.clone().reduce(|left, right| {
                if scratch[left].m.time_ms >= scratch[right].m.time_ms {
                    left
                } else {
                    right
                }
            });
            if let Some(child) = longest {
                trace_path(nodes, scratch, child, factor / f64::from(*overlap), path);
            }
        }
    }
}

pub(super) fn write(log_dir: &Path, gpu: &str, records: Vec<Value>) -> Result<()> {
    let path = log_dir.join("prediction.afd.json");
    let tmp = path.with_extension("json.tmp");
    let canonical = crate::common::gpu::canonical_name(gpu);
    let target = match canonical {
        Some("H200-SXM-141GB") => "single NVIDIA H200 SXM",
        Some("A100-PCIe-80GB") => "single NVIDIA A100 80GB PCIe",
        _ => gpu,
    };
    let document = json!({
        "schema_version": 1,
        "model": "DeepSeek-V4-Flash-0731",
        "gpu_name": gpu,
        "target": target,
        "timing": "offline profile-based prediction",
        "analytic_assumptions": (canonical == Some("H200-SXM-141GB")).then(analytic_assumptions),
        "records": records,
    });
    fs::write(&tmp, serde_json::to_vec_pretty(&document)?)
        .with_context(|| format!("writing {}", tmp.display()))?;
    fs::rename(&tmp, &path).with_context(|| format!("publishing {}", path.display()))?;
    let records = document["records"].as_array().expect("serialized records");
    let incomplete = records
        .iter()
        .filter(|row| {
            row["before_ffn"]["complete"] == false || row["epilogue"]["complete"] == false
        })
        .count();
    println!(
        "Flash-0731 A-side: {} case(s), {incomplete} with unpriced work; see {}",
        records.len(),
        path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::config::ModelSpec;
    use crate::arch::contract::{ArchGroupInput, AttnLayerwiseModel};
    use crate::arch::deepseek_v4_afd;
    use crate::timing::{CostTree, Evaluator, PerfApiBridge};

    fn flash_model() -> deepseek_v4_afd::DeepseekV4AfdModel {
        let spec = ModelSpec {
            model_config: concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/model/config/deepseek_v4_flash_0731.json"
            )
            .to_string(),
            num_layers: None,
            sim_num_layers: None,
            fp8: true,
        };
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        deepseek_v4_afd::build(&spec, 4096, "NVIDIA H200", "afd", &bridge, false)
            .expect("build H200 AFD model")
    }

    #[test]
    fn g13_hca_skip_and_launch_zero_write() {
        use crate::worklet::deepseek_v4_attention_local::AfdDecodeConditions;
        let model = flash_model();
        let manifest = model.cost_log_manifest();
        let desc = &manifest
            .sections
            .iter()
            .find(|entry| entry.section == model.attn_section(3))
            .unwrap()
            .manifest;
        let mut estimates = Vec::new();
        for graph in [false, true] {
            let group = ArchGroupInput {
                batch_tokens: 4,
                decode_tokens: 1,
                decode_kv_lens: vec![0],
                ..Default::default()
            };
            let conditions = AfdDecodeConditions {
                full_runtime_mode: graph,
                c128_boundary: Some(false),
                ..Default::default()
            };
            let case = model.prepare_case(3, group, Some(conditions)).unwrap();
            let mut slots = vec![LeafMetrics::ZERO; desc.slots.len()];
            let mut inputs = Vec::new();
            let mut active = Vec::new();
            let mut ev = Evaluator::with_activity(&mut slots, &mut inputs, &mut active);
            let activity = model.case_eval(&case, &mut ev);
            assert!(activity.c128_save_state);
            assert_eq!(activity.c128_compress_launch, Some(graph));
            assert_eq!(activity.compressed_write_rows, 0);
            let idx = inputs
                .iter()
                .position(|i| matches!(i, SlotInput::KvCompressStore(_)))
                .unwrap();
            assert!(active[idx]);
            let SlotInput::KvCompressStore(kv) = &inputs[idx] else {
                unreachable!()
            };
            assert_eq!(kv.save_only, !graph);
            let leaf = Leaf::new(
                &desc.slots[idx],
                &inputs[idx],
                true,
                &mut slots[idx],
                &[0],
                true,
            );
            assert!(leaf.note.unwrap().starts_with(if graph {
                "launch_zero_write"
            } else {
                "skip"
            }));
            estimates.push(leaf.time_us.unwrap());
            let idx = inputs
                .iter()
                .position(|i| matches!(i, SlotInput::BatchedGemm(_)))
                .unwrap();
            let (work, _) = describe_work(&desc.slots[idx], &inputs[idx], &[0]);
            assert_eq!(json!(work)["weight_bytes"], json!(33554432.0));
            assert_eq!(work.flops, Some(2.0 * 4.0 * 33554432.0));
            assert_eq!(
                work.logical_bytes,
                Some(33554432.0 + 4.0 * 8.0 * (4096.0 + 2048.0))
            );
        }
        assert!(estimates[0] < estimates[1]);
    }

    #[test]
    fn missing_profiles_stay_incomplete_without_analytic_fallback() {
        let model = flash_model();
        let group = ArchGroupInput {
            batch_tokens: 2,
            prefill_tokens: 0,
            decode_tokens: 2,
            prefill_chunk_pairs: Vec::new(),
            decode_kv_lens: vec![127, 4096],
            total_kv_len: 4223,
        };
        let case = model
            .prepare_case(2, group.clone(), None)
            .expect("prepare case");
        let manifest = model.cost_log_manifest();
        let desc = &manifest
            .sections
            .iter()
            .find(|entry| entry.section == model.attn_section(2))
            .expect("layer 2 section")
            .manifest;
        let mut slots = vec![LeafMetrics::MISS; desc.slots.len()];
        let mut scratch = Vec::new();
        let mut inputs = Vec::new();
        let mut active = Vec::new();
        let mut ev = Evaluator::with_activity(&mut slots, &mut inputs, &mut active);
        let activity = model.case_eval(&case, &mut ev);
        let segment = Segment::new(
            &case,
            desc,
            &inputs,
            active,
            &mut slots,
            Some(&activity),
            false,
            false,
        );
        let tree = model.case_tree(&case, false);
        let _ = CostTree::aggregate(tree, &slots, &mut scratch);
        let summary = segment.finish(&scratch);
        assert_eq!(summary["complete"], json!(false));
        assert_eq!(summary["time_us"], Value::Null);
        assert_eq!(summary["modeled_us"], json!(0.0));
        let active_sources: Vec<_> = summary["leaves"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|leaf| leaf["active"] == json!(true))
            .map(|leaf| leaf["source"].as_str().unwrap())
            .collect();
        assert!(!active_sources.is_empty());
        assert!(active_sources.iter().all(|&src| src == "missing"));
    }
}
