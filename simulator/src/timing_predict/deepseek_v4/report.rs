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
    ) -> Self {
        let mut work = Work::default();
        let mut backend = None;
        let mut profile_flops = None;
        let mut profile_bytes = None;
        let mut profile_shape_matches = None;
        let note = match desc.kind.as_str() {
            "kv_compress_store" => Some("Compound profile for saving state, compression and store. It cannot isolate a launch with zero slot writes."),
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
                Leaf::new(desc, input, active, metric, &case.group.decode_kv_lens)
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
    let document = json!({
        "schema_version": 1,
        "model": "DeepSeek-V4-Flash-0731",
        "gpu_name": gpu,
        "target": "single NVIDIA H200 SXM",
        "timing": "offline profile-based prediction",
        "analytic_assumptions": analytic_assumptions(),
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
