//! Offline Flash-0731 A-side queries through the same case parser and worklet.

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::json;

use super::{
    load_cases, AttnArchSel, AttnLayerwiseModel, CostBuffers, CostLogPolicy, Path, PerfApiBridge,
    PredictArchSel, PredictConfig, PredictGroup, Time, WorkerId, AFD_MODEL_NAME, PREDICT_POOL_TAG,
};
use crate::arch::deepseek_v4_afd::{self, DecodeCase, DeepseekV4AfdModel};
use crate::timing::{CostTree, Evaluator, LeafMetrics};
use crate::worklet::deepseek_v4_attention_local::AfdDecodeConditions;

mod report;
mod work;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    layer: Option<usize>,
    groups: Option<Vec<PredictGroup>>,
    decode_kv_lens: Option<Vec<u32>>,
    padding_rows: Option<u32>,
    projection_rows: Option<u32>,
    valid_rows: Option<u32>,
    conditions: Option<AfdDecodeConditions>,
}

impl Case {
    fn prepare(self, model: &DeepseekV4AfdModel, max_context: u32) -> Result<DecodeCase> {
        let group = match (self.groups, self.decode_kv_lens) {
            (Some(groups), None) => {
                let [group]: [PredictGroup; 1] = groups
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("Flash-0731 AFD requires one attention group"))?;
                group
            }
            (None, Some(decode_kv_lens)) => PredictGroup {
                decode_kv_lens,
                prefill_chunk_pairs: Vec::new(),
                decode_count: None,
                average_decode_length: None,
            },
            _ => anyhow::bail!("provide either groups or top-level decode_kv_lens"),
        };
        ensure!(
            group.prefill_chunk_pairs.is_empty(),
            "Flash-0731 AFD supports decode-only inputs"
        );
        let mut group = group.into_arch_group(max_context)?;
        let valid = group.decode_tokens;
        ensure!(
            self.valid_rows.is_none_or(|rows| rows == valid),
            "valid_rows must match the number of decode requests ({valid})"
        );
        let projection = match self.padding_rows {
            Some(padding) => valid
                .checked_add(padding)
                .context("projection rows overflow")?,
            None => self.projection_rows.unwrap_or(valid),
        };
        ensure!(
            projection >= valid && self.projection_rows.is_none_or(|rows| rows == projection),
            "projection_rows must equal valid rows plus padding"
        );
        group.batch_tokens = projection;
        model.prepare_case(self.layer.unwrap_or(0), group, self.conditions)
    }
}

fn build_cases(
    cfg: &PredictConfig,
    config_path: &Path,
    bridge: &PerfApiBridge,
    original_worklet: bool,
) -> Result<(DeepseekV4AfdModel, Vec<DecodeCase>)> {
    let PredictArchSel::Attn(sel @ AttnArchSel::DeepseekV4AfdAttn { model, max_num_batched_tokens }) = &cfg.arch else {
        anyhow::bail!("structure cases require the deepseek_v4_afd_attn selector");
    };
    let _scope = bridge.with_backend_overrides("attn", cfg.backends.get("attn"));
    let max_context = sel.max_model_len()?;
    let model = deepseek_v4_afd::build(model, *max_num_batched_tokens, &cfg.gpu, AFD_MODEL_NAME, bridge, original_worklet)?;
    let cases: Vec<Case> = load_cases(&cfg.cases_file, config_path)?;
    let cases = cases
        .into_iter()
        .enumerate()
        .map(|(index, case)| {
            case.prepare(&model, max_context)
                .with_context(|| format!("case {index}"))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((model, cases))
}

pub(super) fn print_structure(
    cfg: &PredictConfig,
    config_path: &Path,
    original_worklet: bool,
) -> Result<()> {
    let bridge = PerfApiBridge::structure_only();
    let (model, cases) = build_cases(cfg, config_path, &bridge, original_worklet)?;
    let records: Vec<_> = cases.iter().map(|case| model.inspect(case)).collect();
    let document = json!({
        "cost_manifest": model.cost_log_manifest(),
        "records": records,
        "layers": (0..model.num_layers() as usize).map(|index| model.attn_section(index)).collect::<Vec<_>>(),
        "a_to_f_bytes_per_row": model.attn_to_ffn_bytes_per_token(),
        "f_to_a_bytes_per_row": model.attn_to_ffn_bytes_per_token() - 4,
    });
    println!("{}", serde_json::to_string(&document)?);
    Ok(())
}

pub(super) fn predict(
    cfg: &PredictConfig,
    config_path: &Path,
    bridge: &PerfApiBridge,
    log_dir: Option<&Path>,
) -> Result<(usize, u16)> {
    let (model, cases) = build_cases(cfg, config_path, bridge, false)?;
    if let Some(log_dir) = log_dir {
        run_cases(&model, &cases, &cfg.gpu, log_dir)?;
    }
    Ok((cases.len(), model.gpus_per_replica()))
}

fn run_cases(
    model: &DeepseekV4AfdModel,
    cases: &[DecodeCase],
    gpu: &str,
    log_dir: &Path,
) -> Result<()> {
    let manifest = model.cost_log_manifest();
    let mut cost = CostBuffers::new(
        Some(log_dir.to_path_buf()),
        CostLogPolicy::Full,
        PREDICT_POOL_TAG,
        WorkerId(0),
        &manifest,
        1.0,
    );
    let allow_h200_analytic =
        crate::common::gpu::canonical_name(gpu) == Some("H200-SXM-141GB");
    let mut now = Time::from_ms(0.0);
    let mut records = Vec::with_capacity(cases.len());
    for (index, case) in cases.iter().enumerate() {
        let section = model.attn_section(case.layer);
        let mut activity = None;
        let mut before_ffn = None;
        let mut epilogue = None;
        let groups = vec![case.group.clone()];
        for (is_epilogue, section, layer, output) in [
            (false, section, case.layer as i16, &mut before_ffn),
            (true, "epilogue", -1, &mut epilogue),
        ] {
            if is_epilogue && !case.has_epilogue(model) {
                continue;
            }
            let desc = &manifest
                .sections
                .iter()
                .find(|entry| entry.section == section)
                .expect("the model exports each evaluated section")
                .manifest;
            now += cost.run_section(
                section,
                layer,
                index as u64,
                0,
                &groups,
                None,
                now,
                |slots, scratch, inputs| {
                    slots.clear();
                    slots.resize(desc.slots.len(), LeafMetrics::ZERO);
                    let mut active = Vec::new();
                    let mut local_inputs = Vec::new();
                    let inputs = inputs.unwrap_or(&mut local_inputs);
                    let mut ev = Evaluator::with_activity(slots, inputs, &mut active);
                    if is_epilogue {
                        model.case_epilogue(case, &mut ev);
                    } else {
                        activity = Some(model.case_eval(case, &mut ev));
                    }
                    let tree = model.case_tree(case, is_epilogue);
                    let segment = report::Segment::new(
                        case,
                        desc,
                        inputs,
                        active,
                        slots,
                        activity.as_ref(),
                        is_epilogue,
                        allow_h200_analytic,
                    );
                    let total = CostTree::aggregate(tree, slots, scratch);
                    *output = Some(segment.finish(scratch));
                    total
                },
            );
        }
        records.push(json!({
            "case": index,
            "layer": case.layer,
            "section": section,
            "decode_kv_lens": case.group.decode_kv_lens,
            "projection_rows": case.group.batch_tokens,
            "valid_rows": case.group.decode_tokens,
            "conditions": case.conditions,
            "attention": activity,
            "csa_candidate_counts": section.starts_with("attn_c4").then(||
                case.group.decode_kv_lens.iter().map(|history| (history + 1) / 4).collect::<Vec<_>>()
            ),
            "before_ffn": before_ffn,
            "epilogue": epilogue,
        }));
    }
    drop(cost);
    report::write(log_dir, gpu, records)
}
