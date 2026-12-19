//! Flash-0731 AFD attention side. The remote FFN starts after the fused FFN
//! input normalization, so this model has no local router or expert kernels.

use std::{path::Path, sync::Arc};

use anyhow::{ensure, Result};
use serde::Serialize;

use super::config::ModelSpec;
use super::contract::{ArchGroupInput, AttnArchInput, AttnLayerwiseModel};
use super::deepseek_v4_vllm::{
    attention_config, kv_cache_layout, step_head_configs, DeepseekV4ModelCfg,
};
use super::kv_layout::KvCacheLayout;
use crate::op::Op;
use crate::timing::kernels::{
    Kernel, KernelSpec, MhcFusedPostPreRmsNormKernel, MhcRmsNormKernelInput, MhcTerminalHeadKernel,
    SingleGemmKernel, SingleGemmKernelInput,
};
use crate::timing::{
    CostManifestDoc, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode, LeafMetrics,
    PerfApiBridge, SlotInput,
};
use crate::worklet::deepseek_v4_attention_local::{
    AfdAttentionActivity, AfdDecodeConditions, DeepseekV4AttentionEntry,
    DeepseekV4AttentionLocalWorklet as Attention,
    DeepseekV4AttentionLocalWorkletInput as DecodeInput,
};

struct Layer {
    section: &'static str,
    attention: Attention,
    ffn_pre: Op<MhcFusedPostPreRmsNormKernel>,
    tree: CostTree,
    flat: Vec<FlatCostNode>,
}

pub(crate) struct DeepseekV4AfdModel {
    layers: Vec<Layer>,
    schedule: Vec<usize>,
    kv_cache: KvCacheLayout,
    max_context: u32,
    max_num_batched_tokens: u32,
    legacy: bool,
    terminal_mhc: Op<MhcTerminalHeadKernel>,
    lm_head: Op<SingleGemmKernel>,
    epilogue: CostTree,
    epilogue_flat: Vec<FlatCostNode>,
}

pub(crate) struct DecodeCase {
    pub layer: usize,
    pub group: ArchGroupInput,
    pub conditions: AfdDecodeConditions,
    input: DecodeInput,
}

impl DecodeCase {
    pub fn has_epilogue(&self, model: &DeepseekV4AfdModel) -> bool {
        self.layer + 1 == model.schedule.len()
    }
}

pub(crate) fn build(
    spec: &ModelSpec,
    max_num_batched_tokens: u32,
    gpu: &str,
    name: &str,
    bridge: &PerfApiBridge,
    legacy: bool,
) -> Result<DeepseekV4AfdModel> {
    ensure!(max_num_batched_tokens > 0, "empty batch capacity");
    ensure!(
        crate::common::gpu::compute_capability(gpu) != Some((8, 0)),
        "SM80 requires Ampere MLA; the FP8/SM90 worklet is unsupported"
    );
    let supported = matches!(
        (
            crate::common::gpu::compute_capability(gpu),
            crate::common::gpu::canonical_name(gpu),
        ),
        (Some((9, 0)), Some("H200-SXM-141GB"))
    );
    ensure!(
        supported,
        "Flash-0731 AFD currently supports NVIDIA H200 (H200-SXM-141GB), got {gpu:?}"
    );
    let config = DeepseekV4ModelCfg::from_json(Path::new(&spec.model_config), spec)?;
    let mut layers: Vec<Layer> = Vec::new();
    let mut schedule = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for (index, &ratio) in config.compress_ratios.iter().enumerate() {
        let first = seen.insert(ratio);
        let planner = if first || (legacy && index == 1) {
            "planned"
        } else {
            "reused"
        };
        let entry = if index == 0 {
            DeepseekV4AttentionEntry::Layer0Pre
        } else {
            DeepseekV4AttentionEntry::LaterLayerFusedPostPre
        };
        let section = match (index, ratio, first, legacy) {
            (0, _, _, _) => "attn_first",
            (1, _, _, true) => "attn_legacy_second",
            (_, 1, _, _) => "attn_c1_reused",
            (_, 4, true, _) => "attn_c4_planned",
            (_, 4, false, _) => "attn_c4_reused",
            (_, 128, true, _) => "attn_c128_planned",
            (_, 128, false, _) => "attn_c128_reused",
            _ => unreachable!("model config validates the layer schedule"),
        };
        let slot = if let Some(slot) = layers.iter().position(|layer| layer.section == section) {
            slot
        } else {
            let prefix = format!("{name}.{section}");
            let resolved = Attention::resolve_config(&attention_config(
                &config,
                gpu,
                false,
                max_num_batched_tokens,
                entry,
                ratio,
                planner,
            ));
            // Same config and kernel as the unified V4 router's FFN prelude.
            let ffn_pre = op(format!("{prefix}.ffn_pre"), resolved.entry.clone(), bridge)?;
            let attention = Attention::build(format!("{prefix}.attention"), resolved, bridge)?;
            let mut builder = CostTreeBuilder::new();
            let attention_tree = if legacy {
                attention.compile(&mut builder)
            } else {
                attention.compile_afd(&mut builder)
            };
            let root = CostNode::Sum(vec![attention_tree, ffn_pre.compile(&mut builder)]);
            let tree = builder.finish(root);
            let flat = tree.flatten();
            layers.push(Layer {
                section,
                attention,
                ffn_pre,
                tree,
                flat,
            });
            layers.len() - 1
        };
        schedule.push(slot);
    }
    let (mhc_cfg, lm_cfg) = step_head_configs(&config, gpu);
    let terminal_mhc = op(format!("{name}.terminal_mhc_head"), mhc_cfg, bridge)?;
    let lm_head = op(format!("{name}.terminal_lm_head"), lm_cfg, bridge)?;
    let mut builder = CostTreeBuilder::new();
    let root = CostNode::Sum(vec![
        terminal_mhc.compile(&mut builder),
        lm_head.compile(&mut builder),
    ]);
    let epilogue = builder.finish(root);
    let epilogue_flat = epilogue.flatten();
    Ok(DeepseekV4AfdModel {
        layers,
        schedule,
        kv_cache: kv_cache_layout(&config),
        max_context: config.max_model_len,
        max_num_batched_tokens,
        legacy,
        terminal_mhc,
        lm_head,
        epilogue,
        epilogue_flat,
    })
}

fn op<S: KernelSpec>(
    name: String,
    config: S::Config,
    bridge: &PerfApiBridge,
) -> Result<Op<Kernel<S>>> {
    Ok(Op::new(
        name.clone(),
        Arc::new(Kernel::build(name, config, bridge)?),
    ))
}

impl Layer {
    fn eval(
        &self,
        input: &DecodeInput,
        conditions: Option<AfdDecodeConditions>,
        ev: &mut Evaluator,
    ) -> AfdAttentionActivity {
        let activity = if let Some(conditions) = conditions {
            self.attention.eval_afd(input, conditions, ev)
        } else {
            self.attention.eval(input, ev);
            AfdAttentionActivity::default()
        };
        let num_tokens = input.num_tokens;
        if num_tokens > 0 {
            self.ffn_pre.eval(&MhcRmsNormKernelInput { num_tokens }, ev);
        } else {
            ev.skip_op(|| MhcRmsNormKernelInput { num_tokens }.into());
        }
        assert_eq!(ev.filled(), self.tree.n_slots());
        activity
    }
}

impl DeepseekV4AfdModel {
    fn layer(&self, index: usize) -> &Layer {
        &self.layers[self.schedule[index]]
    }

    fn input(&self, groups: &[ArchGroupInput]) -> Result<DecodeInput> {
        let [group] = groups else {
            anyhow::bail!("Flash-0731 AFD requires one attention group");
        };
        ensure!(
            group.prefill_chunk_pairs.is_empty() && group.prefill_tokens == 0,
            "Flash-0731 AFD supports decode-only inputs"
        );
        ensure!(
            group.decode_tokens as usize == group.decode_kv_lens.len()
                && group.batch_tokens <= self.max_num_batched_tokens
                && group.batch_tokens >= group.decode_tokens
                && group
                    .decode_kv_lens
                    .iter()
                    .all(|&history| history < self.max_context),
            "inconsistent Flash-0731 decode rows or context"
        );
        Ok(DecodeInput {
            num_tokens: group.batch_tokens,
            num_insert_tokens: group.decode_tokens,
            decode_kv_lens: group.decode_kv_lens.clone(),
            ..DecodeInput::default()
        })
    }

    fn evaluate(
        &self,
        index: usize,
        batch: &AttnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        let layer = self.layer(index);
        let input = self
            .input(&batch.groups)
            .expect("validated AFD decode input");
        slots.clear();
        slots.resize(layer.tree.n_slots(), LeafMetrics::ZERO);
        let mut ev = match inputs {
            Some(inputs) => Evaluator::with_inputs(slots, inputs),
            None => Evaluator::new(slots),
        };
        let conditions = default_conditions(&input.decode_kv_lens);
        layer.eval(&input, Some(conditions), &mut ev);
        CostTree::aggregate(&layer.flat, slots, scratch)
    }

    fn eval_epilogue(&self, projection_rows: u32, valid_rows: u32, ev: &mut Evaluator) {
        let mhc = MhcRmsNormKernelInput {
            num_tokens: projection_rows,
        };
        let head = SingleGemmKernelInput { m: valid_rows };
        if projection_rows == 0 {
            ev.skip_op(|| mhc.into());
        } else {
            self.terminal_mhc.eval(&mhc, ev);
        }
        if valid_rows == 0 {
            ev.skip_op(|| head.into());
        } else {
            self.lm_head.eval(&head, ev);
        }
        assert_eq!(ev.filled(), self.epilogue.n_slots());
    }

    pub(crate) fn prepare_case(
        &self,
        layer: usize,
        group: ArchGroupInput,
        conditions: Option<AfdDecodeConditions>,
    ) -> Result<DecodeCase> {
        ensure!(
            layer < self.schedule.len(),
            "layer {layer} outside Flash-0731 schedule"
        );
        let input = self.input(std::slice::from_ref(&group))?;
        ensure!(
            !input.decode_kv_lens.is_empty(),
            "expected at least one decode request"
        );
        self.layer(layer)
            .attention
            .check_input(&input)
            .map_err(anyhow::Error::msg)?;
        let inferred = default_conditions(&input.decode_kv_lens);
        let conditions = conditions.unwrap_or(inferred);
        ensure!(
            !self.attn_section(layer).starts_with("attn_c128")
                || conditions.stream_capturing
                || conditions.full_runtime_mode
                || conditions.c128_boundary != Some(false)
                || inferred.c128_boundary != Some(true),
            "c128_boundary=false conflicts with a request crossing the HCA boundary"
        );
        Ok(DecodeCase {
            layer,
            group,
            conditions,
            input,
        })
    }

    pub(crate) fn case_eval(&self, case: &DecodeCase, ev: &mut Evaluator) -> AfdAttentionActivity {
        self.layer(case.layer)
            .eval(&case.input, (!self.legacy).then_some(case.conditions), ev)
    }

    pub(crate) fn case_epilogue(&self, case: &DecodeCase, ev: &mut Evaluator) {
        self.eval_epilogue(case.input.num_tokens, case.input.num_insert_tokens, ev);
    }

    pub(crate) fn case_tree(&self, case: &DecodeCase, epilogue: bool) -> &[FlatCostNode] {
        if epilogue {
            &self.epilogue_flat
        } else {
            &self.layer(case.layer).flat
        }
    }

    pub(crate) fn inspect(&self, case: &DecodeCase) -> StructureRecord {
        let layer = self.layer(case.layer);
        let mut metrics = vec![LeafMetrics::ZERO; layer.tree.n_slots()];
        let mut slot_inputs = Vec::new();
        let mut active = Vec::new();
        let mut ev = Evaluator::structure(&mut metrics, &mut slot_inputs, &mut active);
        let attention = self.case_eval(case, &mut ev);

        let mut epilogue_inputs = Vec::new();
        if case.has_epilogue(self) {
            let mut metrics = vec![LeafMetrics::ZERO; self.epilogue.n_slots()];
            let mut active = Vec::new();
            let mut ev = Evaluator::structure(&mut metrics, &mut epilogue_inputs, &mut active);
            self.case_epilogue(case, &mut ev);
        }

        StructureRecord {
            layer: case.layer,
            section: layer.section,
            conditions: case.conditions,
            slot_inputs,
            active,
            attention,
            projection_rows: case.group.batch_tokens,
            valid_rows: case.group.decode_tokens,
            epilogue_inputs,
        }
    }
}

impl AttnLayerwiseModel for DeepseekV4AfdModel {
    fn num_layers(&self) -> u32 {
        self.schedule.len() as u32
    }
    fn gpus_per_replica(&self) -> u16 {
        1
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache.clone()
    }
    fn attn_to_ffn_bytes_per_token(&self) -> u64 {
        4096 * 2 + 4
    }
    fn attn_section(&self, layer: usize) -> &'static str {
        self.layer(layer).section
    }
    fn check_attn_input(&self, input: &AttnArchInput) -> Result<(), String> {
        let input = self
            .input(&input.groups)
            .map_err(|error| error.to_string())?;
        self.layers[0].attention.check_input(&input)
    }
    fn attn_cost(
        &self,
        index: usize,
        batch: &AttnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        self.evaluate(index, batch, slots, scratch, None)
    }
    fn attn_cost_with_inputs(
        &self,
        index: usize,
        batch: &AttnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        self.evaluate(index, batch, slots, scratch, Some(inputs))
    }
    fn attn_epilogue_cost(
        &self,
        batch: &AttnArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        slots.clear();
        slots.resize(self.epilogue.n_slots(), LeafMetrics::ZERO);
        let mut ev = match inputs {
            Some(inputs) => Evaluator::with_inputs(slots, inputs),
            None => Evaluator::new(slots),
        };
        self.eval_epilogue(
            batch.groups[0].batch_tokens,
            batch.groups[0].decode_tokens,
            &mut ev,
        );
        CostTree::aggregate(&self.epilogue_flat, slots, scratch)
    }
    fn cost_log_manifest(&self) -> CostManifestDoc {
        let mut doc = CostManifestDoc::empty();
        for layer in &self.layers {
            doc.push(layer.section, layer.tree.manifest());
        }
        doc.push("epilogue", self.epilogue.manifest());
        doc
    }
}

fn default_conditions(histories: &[u32]) -> AfdDecodeConditions {
    AfdDecodeConditions {
        c128_boundary: Some(histories.iter().any(|history| (history + 1) % 128 == 0)),
        ..Default::default()
    }
}

#[derive(Serialize)]
pub(crate) struct StructureRecord {
    layer: usize,
    section: &'static str,
    conditions: AfdDecodeConditions,
    // Visit order of the manifest tree; legacy slot indices may differ.
    slot_inputs: Vec<SlotInput>,
    active: Vec<bool>,
    attention: AfdAttentionActivity,
    projection_rows: u32,
    valid_rows: u32,
    epilogue_inputs: Vec<SlotInput>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timing::CoverageFlags;

    fn flash_spec() -> ModelSpec {
        ModelSpec {
            model_config: concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/model/config/deepseek_v4_flash_0731.json"
            )
            .to_string(),
            num_layers: None,
            sim_num_layers: None,
            fp8: true,
        }
    }

    #[test]
    fn rejects_sm80_fp8_and_oversized_batches() {
        let spec = flash_spec();
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();

        for gpu in ["A100-PCIe-80GB", "NVIDIA A100 80GB PCIe"] {
            assert!(build(&spec, 4096, gpu, "afd", &bridge, false)
                .err()
                .unwrap()
                .to_string()
                .contains("SM80"));
        }
        for gpu in ["NVIDIA H200", "H200-SXM-141GB"] {
            let model = build(&spec, 2, gpu, "afd", &bridge, false)
                .unwrap_or_else(|err| panic!("expected {gpu} to build: {err}"));
            assert_eq!(model.num_layers(), 43);
            let input = AttnArchInput {
                groups: vec![ArchGroupInput {
                    batch_tokens: 2,
                    prefill_tokens: 0,
                    decode_tokens: 2,
                    prefill_chunk_pairs: Vec::new(),
                    decode_kv_lens: vec![127, 4096],
                    total_kv_len: 4223,
                }],
            };
            let mut oversized = input.groups.clone();
            oversized[0].batch_tokens = 3;
            assert!(model.input(&oversized).is_err());
            let mut slots = Vec::new();
            let mut scratch = Vec::new();
            let metrics = model.attn_cost(2, &input, &mut slots, &mut scratch);
            assert!(metrics.coverage.contains(CoverageFlags::NO_COVERAGE));
            assert_eq!(metrics.m.time_ms, 0.0);
        }

        assert!(build(&spec, 4096, "NVIDIA B200", "afd", &bridge, false).is_err());
        assert!(build(&spec, 4096, "Unknown GPU", "afd", &bridge, false).is_err());
    }
}
