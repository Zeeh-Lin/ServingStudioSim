"""Exercise the Flash-0731 offline prediction binary with CPU-only inputs."""

import json
import shutil
import sqlite3
import subprocess

import pyarrow.parquet as pq
import pytest

from launcher.exec import REPO_ROOT, _build_subprocess_env

pytestmark = pytest.mark.needs_binary
PROFILE_DB = REPO_ROOT / "profiling" / "profile.db"


@pytest.fixture
def query(tmp_path, sim_bin):
    config = tmp_path / "predict.json"
    cases_path = tmp_path / "cases.json"
    out = tmp_path / "out"
    config.write_text(json.dumps({
        "arch": {"attn": {
            "type": "deepseek_v4_afd_attn",
            "model_config": "model/config/deepseek_v4_flash_0731.json",
            "fp8": True,
        }},
        "gpu": "NVIDIA H200",
        "log_dir": str(out),
        "cases_file": "cases.json",
    }))

    def predict(cases, *flags, db=PROFILE_DB, check=True):
        cases_path.write_text(json.dumps(cases))
        env = dict(_build_subprocess_env(), SERVINGSTUDIO_NO_GPU="1",
                   CUDA_VISIBLE_DEVICES="", VIBESIM_PROFILE_DB=str(db), RUST_LOG="error")
        return subprocess.run([sim_bin, "timing-predict", config, *flags], cwd=REPO_ROOT,
                              env=env, check=check, text=True, capture_output=True, timeout=60)

    return predict, out


def _case(layer, histories, **extra):
    return {"layer": layer, "groups": [{"decode_kv_lens": histories}], **extra}


def _leaf(segment, kind):
    [leaf] = [leaf for leaf in segment["leaves"] if leaf["kind"] == kind]
    return leaf


@pytest.mark.needs_db
def test_structure_and_timing_use_the_same_activity_and_shapes(query):
    if not PROFILE_DB.is_file():
        pytest.skip("H200 profile.db is absent")
    predict, out = query
    cases = [
        _case(2, [128, 4096], padding_rows=2, valid_rows=2),
        _case(2, [127]),
        {"layer": 2, "decode_kv_lens": [127], "conditions": {"stream_capturing": True}},
        _case(2, [127, 4096]),
        _case(3, [127]),
        _case(3, [128]),
        _case(3, [128], conditions={"full_runtime_mode": True, "c128_boundary": False}),
        _case(42, [128, 4096], projection_rows=4),
        {"groups": [{"decode_count": 1, "average_decode_length": 127}]},
    ]
    structure = json.loads(predict(cases, "--structure").stdout)["records"]
    assert "9 case(s) valid" in predict(cases, "--dry-run").stdout
    assert not out.exists()
    predict(cases)
    rows = json.loads((out / "prediction.afd.json").read_text())["records"]

    for a, b in zip(structure, rows, strict=True):
        for key in ("layer", "section", "projection_rows", "valid_rows", "conditions", "attention"):
            assert a[key] == b[key]
        segment = b["before_ffn"]
        assert a["slot_inputs"] == [leaf["input"] for leaf in segment["leaves"]]
        assert a["active"] == [leaf["active"] for leaf in segment["leaves"]]
        assert sum(node["contribution_us"] for node in segment["critical_path"]) == pytest.approx(
            segment["modeled_us"]
        )
        assert segment["modeled_us"] <= segment["modeled_serial_us"]
        if b["epilogue"]:
            assert a["epilogue_inputs"] == [leaf["input"] for leaf in b["epilogue"]["leaves"]]

    padded, short, capturing, mixed, boundary, after, full, last, first = rows
    assert padded["projection_rows"] == 4 and padded["valid_rows"] == 2
    padded_insert = _leaf(padded["before_ffn"], "qnorm_rope_kv_insert")
    assert padded_insert["input"] == {"num_tokens": 4, "num_insert_tokens": 2}
    assert padded_insert["source"] == "profile_match"
    assert padded["csa_candidate_counts"] == [32, 1024]
    assert short["attention"]["csa_fill_rows"] == 1
    assert "csa_direct_index_fill" in short["before_ffn"]["activity_only"]
    assert short["before_ffn"]["time_us"] is None
    for row in (capturing, mixed):
        assert row["attention"]["csa_fill_rows"] == 0
        assert _leaf(row["before_ffn"], "dsa_paged_mqa_logits_decode")["active"]
        assert _leaf(row["before_ffn"], "dsa_persistent_topk_decode")["active"]
    assert _leaf(mixed["before_ffn"], "dsa_persistent_topk_decode")["source"] == (
        "profile_representative_shape"
    )

    for row, launch, writes in [(boundary, True, 1), (after, False, 0), (full, True, 0)]:
        detail = row["attention"]
        assert detail["c128_save_state"] and detail["c128_compress_launch"] is launch
        assert detail["compressed_write_rows"] == writes
        segment = row["before_ffn"]
        assert _leaf(segment, "kv_compress_store")["active"]
        assert _leaf(segment, "compressed_sparse_mla_decode")["input"] == {
            "swa_valid_counts": [128], "extra_valid_counts": [1],
        }
    boundary_cost, after_cost, full_cost = [row["before_ffn"] for row in (boundary, after, full)]
    assert _leaf(boundary_cost, "kv_compress_store")["time_us"] > _leaf(
        after_cost, "kv_compress_store"
    )["time_us"]
    assert boundary_cost["modeled_serial_us"] > after_cost["modeled_serial_us"]
    assert boundary_cost["time_us"] == pytest.approx(after_cost["time_us"])
    assert _leaf(full_cost, "kv_compress_store")["time_us"] == _leaf(
        after_cost, "kv_compress_store"
    )["time_us"]

    assert first["layer"] == 0
    assert _leaf(last["epilogue"], "mhc_terminal_head")["input"] == {"num_tokens": 4}
    assert _leaf(last["epilogue"], "single_gemm")["input"] == {"m": 2}
    assert not any(".terminal_" in leaf["name"] for leaf in last["before_ffn"]["leaves"])
    for row in (padded, mixed, boundary, last):
        assert sum("entry_mhc_fused_post_pre" in leaf["name"] for leaf in
                   row["before_ffn"]["leaves"] if leaf["active"]) == 1

    log = pq.read_table(out / "raw" / "cost_log" / "worker_predict_0.parquet").to_pylist()
    last_rows = [r for r in log if r["iter_id"] == 7]
    assert [r["layer"] for r in last_rows] == [42, -1]
    for raw, segment in zip(last_rows, (last["before_ffn"], last["epilogue"]), strict=True):
        assert raw["total_time_ms"] * 1000 == pytest.approx(segment["modeled_us"])


@pytest.mark.needs_db
def test_missing_profile_rows_use_estimates_or_mark_the_total_incomplete(query, tmp_path):
    if not PROFILE_DB.is_file():
        pytest.skip("H200 profile.db is absent")
    predict, out = query
    db = tmp_path / "profile.db"
    shutil.copyfile(PROFILE_DB, db)
    with sqlite3.connect(db) as conn:
        conn.execute("DELETE FROM single_gemm WHERE gpu_name = ?", ("NVIDIA H200",))
        conn.execute("DELETE FROM q_kv_rms_norm WHERE gpu_name = ?", ("NVIDIA H200",))

    predict([_case(3, [127])], db=db)
    [row] = json.loads((out / "prediction.afd.json").read_text())["records"]
    costs = row["before_ffn"]
    gemms = [leaf for leaf in costs["leaves"] if leaf["kind"] == "single_gemm"]
    assert gemms and all(leaf["source"] == "analytic" and leaf["time_us"] > 2 for leaf in gemms)
    missing = _leaf(costs, "q_kv_rms_norm")
    assert missing["source"] == "missing" and missing["time_us"] is None
    assert costs["missing_leaves"] == [missing["name"]]
    assert costs["time_us"] is None and costs["modeled_us"] > 0


@pytest.mark.parametrize("case, error", [
    (_case(2, [128, 4096], padding_rows=2, projection_rows=2), "projection_rows"),
    (_case(2, [128, 4096], valid_rows=1), "valid_rows"),
    (_case(43, [128]), "outside Flash-0731"),
    (_case(3, [127], conditions={"c128_boundary": False}), "conflicts"),
    ({"layer": 2, "groups": []}, "requires one attention group"),
    ({"layer": 2, "groups": [{"prefill_chunk_pairs": [[0, 5]]}]}, "decode-only"),
])
def test_structure_rejects_invalid_cases(query, case, error):
    predict, out = query
    result = predict([case], "--structure", check=False)
    assert result.returncode != 0
    assert error in result.stderr
    assert not out.exists()
