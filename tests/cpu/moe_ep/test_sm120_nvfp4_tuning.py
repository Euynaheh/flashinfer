"""CPU unit tests for SM120 NVFP4 CuTeDSL offline tuning & knob cache."""

from __future__ import annotations

import importlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from flashinfer.moe_ep import tune
from flashinfer.moe_ep.backends.mega.kernel.sm120.nvfp4_nvfp4_bf16_cutedsl import (
    knob_cache,
)
from flashinfer.moe_ep.backends.mega.kernel.sm120.nvfp4_nvfp4_bf16_cutedsl import (
    tuner as sm120_nvfp4_tuner,
)
from flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl import (
    MegaMoESm120Nvfp4Config,
    bootstrap_paths,
)
from flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl.runtime import (
    MegaMoESm120Nvfp4Frontend,
    plan_p2p_split_buckets,
)


def _ensure_vendored():
    bootstrap_paths()
    return importlib.import_module("moe_sm120_nvfp4_split.tuning_space")


def test_nvfp4_knob_cache_roundtrip_and_regime_isolation(tmp_path):
    cache_file = str(tmp_path / "knob_cache.json")
    topo = knob_cache.topology_key(
        world_size=8,
        same_numa_peers=3,
        cross_numa_peers=4,
        num_hosts=1,
        p2p_domain_size=4,
        num_sms=110,
        sm_min_partition=2,
        sm_partition_alignment=2,
    )
    knobs = {
        "comm_backend": "gin",
        "k1_tile": (128, 128, 128),
        "k2_tile": (128, 64, 128),
        "k1_stages": 3,
        "k2_stages": 3,
        "k1_sms": 36,
        "k2_sms": 74,
        "k2_warps": 8,
        "rank_local_combine": True,
    }
    knob_cache.record_knobs(
        device_name="NVIDIA RTX PRO 5000",
        world_size=8,
        hidden_size=4096,
        intermediate_size=1024,
        num_experts=256,
        top_k=8,
        max_tokens_per_rank=64,
        topology=topo,
        knobs=knobs,
        latency_us=380.2,
        path=cache_file,
    )

    loaded = knob_cache.lookup_knobs(
        device_name="NVIDIA RTX PRO 5000",
        world_size=8,
        hidden_size=4096,
        intermediate_size=1024,
        num_experts=256,
        top_k=8,
        max_tokens_per_rank=64,
        topology=topo,
        path=cache_file,
    )
    assert loaded == knobs
    assert isinstance(loaded["k1_tile"], tuple)

    # Decode entry (64) must not match prefill bucket (1024).
    assert (
        knob_cache.lookup_knobs(
            device_name="NVIDIA RTX PRO 5000",
            world_size=8,
            hidden_size=4096,
            intermediate_size=1024,
            num_experts=256,
            top_k=8,
            max_tokens_per_rank=1024,
            topology=topo,
            path=cache_file,
        )
        is None
    )


def test_nvfp4_knob_cache_preserves_other_backend_entries(tmp_path):
    cache_file = tmp_path / "shared_cache.json"
    other = {
        "dtype": "nvfp4",
        "device": "NVIDIA B200",
        "world_size": 8,
        "hidden_size": 7168,
        "intermediate_size": 2048,
        "num_experts": 256,
        "top_k": 8,
        "max_tokens": 64,
        "knobs": {"k1_sms": 64},
    }
    cache_file.write_text(
        json.dumps({"version": 2, "entries": [other]}),
        encoding="utf-8",
    )
    topo = knob_cache.topology_key(
        world_size=4, same_numa_peers=3, cross_numa_peers=0, num_sms=110
    )
    knob_cache.record_knobs(
        device_name="NVIDIA RTX PRO 5000",
        world_size=4,
        hidden_size=4096,
        intermediate_size=1024,
        num_experts=128,
        top_k=8,
        max_tokens_per_rank=32,
        topology=topo,
        knobs={"k1_sms": 36, "k2_sms": 74},
        path=str(cache_file),
    )
    saved = json.loads(cache_file.read_text(encoding="utf-8"))
    assert len(saved["entries"]) == 2
    assert any(e["dtype"] == "nvfp4" for e in saved["entries"])
    assert any(e["dtype"] == knob_cache.DTYPE for e in saved["entries"])


def test_nvfp4_frontend_precedence_and_stale_cache_handling():
    _ensure_vendored()
    topo = SimpleNamespace(same_numa_peer_count=3, cross_numa_peer_count=4)
    cfg = MegaMoESm120Nvfp4Config(
        rank=0,
        world_size=8,
        max_tokens_per_rank=64,
        num_topk=8,
        num_total_experts=256,
        hidden=4096,
        intermediate=1024,
        knobs={"k1_sms": 44},
    )
    ws = SimpleNamespace(
        config=cfg,
        _topology=topo,
        _cached_knobs={
            64: {
                "k1_sms": 36,
                "k2_sms": 74,
                "k2_warps": 8,
                "rank_local_combine": True,
                "bogus_stale_knob": 123,
            }
        },
        _bucket_backends={},
    )
    frontend = MegaMoESm120Nvfp4Frontend(ws, compile_bucket=64)
    ov = frontend._heuristic_overrides(p2p_split=False)
    assert ov.k1_sms == 44
    assert ov.k2_sms == 74
    assert ov.k2_warps == 8
    assert ov.rank_local_combine is True

    # Under p2p_split, cached rank_local_combine=True is safely cleared.
    ov_split = frontend._heuristic_overrides(p2p_split=True)
    assert ov_split.rank_local_combine is False
    assert ov_split.comm_backend == "p2p_direct"

    # Unknown explicit knob still raises ValueError.
    bad_cfg = MegaMoESm120Nvfp4Config(
        rank=0,
        world_size=8,
        max_tokens_per_rank=64,
        num_topk=8,
        num_total_experts=256,
        hidden=4096,
        intermediate=1024,
        knobs={"not_a_real_knob": 1},
    )
    bad_ws = SimpleNamespace(
        config=bad_cfg, _topology=topo, _cached_knobs={}, _bucket_backends={}
    )
    with pytest.raises(ValueError, match="unknown SM120 NVFP4 tuning knobs"):
        MegaMoESm120Nvfp4Frontend(bad_ws, compile_bucket=64)._heuristic_overrides()


def test_plan_p2p_split_buckets_respects_cached_comm_backend(monkeypatch):
    _ensure_vendored()
    monkeypatch.delenv("MEGA_NO_DIST", raising=False)
    topo = SimpleNamespace(
        same_numa_peer_count=3,
        cross_numa_peer_count=4,
        peer_numa_distance={0: 0, 1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1, 7: 1},
    )
    cfg = MegaMoESm120Nvfp4Config(
        rank=0,
        world_size=8,
        max_tokens_per_rank=128,
        num_topk=8,
        num_total_experts=256,
        hidden=4096,
        intermediate=1024,
        knobs=None,
    )
    with (
        patch(
            "moe_sm120_nvfp4_split.runtime.green_context.query_sm_resource_info",
            return_value=(110, 2, 2),
        ),
        patch(
            "moe_sm120_nvfp4_split.transport.shadow.ShadowLayout.from_topology",
            return_value=SimpleNamespace(num_cross=4),
        ),
        patch(
            "flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl.runtime.ep_layout",
            return_value=(1, 4),
        ),
    ):
        chosen = plan_p2p_split_buckets(
            cfg,
            topo,
            [16, 64],
            cached_knobs={
                16: {"comm_backend": "p2p_split"},
                64: {"comm_backend": "gin"},
            },
        )
    assert chosen == {16}


def test_nvfp4_candidates_and_tune_cli_dispatch():
    ts = _ensure_vendored()
    cands = ts.flashinfer_candidates(
        tokens=64,
        ep=8,
        n_cross=4,
        experts_per_rank=32,
        num_sms=110,
    )
    assert len(cands) >= 2
    assert cands[0] == ("default", {})

    captured = {}

    def fake_run(args):
        captured["dtype"] = args.dtype
        captured["arch"] = args.arch
        captured["routes"] = args.routes
        captured["cold_l2"] = args.cold_l2
        return 0

    with patch.object(sm120_nvfp4_tuner, "run_tuning", side_effect=fake_run):
        rc = tune.main(
            [
                "--dtype",
                "sm120_nvfp4_cutedsl",
                "--arch",
                "sm120",
                "--routes",
                "balanced",
                "--no-cold-l2",
                "--hidden",
                "4096",
                "--intermediate",
                "1024",
                "--num-experts",
                "256",
                "--topk",
                "8",
                "--max-tokens",
                "16",
                "64",
            ]
        )
    assert rc == 0
    assert captured == {
        "dtype": "sm120_nvfp4_cutedsl",
        "arch": "sm120",
        "routes": "balanced",
        "cold_l2": False,
    }

    assert (
        tune.main(
            [
                "--dtype",
                "sm120_nvfp4_cutedsl",
                "--arch",
                "sm100",
                "--hidden",
                "4096",
                "--intermediate",
                "1024",
                "--num-experts",
                "256",
                "--topk",
                "8",
                "--max-tokens",
                "16",
            ]
        )
        == 2
    )
    assert (
        tune.main(
            [
                "--dtype",
                "nvfp4",
                "--arch",
                "sm120",
                "--hidden",
                "4096",
                "--intermediate",
                "1024",
                "--num-experts",
                "256",
                "--topk",
                "8",
                "--max-tokens",
                "16",
            ]
        )
        == 2
    )
