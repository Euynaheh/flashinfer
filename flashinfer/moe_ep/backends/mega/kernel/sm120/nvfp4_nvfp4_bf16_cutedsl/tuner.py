"""Offline tuning driver for the SM120 CuTeDSL NVFP4 x NVFP4 MegaMoE backend.

Launched via::

    torchrun --nproc_per_node=8 -m flashinfer.moe_ep.tune \\
        --dtype sm120_nvfp4_cutedsl --arch sm120 \\
        --hidden 4096 --intermediate 1024 --num-experts 256 --topk 8 \\
        --max-tokens 16 64 256 1024

Evaluates candidates from ``moe_sm120_nvfp4_split.tuning_space`` through the
production ``MoEEpLayer`` / ``Sm120Nvfp4Nvfp4CutedslMegaKernelBackend`` path
(zero ``mega_runner`` imports), times both balanced and power-law routing under
cold-L2 flushes, aggregates rank-max median latency geometrically across routes,
and persists the winning knob dictionary into ``FLASHINFER_MOE_EP_KNOB_CACHE``.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import sys
import time
from typing import Any, Mapping, Optional

import torch

from ...... import (
    BootstrapConfig,
    FleetParams,
    MegaConfig,
    MoEEpLayer,
    MoEEpTensors,
    MoEWeightPack,
)
from .config import Sm120_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig
from .knob_cache import (
    _SKIP_CACHE_ENV,
    current_device_name,
    knob_cache_path,
    record_knobs,
    topology_key,
)

DEFAULT_ROUTES = ("balanced", "power_law")
_L2_FLUSH_BYTES = 128 * 1024 * 1024


def _parse_routes(raw: Optional[str]) -> list[str]:
    if not raw:
        return list(DEFAULT_ROUTES)
    routes = [part.strip() for part in raw.split(",") if part.strip()]
    valid = {"balanced", "power_law"}
    unknown = [r for r in routes if r not in valid]
    if unknown:
        raise ValueError(
            f"unknown SM120 tuning routes: {unknown} (expected {sorted(valid)})"
        )
    return routes or list(DEFAULT_ROUTES)


def _build_routing_tensors(
    *,
    num_tokens: int,
    top_k: int,
    num_experts: int,
    route: str,
    rank: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic balanced or power-law (Zipf) routing tensors."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 997 * int(rank) + (0 if route == "balanced" else 17))
    if route == "balanced":
        flat = (
            torch.arange(num_tokens * top_k, dtype=torch.int64)
            + int(rank) * top_k
        ) % int(num_experts)
        topk_ids = flat.view(num_tokens, top_k).contiguous()
    elif route == "power_law":
        ranks = torch.arange(1, num_experts + 1, dtype=torch.float64)
        probs = ranks.pow(-0.85)
        probs /= probs.sum()
        samples = torch.multinomial(
            probs.expand(num_tokens, -1),
            num_samples=top_k,
            replacement=False,
            generator=gen,
        )
        topk_ids = samples.to(torch.int64).contiguous()
    else:
        raise ValueError(f"unsupported route: {route!r}")
    weights = torch.full((num_tokens, top_k), 1.0 / float(top_k), dtype=torch.float32)
    return topk_ids.to(device=device), weights.to(device=device)


def _make_synthetic_weights(
    *,
    local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    device: torch.device,
) -> MoEWeightPack:
    """Create minimal valid NVFP4 weights and FP8 block scales on ``device``."""
    from flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl import (
        FP4_DTYPE,
        SCALE_DTYPE,
    )

    w13 = torch.zeros(
        (local_experts, 2 * intermediate_size, hidden_size // 2),
        dtype=FP4_DTYPE,
        device=device,
    )
    w2 = torch.zeros(
        (local_experts, hidden_size, intermediate_size // 2),
        dtype=FP4_DTYPE,
        device=device,
    )
    w13_scale = torch.ones(
        (local_experts, 2 * intermediate_size, hidden_size // 16),
        dtype=SCALE_DTYPE,
        device=device,
    )
    w2_scale = torch.ones(
        (local_experts, hidden_size, intermediate_size // 16),
        dtype=SCALE_DTYPE,
        device=device,
    )
    return MoEWeightPack(
        w13=w13,
        w2=w2,
        w13_scale=w13_scale,
        w2_scale=w2_scale,
    )


def _make_route_inputs(
    *,
    num_tokens: int,
    hidden_size: int,
    num_experts: int,
    top_k: int,
    routes: list[str],
    rank: int,
    seed: int,
    device: torch.device,
) -> dict[str, MoEEpTensors]:
    """Create BF16 activations and routing tensors for each requested route."""
    gen = torch.Generator(device="cpu").manual_seed(7919 + int(seed) * 131 + int(rank))
    hidden_states = (
        torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, generator=gen)
        * 0.125
    ).to(device=device)
    out: dict[str, MoEEpTensors] = {}
    for route in routes:
        topk_ids, topk_weights = _build_routing_tensors(
            num_tokens=num_tokens,
            top_k=top_k,
            num_experts=num_experts,
            route=route,
            rank=rank,
            seed=seed,
            device=device,
        )
        out[route] = MoEEpTensors(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
    return out


def _discover_topology_info(
    *,
    rank: int,
    world_size: int,
    control_group: Any,
) -> tuple[str, dict[str, int]]:
    from flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl import (
        bootstrap_paths,
    )
    from flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl.comm import _no_dist
    from flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl.topology import (
        discover_gpu_topology,
        ep_layout,
        gather_ep_transport_topology,
    )

    bootstrap_paths()
    from moe_sm120_nvfp4_split.runtime.green_context import query_sm_resource_info

    num_sms, minimum, alignment = query_sm_resource_info()
    if _no_dist() or world_size <= 1:
        topo_info = {
            "world_size": world_size,
            "same_numa_peers": 0,
            "cross_numa_peers": 0,
            "num_hosts": 1,
            "p2p_domain_size": 1,
            "num_sms": num_sms,
            "sm_min_partition": minimum,
            "sm_partition_alignment": alignment,
        }
    else:
        topology = gather_ep_transport_topology(
            discover_gpu_topology(torch.cuda.current_device(), rank),
            ep_rank=rank,
            ep_control_group=control_group,
        )
        num_hosts, p2p_domain_size = ep_layout(topology)
        topo_info = {
            "world_size": world_size,
            "same_numa_peers": int(topology.same_numa_peer_count),
            "cross_numa_peers": int(topology.cross_numa_peer_count),
            "num_hosts": int(num_hosts),
            "p2p_domain_size": int(p2p_domain_size),
            "num_sms": int(num_sms),
            "sm_min_partition": int(minimum),
            "sm_partition_alignment": int(alignment),
        }
    return topology_key(**topo_info), topo_info


def _hybrid_sm_split_ok() -> bool:
    try:
        from flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl import (
            bootstrap_paths,
        )

        bootstrap_paths()
        from moe_sm120_nvfp4_split.runtime.driver_caps import (
            hybrid_sm_split_available,
        )

        return bool(hybrid_sm_split_available())
    except Exception:
        return False


def _generate_candidates(
    *,
    tokens_per_rank: int,
    experts_per_rank: int,
    topo_info: Mapping[str, int],
    hybrid_ok: bool,
    base_knobs: Optional[Mapping[str, Any]],
    max_candidates: Optional[int],
) -> list[tuple[str, dict[str, Any]]]:
    from flashinfer.moe_ep.shims.sm120.nvfp4_split_cutedsl import (
        bootstrap_paths,
    )

    bootstrap_paths()
    from moe_sm120_nvfp4_split.tuning_space import flashinfer_candidates

    import dataclasses
    from moe_sm120_nvfp4_split.heuristic import MegaMoEHeuristicOverrides

    allowed_fields = {f.name for f in dataclasses.fields(MegaMoEHeuristicOverrides)}
    candidates = flashinfer_candidates(
        tokens=int(tokens_per_rank),
        ep=int(topo_info["world_size"]),
        n_cross=int(topo_info["cross_numa_peers"]),
        experts_per_rank=int(experts_per_rank),
        num_sms=int(topo_info["num_sms"]),
        sm_min_partition=int(topo_info["sm_min_partition"]),
        sm_partition_alignment=int(topo_info["sm_partition_alignment"]),
        hybrid_ok=hybrid_ok,
        allowed_fields=allowed_fields,
    )
    if base_knobs:
        merged: list[tuple[str, dict[str, Any]]] = []
        seen: set[str] = set()
        for label, knobs in candidates:
            combined = dict(base_knobs)
            combined.update(knobs)
            key = json.dumps(combined, sort_keys=True)
            if key not in seen:
                seen.add(key)
                merged.append((label, combined))
        candidates = merged
    if max_candidates is not None and max_candidates > 0:
        candidates = candidates[:max_candidates]
    return candidates


def _time_candidate(
    *,
    bootstrap: BootstrapConfig,
    fleet_params: FleetParams,
    kernel_config: Sm120_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig,
    weights: MoEWeightPack,
    route_inputs: dict[str, MoEEpTensors],
    warmup_iters: int,
    timed_iters: int,
    cold_l2: bool,
    l2_buf: Optional[torch.Tensor],
    dist_ready: bool,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    """Build a ``MoEEpLayer`` for one candidate, validate finiteness, and time routes."""
    import torch.distributed as dist

    layer = MoEEpLayer(
        bootstrap=bootstrap,
        fleet_params=fleet_params,
        weights=weights,
        backend=MegaConfig(megakernel=kernel_config),
    )
    route_medians: dict[str, float] = {}
    try:
        for route, tensors in route_inputs.items():
            out = None
            for _ in range(max(1, int(warmup_iters))):
                out = layer.forward(tensors)
            torch.cuda.synchronize()
            if out is None or not bool(torch.isfinite(out).all().item()):
                raise RuntimeError(f"non-finite output detected on route={route}")

            starts = [torch.cuda.Event(enable_timing=True) for _ in range(timed_iters)]
            ends = [torch.cuda.Event(enable_timing=True) for _ in range(timed_iters)]
            for idx in range(timed_iters):
                if cold_l2 and l2_buf is not None:
                    l2_buf.zero_()
                if dist_ready:
                    dist.barrier()
                starts[idx].record()
                layer.forward(tensors)
                ends[idx].record()
            torch.cuda.synchronize()
            samples_us = sorted(
                s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)
            )
            local_median = samples_us[len(samples_us) // 2]
            if dist_ready:
                t = torch.tensor([local_median], dtype=torch.float64, device=device)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                route_medians[route] = float(t.item())
            else:
                route_medians[route] = float(local_median)
    finally:
        with contextlib.suppress(Exception):
            layer.destroy()
        gc.collect()
        torch.cuda.empty_cache()

    geo_mean = math.exp(
        sum(math.log(max(v, 1e-6)) for v in route_medians.values())
        / max(1, len(route_medians))
    )
    return geo_mean, route_medians


def _export_tuned_table_json(
    export_path: str,
    *,
    args: argparse.Namespace,
    topo_key: str,
    topo_info: Mapping[str, int],
    device_name: str,
    results: list[dict[str, Any]],
) -> None:
    payload = {
        "schema": "sm120_nvfp4_flashinfer_tune_export_v1",
        "dtype": "sm120_nvfp4_cutedsl",
        "device": device_name,
        "topology": topo_key,
        "topology_info": dict(topo_info),
        "shape": {
            "hidden": int(args.hidden),
            "intermediate": int(args.intermediate),
            "num_experts": int(args.num_experts),
            "topk": int(args.topk),
        },
        "entries": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(export_path)), exist_ok=True)
    tmp_path = f"{export_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    os.replace(tmp_path, export_path)


def run_tuning(args: argparse.Namespace) -> int:
    """Tune SM120 NVFP4 CuTeDSL MegaMoE across requested token buckets."""
    import torch.distributed as dist

    no_dist = os.environ.get("MEGA_NO_DIST") == "1"
    dist_initialized_here = False
    if no_dist:
        rank = 0
        local_rank = 0
        world_size = 1
    else:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        rank = int(os.environ.get("RANK", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        if world_size > 1 and not dist.is_initialized():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
            dist_initialized_here = True
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    device = (
        torch.device("cuda", local_rank)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    dist_ready = dist.is_available() and dist.is_initialized() and world_size > 1

    routes = _parse_routes(getattr(args, "routes", None))
    cold_l2 = bool(getattr(args, "cold_l2", True))
    base_knobs = (
        json.loads(args.base_knobs) if getattr(args, "base_knobs", None) else None
    )
    input_norm_const = float(getattr(args, "input_norm_const", 1.0))

    if args.num_experts % world_size != 0:
        if rank == 0:
            print(
                f"--num-experts ({args.num_experts}) must be divisible by world_size ({world_size})",
                file=sys.stderr,
            )
        return 2

    local_experts = args.num_experts // world_size
    weights = _make_synthetic_weights(
        local_experts=local_experts,
        hidden_size=args.hidden,
        intermediate_size=args.intermediate,
        device=device,
    )
    l2_buf = (
        torch.empty(_L2_FLUSH_BYTES, dtype=torch.uint8, device=device)
        if cold_l2 and device.type == "cuda"
        else None
    )

    topo_key, topo_info = _discover_topology_info(
        rank=rank,
        world_size=world_size,
        control_group=None,
    )
    device_name = current_device_name()
    hybrid_ok = _hybrid_sm_split_ok()
    dest_cache = knob_cache_path()
    exported_results: list[dict[str, Any]] = []

    if rank == 0:
        print(
            f"[sm120_nvfp4_cutedsl tune] device={device_name!r} topology={topo_key} "
            f"hybrid_ok={hybrid_ok} "
            f"shape=({args.hidden},{args.intermediate},{args.topk},{args.num_experts}) "
            f"routes={routes} cold_l2={cold_l2} cache={dest_cache}",
            flush=True,
        )

    prev_skip = os.environ.get(_SKIP_CACHE_ENV)
    os.environ[_SKIP_CACHE_ENV] = "1"
    try:
        for max_tokens in args.max_tokens:
            live_tokens = (
                int(args.live_tokens)
                if getattr(args, "live_tokens", None) is not None
                else int(max_tokens)
            )
            candidates = _generate_candidates(
                tokens_per_rank=live_tokens,
                experts_per_rank=local_experts,
                topo_info=topo_info,
                        hybrid_ok=hybrid_ok,
                base_knobs=base_knobs,
                max_candidates=getattr(args, "max_candidates", None),
            )
            if not candidates:
                if rank == 0:
                    print(
                        f"[sm120_nvfp4_cutedsl tune] T={max_tokens}: no valid candidates",
                        file=sys.stderr,
                    )
                continue

            route_inputs = _make_route_inputs(
                num_tokens=live_tokens,
                hidden_size=args.hidden,
                num_experts=args.num_experts,
                top_k=args.topk,
                routes=routes,
                rank=rank,
                seed=args.seed,
                device=device,
            )
            bootstrap = BootstrapConfig(
                rank=rank,
                world_size=world_size,
            )
            fleet_params = FleetParams(
                max_tokens_per_rank=int(max_tokens),
                token_hidden_size=int(args.hidden),
                num_experts=int(args.num_experts),
            )

            best_label: Optional[str] = None
            best_knobs: Optional[dict[str, Any]] = None
            best_us: float = float("inf")
            best_routes: dict[str, float] = {}

            for idx, (label, knobs) in enumerate(candidates, start=1):
                t0 = time.monotonic()
                kcfg = Sm120_Nvfp4_Nvfp4_Bf16_Cutedsl_MegaMoeConfig(
                    intermediate_size=int(args.intermediate),
                    top_k=int(args.topk),
                    gate_up_clamp=getattr(args, "gate_up_clamp", None),
                    input_norm_const=input_norm_const,
                                knobs=dict(knobs) or None,
                )
                err_msg: Optional[str] = None
                geo_us = float("inf")
                route_medians: dict[str, float] = {}
                try:
                    geo_us, route_medians = _time_candidate(
                        bootstrap=bootstrap,
                        fleet_params=fleet_params,
                        kernel_config=kcfg,
                        weights=weights,
                        route_inputs=route_inputs,
                        warmup_iters=int(args.warmup_iters),
                        timed_iters=int(args.timed_iters),
                        cold_l2=cold_l2,
                        l2_buf=l2_buf,
                        dist_ready=dist_ready,
                        device=device,
                    )
                except Exception as exc:  # noqa: BLE001
                    err_msg = f"{type(exc).__name__}: {exc}"

                if dist_ready:
                    failed_flag = torch.tensor(
                        [1 if err_msg is not None else 0],
                        dtype=torch.int32,
                        device=device,
                    )
                    dist.all_reduce(failed_flag, op=dist.ReduceOp.MAX)
                    if int(failed_flag.item()) > 0 and err_msg is None:
                        err_msg = "peer rank failure"

                if rank == 0:
                    elapsed = time.monotonic() - t0
                    if err_msg is not None:
                        print(
                            f"  [T={max_tokens} {idx}/{len(candidates)}] {label}: FAIL ({err_msg}) [{elapsed:.1f}s]",
                            flush=True,
                        )
                    else:
                        route_str = " ".join(
                            f"{r}={v:.1f}us" for r, v in route_medians.items()
                        )
                        marker = " *" if geo_us < best_us else ""
                        print(
                            f"  [T={max_tokens} {idx}/{len(candidates)}] {label}: "
                            f"geo={geo_us:.1f}us ({route_str}) [{elapsed:.1f}s]{marker}",
                            flush=True,
                        )
                if err_msg is None and geo_us < best_us:
                    best_us = geo_us
                    best_label = label
                    best_knobs = dict(knobs)
                    best_routes = dict(route_medians)

            if best_knobs is None:
                if rank == 0:
                    print(
                        f"[sm120_nvfp4_cutedsl tune] T={max_tokens}: ALL candidates failed",
                        file=sys.stderr,
                    )
                continue

            if rank == 0:
                written_path = record_knobs(
                    device_name=device_name,
                    world_size=world_size,
                    hidden_size=args.hidden,
                    intermediate_size=args.intermediate,
                    num_experts=args.num_experts,
                    top_k=args.topk,
                    max_tokens_per_rank=int(max_tokens),
                    live_tokens=live_tokens,
                    topology=topo_key,
                                knobs=best_knobs,
                    latency_us=best_us,
                    routes=routes,
                    path=dest_cache,
                )
                print(
                    f"[sm120_nvfp4_cutedsl tune] T={max_tokens} WINNER={best_label} "
                    f"geo={best_us:.1f}us -> {written_path}",
                    flush=True,
                )
                exported_results.append(
                    {
                        "max_tokens_per_rank": int(max_tokens),
                        "live_tokens": live_tokens,
                        "winner": best_label,
                        "latency_us": round(best_us, 3),
                        "route_medians_us": {
                            k: round(v, 3) for k, v in best_routes.items()
                        },
                        "knobs": {
                            k: list(v) if isinstance(v, tuple) else v
                            for k, v in best_knobs.items()
                        },
                    }
                )

        export_path = getattr(args, "export_tuned_table", None)
        if rank == 0 and export_path and exported_results:
            _export_tuned_table_json(
                export_path,
                args=args,
                topo_key=topo_key,
                topo_info=topo_info,
                device_name=device_name,
                results=exported_results,
            )
            print(
                f"[sm120_nvfp4_cutedsl tune] exported table -> {export_path}",
                flush=True,
            )
    finally:
        if prev_skip is None:
            os.environ.pop(_SKIP_CACHE_ENV, None)
        else:
            os.environ[_SKIP_CACHE_ENV] = prev_skip
        if dist_initialized_here and dist.is_initialized():
            dist.destroy_process_group()

    return 0


__all__ = ["DEFAULT_ROUTES", "run_tuning"]
