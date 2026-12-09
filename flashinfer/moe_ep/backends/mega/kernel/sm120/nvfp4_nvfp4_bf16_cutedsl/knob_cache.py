"""Persistent offline-tuned knob cache for SM120 NVFP4 CuTeDSL MegaMoE.

Shares the ``FLASHINFER_MOE_EP_KNOB_CACHE`` file format (``KNOB_CACHE_VERSION``)
with SM100/SM107/SM90/SM120-W4A8 tuners while keeping entries isolated under
``dtype = "sm120_nvfp4_cutedsl"`` and the discovered EP/NUMA/SM topology string.
"""

from __future__ import annotations

import datetime
import json
import os
import tempfile
import warnings
from typing import Any, Mapping, Optional

import torch

from ......core.tuning import KNOB_CACHE_VERSION, select_token_entries

DTYPE = "sm120_nvfp4_cutedsl"
DECODE_MAX_TOKENS = 256
_TUPLE_KNOB_FIELDS = frozenset({"k1_tile", "k2_tile"})
_SKIP_CACHE_ENV = "FLASHINFER_SM120_NVFP4_DISABLE_KNOB_CACHE"


def knob_cache_path() -> Optional[str]:
    """Resolved knob-cache file path, or ``None`` when the cache is disabled."""
    raw = os.environ.get("FLASHINFER_MOE_EP_KNOB_CACHE", "")
    if raw.strip().lower() in ("0", "off", "none", "disable", "disabled"):
        return None
    if raw:
        return os.path.expanduser(raw)
    return os.path.expanduser("~/.cache/flashinfer/moe_ep_knob_cache.json")


def _normalize_loaded_knobs(knobs: Mapping[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in knobs.items():
        if key in _TUPLE_KNOB_FIELDS and isinstance(value, list):
            normalized[key] = tuple(int(v) for v in value)
        else:
            normalized[key] = value
    return normalized


def _serialize_knobs(knobs: Mapping[str, Any]) -> dict[str, Any]:
    serialized: dict[str, Any] = {}
    for key, value in knobs.items():
        if value is None:
            continue
        serialized[key] = list(value) if isinstance(value, tuple) else value
    return serialized


def _load_entries(path: str) -> list[dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return []
    except (json.JSONDecodeError, OSError) as exc:
        warnings.warn(
            f"[moe_ep-knob-cache] unreadable cache {path!r} ({exc}); ignoring it.",
            RuntimeWarning,
            stacklevel=3,
        )
        return []
    if not isinstance(data, dict) or data.get("version") != KNOB_CACHE_VERSION:
        return []
    entries = data.get("entries")
    return list(entries) if isinstance(entries, list) else []


def _save_entries(path: str, entries: list[dict[str, Any]]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".moe_ep_knob_cache.", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(
                {"version": KNOB_CACHE_VERSION, "entries": entries},
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def topology_key(
    *,
    world_size: int,
    same_numa_peers: int,
    cross_numa_peers: int,
    num_hosts: int = 1,
    p2p_domain_size: Optional[int] = None,
    num_sms: int = 0,
    sm_min_partition: int = 0,
    sm_partition_alignment: int = 0,
) -> str:
    """Stable topology discriminator for SM120 NVFP4 knob-cache entries."""
    domain = world_size if p2p_domain_size is None else int(p2p_domain_size)
    return (
        f"ep{int(world_size)}_{int(num_hosts)}h_d{domain}"
        f"_same{int(same_numa_peers)}_cross{int(cross_numa_peers)}"
        f"_sms{int(num_sms)}_{int(sm_min_partition)}_{int(sm_partition_alignment)}"
    )


def _regime_tag(tokens_per_rank: int) -> str:
    return "decode" if int(tokens_per_rank) <= DECODE_MAX_TOKENS else "prefill"


def _matching_entries(
    entries: list[dict[str, Any]],
    *,
    device_name: str,
    world_size: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    topology: str,
) -> list[dict[str, Any]]:
    matched: list[dict[str, Any]] = []
    for entry in entries:
        if entry.get("dtype") != DTYPE:
            continue
        if entry.get("device") != device_name:
            continue
        if entry.get("world_size") != int(world_size):
            continue
        if entry.get("hidden") != int(hidden_size):
            continue
        if entry.get("intermediate") != int(intermediate_size):
            continue
        if entry.get("num_experts") != int(num_experts):
            continue
        if entry.get("topk") != int(top_k):
            continue
        if entry.get("topology") != topology:
            continue
        if isinstance(entry.get("knobs"), dict) and isinstance(entry.get("max_tokens"), int):
            matched.append(entry)
    return matched


def lookup_knobs(
    *,
    device_name: str,
    world_size: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    max_tokens_per_rank: int,
    topology: str,
    live_tokens: Optional[int] = None,
    path: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Return cached shim knobs for one SM120 NVFP4 workload bucket, or ``None``.

    Decode (``<= 256`` tokens/rank) and prefill (``> 256`` tokens/rank) entries
    are never cross-matched.
    """
    if os.environ.get(_SKIP_CACHE_ENV) == "1":
        return None
    resolved_path = knob_cache_path() if path is None else path
    if not resolved_path:
        return None
    entries = _matching_entries(
        _load_entries(resolved_path),
        device_name=device_name,
        world_size=world_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
        topology=topology,
    )
    if not entries:
        return None
    want_regime = _regime_tag(max_tokens_per_rank)
    same_regime = [
        entry
        for entry in entries
        if _regime_tag(int(entry["max_tokens"])) == want_regime
    ]
    if not same_regime:
        return None
    selected = select_token_entries(
        same_regime,
        int(max_tokens_per_rank),
        live_tokens=live_tokens,
    )
    if not selected:
        return None
    # Prefer the nearest capacity >= max_tokens_per_rank, else largest smaller capacity.
    exact = [e for e in selected if e["max_tokens"] == int(max_tokens_per_rank)]
    if exact:
        return _normalize_loaded_knobs(exact[-1]["knobs"])
    ge = [e for e in selected if e["max_tokens"] >= int(max_tokens_per_rank)]
    chosen = min(ge, key=lambda e: e["max_tokens"]) if ge else max(
        selected, key=lambda e: e["max_tokens"]
    )
    return _normalize_loaded_knobs(chosen["knobs"])


def resolve_bucket_knobs(
    *,
    buckets: list[int],
    device_name: str,
    world_size: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    topology: str,
    control_group: Any = None,
    rank: int = 0,
    path: Optional[str] = None,
) -> dict[int, dict[str, Any]]:
    """Read cached knobs on rank 0 once and broadcast them to all EP ranks."""
    import torch.distributed as dist

    resolved: dict[int, dict[str, Any]] = {}
    dist_ready = dist.is_available() and dist.is_initialized() and world_size > 1
    if not dist_ready or rank == 0:
        for bucket in buckets:
            knobs = lookup_knobs(
                device_name=device_name,
                world_size=world_size,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                num_experts=num_experts,
                top_k=top_k,
                max_tokens_per_rank=int(bucket),
                topology=topology,
                        path=path,
            )
            if knobs:
                resolved[int(bucket)] = knobs
    if dist_ready:
        payload: list[Any] = [resolved]
        dist.broadcast_object_list(payload, src=0, group=control_group)
        resolved = {int(k): _normalize_loaded_knobs(v) for k, v in payload[0].items()}
    return resolved


def record_knobs(
    *,
    device_name: str,
    world_size: int,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    max_tokens_per_rank: int,
    topology: str,
    knobs: Mapping[str, Any],
    latency_us: Optional[float] = None,
    live_tokens: Optional[int] = None,
    routes: Optional[list[str]] = None,
    path: Optional[str] = None,
) -> str:
    """Atomically upsert one SM120 NVFP4 entry into ``FLASHINFER_MOE_EP_KNOB_CACHE``."""
    resolved_path = knob_cache_path() if path is None else path
    if not resolved_path:
        raise ValueError(
            "No knob cache path resolved; set FLASHINFER_MOE_EP_KNOB_CACHE"
        )
    entries = _load_entries(resolved_path)
    target_live = int(max_tokens_per_rank if live_tokens is None else live_tokens)
    new_entry: dict[str, Any] = {
        "dtype": DTYPE,
        "device": device_name,
        "world_size": int(world_size),
        "hidden": int(hidden_size),
        "intermediate": int(intermediate_size),
        "num_experts": int(num_experts),
        "topk": int(top_k),
        "max_tokens": int(max_tokens_per_rank),
        "live_tokens": target_live,
        "topology": topology,
        "knobs": _serialize_knobs(knobs),
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    if latency_us is not None:
        new_entry["latency_us"] = round(float(latency_us), 3)
    if routes:
        new_entry["routes"] = list(routes)

    def _same_key(existing: Mapping[str, Any]) -> bool:
        return (
            existing.get("dtype") == DTYPE
            and existing.get("device") == device_name
            and existing.get("world_size") == int(world_size)
            and existing.get("hidden") == int(hidden_size)
            and existing.get("intermediate") == int(intermediate_size)
            and existing.get("num_experts") == int(num_experts)
            and existing.get("topk") == int(top_k)
            and existing.get("max_tokens") == int(max_tokens_per_rank)
            and int(existing.get("live_tokens", existing.get("max_tokens", -1)))
            == target_live
            and existing.get("topology") == topology
        )

    replaced = False
    for idx, existing in enumerate(entries):
        if _same_key(existing):
            entries[idx] = new_entry
            replaced = True
            break
    if not replaced:
        entries.append(new_entry)

    _save_entries(resolved_path, entries)
    return resolved_path


def current_device_name() -> str:
    if torch.cuda.is_available():
        return str(torch.cuda.get_device_name(torch.cuda.current_device()))
    return "cpu"


__all__ = [
    "DECODE_MAX_TOKENS",
    "DTYPE",
    "current_device_name",
    "knob_cache_path",
    "lookup_knobs",
    "record_knobs",
    "resolve_bucket_knobs",
    "topology_key",
]
