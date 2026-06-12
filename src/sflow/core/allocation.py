# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation-shaping helpers for the slurm backend.

Pure logic for the ``--force-segment`` and ``--force-single-ib-leaf`` CLI flags.
SLURM is reached only through an injected ``run`` callable so the module is
unit-testable without a cluster.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def compute_segment(gpu_counts: list[int], *, gpus_per_node: int) -> int:
    """Smallest segment (in nodes) that lets every worker tile cleanly.

    segment = LCM over workers of ceil(gpus_per_worker / gpus_per_node).
    Returns 1 when there are no GPU workers.
    """
    if gpus_per_node <= 0:
        raise ValueError(f"gpus_per_node must be > 0, got {gpus_per_node}")
    spans = [math.ceil(g / gpus_per_node) for g in gpu_counts if g and g > 0]
    if not spans:
        return 1
    return math.lcm(*spans)


def overprovision_nodes(needed: int, segment: int) -> tuple[int, int]:
    """Round ``needed`` up to a multiple of ``segment``.

    Returns (nodes_final, idle).
    """
    if segment <= 0:
        raise ValueError(f"segment must be > 0, got {segment}")
    final = math.ceil(needed / segment) * segment
    return final, final - needed


# ---------------------------------------------------------------------------
# IB-leaf discovery, cache, and constraint
# ---------------------------------------------------------------------------

DEFAULT_LEAF_PATTERN = r"ibcleaf[0-9][0-9-]*"


def _run_probe(cmd: list[str]) -> str:
    """Default subprocess runner: returns stdout, raising on failure.

    Patched in tests; the real callers shell out to scontrol.
    """
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise RuntimeError(
            f"`{' '.join(cmd)}` failed (exit {result.returncode}): "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    return result.stdout


def default_cache_dir() -> Path:
    """~/.cache/sflow/ib_leaves, overridable via SFLOW_CACHE_DIR."""
    base = os.environ.get("SFLOW_CACHE_DIR")
    root = Path(base) if base else Path.home() / ".cache" / "sflow"
    return root / "ib_leaves"


def slurm_cluster_name(*, run=None) -> str:
    """SLURM_CLUSTER_NAME env if set, else parse `scontrol show config`."""
    run = run or _run_probe
    env = os.environ.get("SLURM_CLUSTER_NAME")
    if env:
        return env.strip()
    out = run(["scontrol", "show", "config"])
    m = re.search(r"ClusterName\s*=\s*(\S+)", out)
    if not m:
        raise RuntimeError("could not determine SLURM cluster name from scontrol")
    return m.group(1)


def discover_ib_leaves(
    cluster: str,
    *,
    cache_dir: Path | None = None,
    pattern: str = DEFAULT_LEAF_PATTERN,
    refresh: bool = False,
    run=None,
) -> list[str]:
    """Return the sorted unique set of IB-leaf feature names on the cluster.

    Reads ``<cache_dir>/<cluster>.json`` when present and not ``refresh``;
    otherwise probes ``scontrol show node -o`` and writes the cache.
    """
    run = run or _run_probe
    cache_dir = cache_dir or default_cache_dir()
    cache_file = cache_dir / f"{cluster}.json"
    if not refresh and cache_file.exists():
        try:
            return list(json.loads(cache_file.read_text())["leaves"])
        except (json.JSONDecodeError, KeyError, OSError):
            # Corrupt/old-schema cache: treat as a miss and re-probe.
            pass

    out = run(["scontrol", "show", "node", "-o"])
    leaves = sorted(set(re.findall(pattern, out)))
    if not leaves:
        raise RuntimeError(
            f"probe found no {pattern!r} features on cluster {cluster!r}; "
            "pass --leaf-pattern if this cluster names IB leaves differently"
        )
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                {"leaves": leaves, "probed_at": datetime.now(timezone.utc).isoformat()},
                indent=2,
            )
        )
    except OSError:
        pass
    return leaves


def ib_leaf_constraint(leaves: list[str]) -> str:
    """Matching-OR feature constraint string: '[a|b|c]'."""
    if not leaves:
        raise ValueError("no IB-leaf features to build a constraint from")
    return "[" + "|".join(leaves) + "]"


def combine_constraints(existing: str | None, leaf: str) -> str:
    """AND-combine an existing --constraint value with the leaf constraint."""
    if not existing:
        return leaf
    return f"({existing})&{leaf}"
