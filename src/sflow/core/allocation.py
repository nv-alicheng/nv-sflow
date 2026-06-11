# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Allocation-shaping helpers for the slurm backend.

Pure logic for the ``--force-segment`` and ``--force-single-ib-leaf`` CLI flags.
SLURM is reached only through an injected ``run`` callable so the module is
unit-testable without a cluster.
"""

from __future__ import annotations

import math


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
