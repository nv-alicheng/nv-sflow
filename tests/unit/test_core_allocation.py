# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from sflow.core.allocation import (
    compute_segment,
    overprovision_nodes,
)


def test_compute_segment_single_worker_ifb_dep8():
    # IFB DEP8: one 8-GPU worker on 4-GPU nodes -> span 2 -> segment 2
    assert compute_segment([8], gpus_per_node=4) == 2


def test_compute_segment_multi_worker_disagg_dep16_dep2():
    # gen DEP16 (span 4) + ctx DEP2 (span 1) -> lcm(4, 1) = 4
    assert compute_segment([16, 2], gpus_per_node=4) == 4


def test_compute_segment_uses_lcm_of_node_spans_not_gpu_counts():
    # 6-GPU (span ceil(6/4)=2) + 4-GPU (span 1) -> lcm(2,1)=2
    # (literal lcm(6,4)/4 = 3 would be wrong/larger)
    assert compute_segment([6, 4], gpus_per_node=4) == 2


def test_compute_segment_no_workers_is_one():
    assert compute_segment([], gpus_per_node=4) == 1


def test_compute_segment_rejects_bad_gpus_per_node():
    with pytest.raises(ValueError):
        compute_segment([8], gpus_per_node=0)


def test_overprovision_rounds_up_and_reports_idle():
    # 17 needed, segment 4 -> 20 nodes, 3 idle
    assert overprovision_nodes(17, 4) == (20, 3)


def test_overprovision_noop_when_divisible():
    assert overprovision_nodes(18, 2) == (18, 0)


def test_overprovision_segment_one_is_noop():
    assert overprovision_nodes(17, 1) == (17, 0)
