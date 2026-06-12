# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from sflow.core.allocation import (
    DEFAULT_LEAF_PATTERN,
    combine_constraints,
    compute_segment,
    discover_ib_leaves,
    ib_leaf_constraint,
    overprovision_nodes,
    slurm_cluster_name,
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


# ---------------------------------------------------------------------------
# Task 2: IB-leaf discovery, cache, and constraint
# ---------------------------------------------------------------------------


def test_ib_leaf_constraint_matching_or():
    assert ib_leaf_constraint(["a", "b", "c"]) == "[a|b|c]"


def test_ib_leaf_constraint_single():
    assert ib_leaf_constraint(["a"]) == "[a]"


def test_ib_leaf_constraint_empty_raises():
    with pytest.raises(ValueError):
        ib_leaf_constraint([])


def test_combine_constraints_anding():
    assert combine_constraints("foo", "[a|b]") == "(foo)&[a|b]"
    assert combine_constraints(None, "[a|b]") == "[a|b]"
    assert combine_constraints("", "[a|b]") == "[a|b]"


def test_slurm_cluster_name_prefers_env(monkeypatch):
    monkeypatch.setenv("SLURM_CLUSTER_NAME", "lyris")
    def boom(cmd):
        raise AssertionError("probe should not run when env is set")
    assert slurm_cluster_name(run=boom) == "lyris"


def test_slurm_cluster_name_parses_scontrol(monkeypatch):
    monkeypatch.delenv("SLURM_CLUSTER_NAME", raising=False)
    def fake(cmd):
        assert cmd == ["scontrol", "show", "config"]
        return "ControlMachine = head\nClusterName = lyris\nSlurmUser = slurm\n"
    assert slurm_cluster_name(run=fake) == "lyris"


def test_discover_ib_leaves_probes_then_caches(tmp_path):
    calls = []
    def fake(cmd):
        calls.append(cmd)
        return (
            "NodeName=n1 ActiveFeatures=nvlblk22,ibcleaf03-02,ts2\n"
            "NodeName=n2 ActiveFeatures=nvlblk21,ibcleaf01-01,ts2\n"
            "NodeName=n3 ActiveFeatures=nvlblk20,ibcleaf03-02\n"
        )
    leaves = discover_ib_leaves(
        "lyris", cache_dir=tmp_path, pattern=DEFAULT_LEAF_PATTERN, run=fake
    )
    assert leaves == ["ibcleaf01-01", "ibcleaf03-02"]  # sorted, unique
    assert len(calls) == 1
    leaves2 = discover_ib_leaves(
        "lyris", cache_dir=tmp_path, pattern=DEFAULT_LEAF_PATTERN, run=fake
    )
    assert leaves2 == leaves
    assert len(calls) == 1
    cached = json.loads((tmp_path / "lyris.json").read_text())
    assert cached["leaves"] == leaves


def test_discover_ib_leaves_refresh_reprobes(tmp_path):
    calls = []
    def fake(cmd):
        calls.append(cmd)
        return "NodeName=n1 ActiveFeatures=ibcleaf01-01\n"
    discover_ib_leaves("c", cache_dir=tmp_path, pattern=DEFAULT_LEAF_PATTERN, run=fake)
    discover_ib_leaves("c", cache_dir=tmp_path, pattern=DEFAULT_LEAF_PATTERN,
                       run=fake, refresh=True)
    assert len(calls) == 2


def test_discover_ib_leaves_no_match_raises(tmp_path):
    def fake(cmd):
        return "NodeName=n1 ActiveFeatures=nvlblk22,ts2\n"
    with pytest.raises(RuntimeError, match="no .* features"):
        discover_ib_leaves("c", cache_dir=tmp_path, pattern=DEFAULT_LEAF_PATTERN, run=fake)


def test_discover_ib_leaves_corrupt_cache_reprobes(tmp_path):
    (tmp_path / "c.json").write_text("{not valid json")
    def fake(cmd):
        return "NodeName=n1 ActiveFeatures=ibcleaf01-01\n"
    leaves = discover_ib_leaves("c", cache_dir=tmp_path, pattern=DEFAULT_LEAF_PATTERN, run=fake)
    assert leaves == ["ibcleaf01-01"]


def test_slurm_cluster_name_no_match_raises(monkeypatch):
    monkeypatch.delenv("SLURM_CLUSTER_NAME", raising=False)
    def fake(cmd):
        return "ControlMachine = head\nSlurmUser = slurm\n"
    with pytest.raises(RuntimeError):
        slurm_cluster_name(run=fake)


def test_run_probe_raises_on_nonzero(fake_process):
    from sflow.core.allocation import _run_probe
    fake_process.allow_unregistered(True)
    with pytest.raises(RuntimeError, match="exit 3"):
        _run_probe(["sh", "-c", "echo boom >&2; exit 3"])


def test_slurm_cluster_name_uses_module_run_when_not_passed(monkeypatch):
    monkeypatch.delenv("SLURM_CLUSTER_NAME", raising=False)
    monkeypatch.setattr(
        "sflow.core.allocation._run_probe",
        lambda cmd: "ClusterName = patched\n",
    )
    from sflow.core.allocation import slurm_cluster_name
    assert slurm_cluster_name() == "patched"


def test_discover_ib_leaves_cache_write_failure_returns_leaves(tmp_path):
    # cache_dir whose parent is a FILE -> mkdir raises OSError -> must still
    # return probed leaves (best-effort cache).
    blocker = tmp_path / "blocker"
    blocker.write_text("i am a file, not a dir")
    cache_dir = blocker / "sub"  # mkdir(parents=True) under a file -> OSError
    def fake(cmd):
        return "NodeName=n1 ActiveFeatures=ibcleaf01-01\n"
    leaves = discover_ib_leaves("c", cache_dir=cache_dir, pattern=DEFAULT_LEAF_PATTERN, run=fake)
    assert leaves == ["ibcleaf01-01"]
