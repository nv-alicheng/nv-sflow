---
title: Backends
sidebar_position: 5
---

A `backend` provides compute resources for task execution. **v0.1 ships with** `local` and `slurm` backends.

## Default behavior (simplest)

If you omit `backends:` entirely, `sflow` creates a default local backend:

- backend: `local` (synthetic allocation: `localhost`, `localhost-1`, ...)
- default operator: `bash`

This is why a minimal workflow with just `workflow:` and `tasks:` works without any backend/operator config.

## Explicit local backend

Explicit local backend example:

```yaml
version: "0.1"

backends:
  - name: local
    type: local
    default: true

workflow:
  name: wf
  tasks:
    - name: hello
      script:
        - echo hello
```

```mermaid
flowchart TD
  start((start)) --> hello[hello]
  hello --> stop((stop))
```

## Slurm backend

Slurm backend example:

```yaml
version: "0.1"

backends:
  - name: slurm_cluster
    type: slurm
    default: true
    account: "your_slurm_account"
    partition: "your_slurm_partition"
    time: "00:10:00"
    nodes: 1

workflow:
  name: wf
  tasks:
    - name: slurm_task
      script:
        - echo hello
```

```mermaid
flowchart TD
  start((start)) --> slurm_task[slurm_task]
  slurm_task --> stop((stop))
```

Notes:

- If you don't specify `task.operator`, the backend chooses its default operator:

  - local backend → `bash`
  - slurm backend → `srun`

- You can run `sflow` **asynchronously** via `sbatch`:
  - `sbatch` returns immediately with a job id; `sflow` runs inside the batch allocation.
  - In this mode, `sflow` will **reuse the current allocation** (no extra `salloc`).
  - Make sure your `--workspace-dir/--output-dir` point to a shared filesystem so you can inspect logs while it runs.

Example:

```bash
sbatch --job-name=sflow --output=sflow-%j.out --wrap "cd $SLURM_SUBMIT_DIR && sflow run --file sflow.yaml"
```

### Cluster-specific flags (`extra_args`)

Some Slurm clusters require additional flags for job submission (e.g., GPU resources, network segments, or custom policies). Use the `extra_args` section to pass these cluster-specific options:

```yaml
version: "0.1"

backends:
  - name: gpu_cluster
    type: slurm
    default: true
    account: "myproject"
    partition: "gpu"
    time: "01:00:00"
    nodes: 2
    extra_args:
      - "--gpus-per-node=8"
      - "--segment=2"
      - "--exclusive"

workflow:
  name: wf
  tasks:
    - name: gpu_task
      script:
        - nvidia-smi
        - echo "Running on GPU nodes"
```

Common cluster-specific flags include:

| Flag | Description |
|------|-------------|
| `--gpus-per-node=N` | Request N GPUs per node |
| `--segment=<name>` | Target a specific network segment or job class, usually GB200 / GB300 |
| `--exclusive` | Request exclusive node access |
| `--mem=<size>` | Memory per node (e.g., `128G`) |

:::tip
Check your cluster's documentation or run `sinfo` / `scontrol show partition` to discover available partitions, segments, and resource constraints.
:::

:::note
When using `sflow batch` mode, you can also pass extra Slurm flags directly via the `-e` flag without modifying the YAML file:

```bash
sflow batch -f workflow.yaml -e "--gpus-per-node=8" -e "--segment=2"
```

This is useful for quick adjustments or when testing different cluster configurations.
:::

### Automatic segment + overprovisioning: `--force-segment`

On GB200/GB300 clusters each data-/tensor-parallel worker must stay
rack-contiguous. Instead of hand-writing `--segment=N`, pass `--force-segment`
to `sflow batch`. sflow derives the segment from the workflow's worker GPU
counts — the LCM over GPU-bearing tasks of `ceil(gpus_per_worker / gpus_per_node)`
— and rounds `--nodes` up to a multiple of it, leaving any spare nodes idle.

```bash
# disagg: 16-GPU decode worker + 2-GPU prefill worker, 4 GPUs/node, 17 nodes needed
sflow batch -f config.yaml -f slurm_env.yaml -f template.yaml \
  --partition gb200 --account my_acct --nodes 17 --gpus-per-node 4 \
  --force-segment
# emits:  #SBATCH --segment=4   #SBATCH --nodes=20   (3 nodes idle)
```

`--force-segment` needs `gpus_per_node` (from the backend config or `--gpus-per-node`)
and a node count (`--nodes` or a derivable backend `nodes`); it errors clearly if
`gpus_per_node` cannot be determined.

### Single IB leaf: `--force-single-ib-leaf`

On clusters running the `topology/block` plugin the IB leaf is not part of the
SLURM topology tree, so `--switches` is a no-op. `--force-single-ib-leaf` instead
emits a matching-OR feature constraint that forces every allocated node onto one
IB leaf — required for disaggregated serving, where context↔generation KV
transfer fails if it crosses an IB leaf group.

sflow probes the cluster's leaf features once (`scontrol show node -o`, matching
`--leaf-pattern`, default `ibcleaf[0-9][0-9-]*`), caches them at
`~/.cache/sflow/ib_leaves/<cluster>.json` (override the root with `SFLOW_CACHE_DIR`),
and builds the constraint:

```bash
sflow batch -f config.yaml ... --force-single-ib-leaf
# emits:  #SBATCH --constraint=[ibcleaf01-01|ibcleaf01-02|...]
```

Use `--refresh-leaf-cache` to re-probe, and `--leaf-pattern` if your cluster
names IB leaves differently.
