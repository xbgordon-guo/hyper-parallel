#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)"
cd "$REPO_ROOT"

if [[ "${1:-}" == --single ]]; then
    shift
    nproc="${NPROC_PER_NODE:-1}"
    parallel_args=()
else
    if [[ "${1:-}" == --distributed ]]; then
        shift
    fi
    nproc="${NPROC_PER_NODE:-8}"
    # FSDP=4 x EP=2: routed experts are split per EP group, then sharded
    # across the four expert-data-parallel ranks.
    parallel_args=(--accelerator.ep_size=2 --fsdp_config.dp_shard_size=4
                   --training.global_batch_size=4)
fi

exec torchrun --standalone --nproc_per_node="$nproc" \
    examples/training_demo/train_text.py "$SCRIPT_DIR/qwen3_5_moe.yaml" "${parallel_args[@]}" "$@"
