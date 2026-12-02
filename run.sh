#!/usr/bin/env bash
set -euo pipefail

if (( $# != 4 )); then
    echo "Usage: bash run.sh BASELINE_CHECKOUT CANDIDATE_CHECKOUT MODEL_DIR OUTPUT_DIR" >&2
    exit 2
fi

probe_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
baseline="$(realpath "$1")"
candidate="$(realpath "$2")"
model="$(realpath "$3")"
output="$(realpath -m "$4")"
python="$(command -v python)"
gpu=${CUDA_VISIBLE_DEVICES:-0}

if [[ -z ${CUDA_HOME:-} ]]; then
    CUDA_HOME="$("$python" -c 'from pathlib import Path; import sysconfig; print(Path(sysconfig.get_path("purelib")) / "nvidia/cu13")')"
fi
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
if [[ -d "$CUDA_HOME/lib" ]]; then
    export LIBRARY_PATH="$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export CUDA_VISIBLE_DEVICES="$gpu"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1

mkdir -p "$output"
for phase in baseline default graph eager; do
    source_tree="$candidate"
    if [[ "$phase" == baseline ]]; then
        source_tree="$baseline"
    fi
    (
        cd "$source_tree"
        nvidia-smi -i "$gpu" --query-gpu=timestamp,memory.used,memory.total --format=csv -lms 200             > "$output/gpu-$phase-memory.csv" &
        sampler=$!
        trap 'kill "$sampler" 2>/dev/null || true' EXIT
        export PYTHONPATH="$source_tree/python"
        timeout "${SGLANG_PROBE_TIMEOUT:-420}" "$python" -B "$probe_dir/radix_graph_probe.py"             "$phase" "$model" "$output/gpu-$phase.json" 2>&1 |
            tee "$output/gpu-$phase.log"
    )
done

"$python" -B "$probe_dir/radix_graph_probe.py" compare "$output" |
    tee "$output/gpu-comparison.log"
