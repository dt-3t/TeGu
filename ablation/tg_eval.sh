#!/usr/bin/env bash
# Qwen3-8B sweep adapted from the original lm-evaluation-harness runner.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=${MODEL_PATH:-Qwen/Qwen3-8B}
checkpoint=${TG_CHECKPOINT:?Set TG_CHECKPOINT to the Qwen3-8B projector file}
device=${DEVICE:-cuda:0}
tasks=(gsm8k-4 gsm8k_platinum hendrycks_math500 humaneval humaneval_plus mbpp ifeval)
dry_run=${DRY_RUN:-0}

if [[ $dry_run != 1 ]]; then
    [[ -f "$checkpoint" ]] || { echo "Missing projector: $checkpoint" >&2; exit 1; }
    [[ ${HF_ALLOW_CODE_EVAL:-0} == 1 ]] || {
        echo "Run in an isolated environment and set HF_ALLOW_CODE_EVAL=1 for code tasks." >&2
        exit 1
    }
    command -v lm_eval >/dev/null
    mkdir -p "$here/results"
    run=$(mktemp -d "$here/results/run.XXXXXXXX")
    mkdir "$run/reports"
    echo "Output: $run"
fi

evaluate() {
    local alpha=$1 idx=$2 task bs name work
    for task in "${tasks[@]}"; do
        bs=8
        if [[ $task == mbpp ]]; then bs=2; fi
        name="Qwen3-8B_${task}_bs${bs}_tg_alpha${alpha}_idx${idx}"
        echo "$name"
        if [[ $dry_run == 1 ]]; then continue; fi
        work="$run/$name"
        mkdir "$work"
        lm_eval --model hf \
            --model_args "pretrained=$model,use_tg=True,tg_checkpoint=$checkpoint" \
            --tasks "$task" --output_path "$work" --device "$device" --batch_size "$bs" \
            --gen_kwargs "custom_generate=$here/../tegu,trust_remote_code=True,mtp_alpha=$alpha,future_offsets_comb_idx=$idx" \
            --confirm_run_unsafe_code > "$work/eval.log" 2>&1 || {
                echo "Evaluation failed. See $work/eval.log" >&2
                return 1
            }
        mapfile -t files < <(find "$work" -type f -name '*.json')
        if (( ${#files[@]} != 1 )); then
            echo "Expected one JSON report in $work" >&2
            return 1
        fi
        cp "${files[0]}" "$run/reports/$name.json"
    done
}

evaluate 0.0 0
for idx in {0..12}; do evaluate 0.4 "$idx"; done
if [[ $dry_run != 1 ]]; then
    python "$here/parse_tg_comb_avg.py" "$run/reports" > "$run/summary.csv"
fi
