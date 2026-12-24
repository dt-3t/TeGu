#!/usr/bin/env bash
set -euo pipefail

if (( $# < 4 )); then
    echo 'Usage: run_tegu_vllm.sh MODEL_PATH MTP_CHECKPOINT ALPHA TASKS [lm_eval options...]' >&2
    exit 2
fi
model_path=$1
checkpoint=$2
alpha=$3
tasks=$4
shift 4

if [[ ! -d "$model_path" || ! -r "$checkpoint" ]]; then
    echo 'Expected a local model directory and a readable MTP checkpoint.' >&2
    exit 2
fi

export VLLM_USE_V1=0 VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
model_args="pretrained=$model_path,mtp_checkpoint=$checkpoint,mtp_alpha=$alpha,beta=${BETA:-0.1}"
model_args+=",max_model_len=${MAX_MODEL_LEN:-4096},max_num_seqs=${MAX_NUM_SEQS:-32},gpu_memory_utilization=${GPU_MEMORY_UTILIZATION:-0.88}"

exec "${LM_EVAL:-lm_eval}" --model vllm-tegu --model_args "$model_args" \
    --tasks "$tasks" --batch_size auto --log_samples \
    --output_path "${OUTPUT_DIR:-results_vllm_tegu/alpha_$alpha}" "$@"
