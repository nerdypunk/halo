#!/usr/bin/env bash
# Train Qwen3-4B-Instruct-2507 on ScrapBench on one host with two Hopper GPUs (vLLM on GPU 1, the trainer on GPU 0),
# merge the LoRA adapter into the model, and serve the trained model on :8000 for scrapbench.evaluate.
# Run from the repo root with HALO_SCRATCH set to a directory on a large disk. SCRAPBENCH_CONFIG picks another recipe
# and SCRAPBENCH_RUN names its outputs; extra arguments override the training config, such as --max_steps=50.
set -euo pipefail

export HALO_SCRATCH=${HALO_SCRATCH:?set HALO_SCRATCH to a directory on a large disk}
export HF_HOME=$HALO_SCRATCH/hf
export VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
export TRAIN_IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
export VLLM_MODEL=Qwen/Qwen3-4B-Instruct-2507 VLLM_TOOL_PARSER=hermes VLLM_CUDA_DEVICES=1 TRAINER_CUDA_DEVICES=0
export VLLM_EXTRA_ARGS="--max-model-len 32768"

config=${SCRAPBENCH_CONFIG:-examples/grpo/environmental/qwen3/qwen3-4b-scrapbench.yaml}
run=${SCRAPBENCH_RUN:-qwen3-4b}
adapter_dir=$HALO_SCRATCH/scrapbench/$run-lora
merged_dir=$HALO_SCRATCH/scrapbench/$run-merged
served_name=scrapbench-$run
compose=(docker compose -f docker-compose.vllm.yml)
in_trainer=("${compose[@]}" run --rm -T -e PYTHONPATH=/workspace training)

mkdir -p "$HF_HOME" "$HALO_SCRATCH/tmp"
"${compose[@]}" up -d --wait vllm-server
"${in_trainer[@]}" python -m scrapbench.make_dataset
"${in_trainer[@]}" python -m scrapbench.train "$config" --output_dir="$adapter_dir" "$@"
final_checkpoint=$(ls -d "$adapter_dir"/checkpoint-* | sort -V | tail -1)
"${in_trainer[@]}" python scripts/after_training/merge_peft_adapters.py \
    --adapter_dir "$final_checkpoint" --output_dir "$merged_dir"
"${compose[@]}" down

docker run -d --rm --name scrapbench-eval --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
    -v "$HF_HOME:/root/.cache/huggingface" -v "$merged_dir:$merged_dir:ro" "$VLLM_IMAGE" \
    "$merged_dir" --served-model-name "$served_name" --port 8000 --gpu-memory-utilization 0.85 \
    --max-model-len 32768 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes
echo "Serving the trained model as $served_name on :8000 for scrapbench.evaluate --base-model $VLLM_MODEL"
