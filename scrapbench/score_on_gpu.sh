#!/usr/bin/env bash
# Score any Hugging Face model on ScrapBench's 100 held-out test games with one GPU, inside Halo's public vLLM image:
#   docker run --rm --gpus all --ipc=host -v "$PWD:/workspace" -w /workspace --entrypoint bash \
#       public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 scrapbench/score_on_gpu.sh <model> [label]
# It serves the model with vLLM, plays the games and prints the summary. SCORE_DIR (default /tmp/scrapbench-score)
# takes the results and game logs, SCRAPBENCH_GAMES plays fewer games, SCRAPBENCH_COMMIT names the code's commit.
set -euo pipefail

model=${1:?name the Hugging Face model to score, such as Qwen/Qwen3-4B-Instruct-2507}
label=${2:-score}
out=${SCORE_DIR:-/tmp/scrapbench-score}
commit=${SCRAPBENCH_COMMIT:-$(git rev-parse HEAD 2>/dev/null || echo unknown)}
url=http://localhost:8000
export PYTHONPATH=$PWD

read -r -a serve_flags <<< "$(python3 -c 'from scrapbench.remote_runs import SERVE_FLAGS; print(*SERVE_FLAGS)')"
VLLM_SERVER_DEV_MODE=0 vllm serve "$model" "${serve_flags[@]}" &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT

python3 -m scrapbench.wait_for_server "$url"
VLLM_API_KEY=none python3 -m scrapbench.evaluate --base-url "$url/v1" --model "$model" \
    --base-model Qwen/Qwen3-4B-Instruct-2507 --api-key-env VLLM_API_KEY --label "$label" --note "${SCORE_NOTE:-}" \
    --code-commit "$commit" --games "${SCRAPBENCH_GAMES:-100}" --concurrency 16 --request-timeout 120 \
    --results-dir "$out/results" --games-dir "$out/games"
