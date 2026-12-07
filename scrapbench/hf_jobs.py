"""Train and evaluate ScrapBench on Hugging Face Jobs, keeping everything in a private bucket.

`train` runs Halo's vLLM server and the trainer as two one-H200 jobs in one network group, the way `train_on_gpus.sh`
runs them on one host, from the base model or, with `--from-run`, from another run's merged model. The committed checkout replaces the image's `/workspace`, so the jobs run this commit's Halo and
game code. Checkpoints, the merged model and the training log go to `runs/<run>/`: every 15 minutes during training,
and once more at the end, even when training fails, after the trainer stops the server. `evaluate` serves a finished run's merged model (or, with `--checkpoint`, one saved step as an adapter) on one H200, plays the held-out games
and brings the results, the adapter and the training history back to this machine.
Run from the repo root: `uv run --env-file .env --with huggingface_hub python -m scrapbench.hf_jobs <command> ...`."""

import argparse
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token

from scrapbench.progress import TEST_FILE, resolve_run_dir, save_training_history, write_progress_page

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
START_COPY = "/tmp/start-model"  # where both training jobs copy a `--from-run` model, so they load the same path
FLAVOR = "h200"
BUCKET_NAME = "scrapbench-runs"
MAX_NETWORK_GROUP_CHARS = 46  # the Jobs API refuses a longer network group name
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json")
# Serving flags shared by the rollout server and the evaluation server: the window and tool parser train_on_gpus.sh sets.
SERVE_FLAGS = [
    "--port",
    "8000",
    "--gpu-memory-utilization",
    "0.85",
    "--max-model-len",
    "32768",
    "--enable-prefix-caching",
    "--enable-auto-tool-choice",
    "--tool-call-parser",
    "hermes",
]
# The weight-sync flags docker-compose.vllm.yml adds for training.
ROLLOUT_FLAGS = [
    "--dtype",
    "auto",
    "--weight-transfer-config",
    '{"backend": "nccl"}',
    "--moe-backend",
    "triton",
    "--return-tokens-as-token-ids",
    "--logprobs-mode",
    "processed_logprobs",
]
# The no-fabric NCCL recipe docker-compose.vllm.yml sets on both sides.
NCCL_ENV = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_DEBUG": "WARN"}
# Both training jobs copy a `--from-run` model out of the mount first: vLLM and the trainer read it many times.
COPY_START_MODEL = r"""
if [ -n "${FROM_RUN:-}" ]; then
    echo "[$(date +%T)] copying the starting model from runs/$FROM_RUN"
    cp -r "/bucket/runs/$FROM_RUN/merged" "$START_MODEL"
fi
"""
VLLM_SCRIPT = (
    r"""
set -euo pipefail
"""
    + COPY_START_MODEL
    + r"""
exec vllm serve "$START_MODEL" "$@"
"""
)
TRAIN_SCRIPT = (
    r"""
set -euo pipefail
step() { echo "[$(date +%T)] $*"; }
out=/tmp/scrapbench-out
mkdir -p "$out"
# Uploaded with sync, not written to the mount: the mount uploads in the background and drops what is pending at exit.
finish() {
    step "stopping the vLLM job and uploading to the bucket"
    [ -n "${uploader:-}" ] && kill "$uploader" 2>/dev/null || true
    hf jobs cancel "$VLLM_JOB_ID" || true
    hf buckets sync "$out" "hf://buckets/$BUCKET/runs/$RUN" --format quiet
    step "uploaded"
}
trap finish EXIT
step "unpacking the code"
rm -rf /workspace/* && tar -xf "/bucket/$CODE_PATH" -C /workspace && cd /workspace
export PYTHONPATH=/workspace
"""
    + COPY_START_MODEL
    + r"""
url="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"
step "waiting for the vLLM server at $url"
python3 -m scrapbench.wait_for_server "$url"
step "making the dataset"
python -m scrapbench.make_dataset
step "training, uploading what it has saved every 15 minutes"
while sleep 900; do hf buckets sync "$out" "hf://buckets/$BUCKET/runs/$RUN" --format quiet || true; done &
uploader=$!
python -m scrapbench.train "$CONFIG" --model_name_or_path="$START_MODEL" --output_dir="$out/lora" \
    --rollout_server_url="$url" "$@" 2>&1 | tee "$out/train.log"
final_checkpoint=$(ls -d "$out"/lora/checkpoint-* | sort -V | tail -1)
step "merging $final_checkpoint"
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$final_checkpoint" --output_dir "$out/merged"
"""
)
EVALUATE_SCRIPT = r"""
set -euo pipefail
step() { echo "[$(date +%T)] $*"; }
step "unpacking the code and copying the model"
mkdir -p /tmp/code && tar -xf "/bucket/$CODE_PATH" -C /tmp/code && cd /tmp/code
export PYTHONPATH=/tmp/code
if [ -n "${CHECKPOINT:-}" ]; then
    cp -r "/bucket/runs/$FROM_RUN/merged" /tmp/merged
    cp -r "/bucket/runs/$RUN/lora/$CHECKPOINT" /tmp/adapter
    vllm serve /tmp/merged --enable-lora --max-lora-rank 64 --lora-modules "$SERVED=/tmp/adapter" "$@" &
else
    cp -r "/bucket/runs/$RUN/merged" /tmp/merged
    vllm serve /tmp/merged --served-model-name "$SERVED" "$@" &
fi
url=http://localhost:8000
step "waiting for the vLLM server"
python3 -m scrapbench.wait_for_server "$url"
step "playing the test games"
VLLM_API_KEY=none python3 -m scrapbench.evaluate --base-url "$url/v1" --model "$SERVED" \
    --base-model "$BASE_MODEL" --api-key-env VLLM_API_KEY --label "$LABEL" --note "$NOTE" --code-commit "$COMMIT" \
    --games "$GAMES" --concurrency 16 --request-timeout 120 --results-dir /tmp/eval/results --games-dir /tmp/eval/games
step "uploading to the bucket"
hf buckets sync /tmp/eval "hf://buckets/$BUCKET/runs/$RUN/eval" --format quiet
step "uploaded"
"""


def _committed_commit() -> str:
    """HEAD's commit; refuses a checkout with uncommitted changes, since a job runs what is committed."""
    if subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip():
        sys.exit("Commit or stash your changes first: the job runs the committed code.")
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def _upload_code(api: HfApi, bucket: str, commit: str) -> str:
    """Upload the committed files as one tar, `code/<commit>.tar`, and return that path: a mounted bucket reads one
    large file fast and thousands of small ones slowly."""
    path = f"code/{commit}.tar"
    archive = subprocess.run(["git", "archive", "--format=tar", commit], capture_output=True, check=True).stdout
    api.batch_bucket_files(bucket, add=[(archive, path)])
    return path


def _files(api: HfApi, bucket: str, prefix: str) -> list[str]:
    return [
        entry.path for entry in api.list_bucket_tree(bucket, prefix=prefix, recursive=True) if entry.type == "file"
    ]


def train(api: HfApi, bucket: str, token: str, args: argparse.Namespace) -> int:
    if not Path(args.config).is_file():
        sys.exit(f"No config at {args.config}.")
    if _files(api, bucket, f"runs/{args.run}/"):
        sys.exit(f"runs/{args.run} already exists in {bucket}: pick another --run.")
    if args.from_run and not _files(api, bucket, f"runs/{args.from_run}/merged/"):
        sys.exit(f"runs/{args.from_run} in {bucket} has no merged model to start from.")
    start = START_COPY if args.from_run else MODEL
    commit = _committed_commit()
    group = f"sb-{datetime.now():%m%d%H%M%S}-{args.run}"[:MAX_NETWORK_GROUP_CHARS]
    sys.stdout.write(
        f"Run {args.run}: commit {commit[:8]}, {args.config} {' '.join(args.overrides)}\n"
        f"Starting from {f'runs/{args.from_run}/merged' if args.from_run else MODEL}.\n"
        f"Two {FLAVOR} jobs (vLLM + trainer) in network group {group}, at most {args.timeout} each.\n"
        f"Results go to hf://buckets/{bucket}/runs/{args.run}/\n"
    )
    if args.dry_run:
        return 0
    code_path = _upload_code(api, bucket, commit)
    common = {
        "flavor": FLAVOR,
        "timeout": args.timeout,
        "network_group": group,
        "secrets": {"HF_TOKEN": token},
        "volumes": [Volume(type="bucket", source=bucket, mount_path="/bucket")],
    }
    start_env = {"START_MODEL": start, "FROM_RUN": args.from_run or ""}
    vllm = api.run_job(
        image=VLLM_IMAGE,
        command=["bash", "-c", VLLM_SCRIPT, "vllm", *SERVE_FLAGS, *ROLLOUT_FLAGS],
        env={
            "VLLM_SERVER_DEV_MODE": "1",
            "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
            "HF_HOME": "/tmp/hf",
            **start_env,
            **NCCL_ENV,
        },
        network_aliases=["vllm"],
        name=f"scrapbench-{args.run}-vllm",
        **common,
    )
    trainer = api.run_job(
        image=TRAIN_IMAGE,
        command=["bash", "-c", TRAIN_SCRIPT, "train", *args.overrides],
        env={
            "RUN": args.run,
            "BUCKET": bucket,
            "CONFIG": args.config,
            "VLLM_JOB_ID": vllm.id,
            "CODE_PATH": code_path,
            "HF_HOME": "/tmp/hf",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            **start_env,
            **NCCL_ENV,
        },
        name=f"scrapbench-{args.run}-trainer",
        **common,
    )
    sys.stdout.write(f"vLLM job {vllm.id}: {vllm.url}\ntrainer job {trainer.id}: {trainer.url}\n")
    return 0


def _download(api: HfApi, bucket: str, prefix: str, local: Path) -> None:
    """Every file under `prefix` in the bucket, into `local` with the same layout."""
    files = _files(api, bucket, prefix)
    if not files:
        sys.exit(f"Nothing under {prefix} in {bucket}.")
    api.download_bucket_files(bucket, [(path, local / path.removeprefix(prefix)) for path in files])


def _bring_back(api: HfApi, bucket: str, args: argparse.Namespace) -> None:
    """The run's results into the repo and its adapter beside the other trained models, never over a saved one."""
    models_dir = Path.home() / "scrapbench-models" / args.label
    if models_dir.exists():
        sys.exit(f"{models_dir} already exists.")
    with tempfile.TemporaryDirectory() as tmp:
        _download(api, bucket, f"runs/{args.run}/eval/", Path(tmp))
        results = next(Path(tmp, "results").glob(f"*/{TEST_FILE}"))
        target = resolve_run_dir(args.results_dir, args.label) / TEST_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as file:
            file.write(results.read_text(encoding="utf-8"))
        games_dir = Path.home() / "scrapbench-games"
        for log in Path(tmp, "games").rglob("*.json"):
            destination = games_dir / log.relative_to(Path(tmp, "games"))
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(log.read_bytes())
    checkpoints = sorted(
        {path.split("/")[3] for path in _files(api, bucket, f"runs/{args.run}/lora/") if "checkpoint-" in path},
        key=lambda name: int(name.removeprefix("checkpoint-")),
    )
    final = f"runs/{args.run}/lora/{f'checkpoint-{args.checkpoint}' if args.checkpoint else checkpoints[-1]}"
    api.download_bucket_files(
        bucket,
        [(f"{final}/{name}", models_dir / name) for name in ADAPTER_FILES]
        + [(f"runs/{args.run}/train.log", models_dir / "train.log")],
        raise_on_missing_files=True,
    )
    save_training_history(models_dir / "trainer_state.json", args.label, args.note, MODEL, args.results_dir)
    sys.stdout.write(
        f"Results in {target.parent}, adapter in {models_dir}, page in {write_progress_page(args.results_dir)}\n"
    )


def evaluate(api: HfApi, bucket: str, token: str, args: argparse.Namespace) -> int:
    if args.checkpoint:
        if not args.from_run or not _files(api, bucket, f"runs/{args.from_run}/merged/"):
            sys.exit("--checkpoint serves the adapter on the model its run started from: name that run's --from-run.")
        if not _files(api, bucket, f"runs/{args.run}/lora/checkpoint-{args.checkpoint}/adapter_model.safetensors"):
            sys.exit(f"runs/{args.run} in {bucket} has no checkpoint-{args.checkpoint}.")
    elif not _files(api, bucket, f"runs/{args.run}/merged/"):
        sys.exit(f"runs/{args.run} in {bucket} has no merged model: did its training finish?")
    if (resolve_run_dir(args.results_dir, args.label) / TEST_FILE).exists():
        sys.exit(f"A run labelled {args.label!r} is already saved in {args.results_dir}: pick another --label.")
    if _files(api, bucket, f"runs/{args.run}/eval/"):
        sys.stdout.write(f"runs/{args.run} was already evaluated; bringing the results back.\n")
        _bring_back(api, bucket, args)
        return 0
    commit = _committed_commit()
    sys.stdout.write(
        f"Evaluating runs/{args.run} on {args.games} test games: one {FLAVOR} job, at most {args.timeout}.\n"
    )
    if args.dry_run:
        return 0
    job = api.run_job(
        image=VLLM_IMAGE,
        command=["bash", "-c", EVALUATE_SCRIPT, "evaluate", *SERVE_FLAGS],
        env={
            "RUN": args.run,
            "BUCKET": bucket,
            "CODE_PATH": _upload_code(api, bucket, commit),
            "COMMIT": commit,
            "SERVED": f"scrapbench-{args.run}",
            "BASE_MODEL": MODEL,
            "LABEL": args.label,
            "NOTE": args.note,
            "GAMES": str(args.games),
            "CHECKPOINT": f"checkpoint-{args.checkpoint}" if args.checkpoint else "",
            "FROM_RUN": args.from_run or "",
        },
        volumes=[Volume(type="bucket", source=bucket, mount_path="/bucket")],
        flavor=FLAVOR,
        timeout=args.timeout,
        secrets={"HF_TOKEN": token},
        name=f"scrapbench-{args.run}-eval",
    )
    sys.stdout.write(f"Evaluation job {job.id}: {job.url}\n")
    while (stage := api.inspect_job(job_id=job.id).status.stage) in ("SCHEDULING", "RUNNING"):
        time.sleep(30)
    if stage != "COMPLETED":
        sys.exit(f"The evaluation job ended {stage}; read its log at {job.url}")
    _bring_back(api, bucket, args)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="train a new run")
    train_parser.add_argument("--run", required=True, help="the run's name: its folder in the bucket")
    train_parser.add_argument("--config", default="examples/grpo/environmental/qwen3/qwen3-4b-scrapbench.yaml")
    train_parser.add_argument("--from-run", help="start from this finished run's merged model, not the base model")
    train_parser.add_argument("overrides", nargs="*", help="training config overrides after --, such as --max_steps=3")
    evaluate_parser = commands.add_parser("evaluate", help="test a trained run and bring its results back")
    evaluate_parser.add_argument("--run", required=True, help="the trained run's name in the bucket")
    evaluate_parser.add_argument("--label", required=True, help="the run's name on the progress page")
    evaluate_parser.add_argument("--note", required=True, help="one line on what the run was")
    evaluate_parser.add_argument("--games", type=int, default=100, help="test games to play")
    evaluate_parser.add_argument(
        "--checkpoint", type=int, help="test this saved step as an adapter, for a run stopped before its merge"
    )
    evaluate_parser.add_argument(
        "--from-run", help="with --checkpoint: the run whose merged model the run started from"
    )
    evaluate_parser.add_argument("--results-dir", type=Path, default=Path("results/scrapbench"))
    for sub in (train_parser, evaluate_parser):
        sub.add_argument("--timeout", default="8h", help="the longest a job may run, such as 90m or 8h")
        sub.add_argument("--dry-run", action="store_true", help="check and print the plan; start nothing")
    args = parser.parse_args()

    token = get_token()
    if not token:
        parser.error("no Hugging Face token: put HF_TOKEN in .env and run with `uv run --env-file .env`")
    api = HfApi(token=token)
    bucket = f"{api.whoami()['name']}/{BUCKET_NAME}"
    api.create_bucket(bucket, private=True, exist_ok=True)
    return (train if args.command == "train" else evaluate)(api, bucket, token, args)


if __name__ == "__main__":
    raise SystemExit(main())
