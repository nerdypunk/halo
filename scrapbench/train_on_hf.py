"""Train ScrapBench on Hugging Face Jobs: Halo's vLLM server and the trainer as two one-H200 jobs in one network group,
the way `train_on_gpus.sh` runs them on one host. The committed checkout goes to a private bucket and replaces the
image's `/workspace`, so the job runs this commit's Halo and game code. The adapter checkpoints, the merged model and
the training log land in the bucket under `runs/<run>/`, even when training fails; the trainer then stops the server.
Run from the repo root: `uv run --env-file .env --with huggingface_hub python -m scrapbench.train_on_hf --run <name>`."""

import argparse
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from huggingface_hub import HfApi, Volume, get_token

from scrapbench.progress import STAMP_FORMAT

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
FLAVOR = "h200"
BUCKET_NAME = "scrapbench-runs"
# The vLLM flags docker-compose.vllm.yml passes, with the window and tool parser train_on_gpus.sh sets.
VLLM_COMMAND = [
    "vllm",
    "serve",
    MODEL,
    "--port",
    "8000",
    "--gpu-memory-utilization",
    "0.85",
    "--dtype",
    "auto",
    "--weight-transfer-config",
    '{"backend": "nccl"}',
    "--moe-backend",
    "triton",
    "--return-tokens-as-token-ids",
    "--logprobs-mode",
    "processed_logprobs",
    "--enable-prefix-caching",
    "--enable-auto-tool-choice",
    "--tool-call-parser",
    "hermes",
    "--max-model-len",
    "32768",
]
# The no-fabric NCCL recipe docker-compose.vllm.yml sets on both sides.
NCCL_ENV = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_DEBUG": "WARN"}
TRAINER_SCRIPT = r"""
set -euo pipefail
out=/tmp/scrapbench-out
mkdir -p "$out"
finish() {
    mkdir -p "/bucket/runs/$RUN"
    cp -r "$out"/. "/bucket/runs/$RUN/"
    hf jobs cancel "$VLLM_JOB_ID" || true
}
trap finish EXIT
rm -rf /workspace/* && cp -r "/bucket/$CODE_PATH"/. /workspace/ && cd /workspace
export PYTHONPATH=/workspace
url="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"
python - "$url" <<'EOF'
import sys, time, urllib.request
for _ in range(180):
    try:
        urllib.request.urlopen(sys.argv[1] + "/health", timeout=5)
        sys.exit(0)
    except OSError:
        time.sleep(10)
sys.exit("the vLLM server never answered on " + sys.argv[1])
EOF
python -m scrapbench.make_dataset
python -m scrapbench.train "$CONFIG" --output_dir="$out/lora" --rollout_server_url="$url" "$@" 2>&1 | tee "$out/train.log"
final_checkpoint=$(ls -d "$out"/lora/checkpoint-* | sort -V | tail -1)
python scripts/after_training/merge_peft_adapters.py --adapter_dir "$final_checkpoint" --output_dir "$out/merged"
"""


def _committed_commit() -> str:
    """HEAD's commit; refuses a checkout with uncommitted changes, since the job runs what is committed."""
    if subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip():
        sys.exit("Commit or stash your changes first: the job runs the committed code.")
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def _upload_code(api: HfApi, bucket: str, commit: str) -> str:
    """Upload the committed files to `code/<commit>` in the bucket and return that path."""
    path = f"code/{commit}"
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(["git", "archive", "--format=tar", commit], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=archive, check=True)
        api.sync_bucket(tmp, f"hf://buckets/{bucket}/{path}", quiet=True)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="the run's name: its folder in the bucket")
    parser.add_argument("--config", default="examples/grpo/environmental/qwen3/qwen3-4b-scrapbench.yaml")
    parser.add_argument("--timeout", default="8h", help="the longest either job may run, such as 90m or 8h")
    parser.add_argument("--dry-run", action="store_true", help="check and print the plan; start nothing")
    parser.add_argument("overrides", nargs="*", help="training config overrides after --, such as --max_steps=3")
    args = parser.parse_args()

    token = get_token()
    if not token:
        parser.error("no Hugging Face token: put HF_TOKEN in .env and run with `uv run --env-file .env`")
    api = HfApi(token=token)
    bucket = f"{api.whoami()['name']}/{BUCKET_NAME}"
    commit = _committed_commit()
    if not Path(args.config).is_file():
        parser.error(f"no config at {args.config}")
    api.create_bucket(bucket, private=True, exist_ok=True)
    if any(True for _ in api.list_bucket_tree(bucket, prefix=f"runs/{args.run}/")):
        parser.error(f"runs/{args.run} already exists in {bucket}: pick another --run")
    group = f"scrapbench-{args.run}-{datetime.now():{STAMP_FORMAT}}"
    sys.stdout.write(
        f"Run {args.run}: commit {commit[:8]}, {args.config} {' '.join(args.overrides)}\n"
        f"Two {FLAVOR} jobs (vLLM + trainer) in network group {group}, at most {args.timeout} each.\n"
        f"Results go to hf://buckets/{bucket}/runs/{args.run}/\n"
    )
    if args.dry_run:
        return 0

    code_path = _upload_code(api, bucket, commit)
    common = {"flavor": FLAVOR, "timeout": args.timeout, "network_group": group, "secrets": {"HF_TOKEN": token}}
    vllm = api.run_job(
        image=VLLM_IMAGE,
        command=VLLM_COMMAND,
        env={"VLLM_SERVER_DEV_MODE": "1", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0", "HF_HOME": "/tmp/hf", **NCCL_ENV},
        network_aliases=["vllm"],
        name=f"scrapbench-{args.run}-vllm",
        **common,
    )
    trainer = api.run_job(
        image=TRAIN_IMAGE,
        command=["bash", "-c", TRAINER_SCRIPT, "train", *args.overrides],
        env={
            "RUN": args.run,
            "CONFIG": args.config,
            "VLLM_JOB_ID": vllm.id,
            "CODE_PATH": code_path,
            "HF_HOME": "/tmp/hf",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            **NCCL_ENV,
        },
        volumes=[Volume(type="bucket", source=bucket, mount_path="/bucket")],
        name=f"scrapbench-{args.run}-trainer",
        **common,
    )
    sys.stdout.write(f"vLLM job {vllm.id}: {vllm.url}\ntrainer job {trainer.id}: {trainer.url}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
