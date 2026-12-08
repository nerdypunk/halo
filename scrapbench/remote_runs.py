"""What the remote ScrapBench runners (`hf_jobs`, `modal_jobs`) share: Halo's two images, the base model, the vLLM
flags, the no-fabric NCCL settings, the committed code a job runs, and where a finished evaluation lands here."""

import subprocess
import sys
from pathlib import Path

from scrapbench.progress import resolve_results_file

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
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


def committed_commit() -> str:
    """HEAD's commit; refuses a checkout with uncommitted changes, since a job runs what is committed."""
    if subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip():
        sys.exit("Commit or stash your changes first: the job runs the committed code.")
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def code_archive(commit: str) -> bytes:
    """The committed files as one tar: remote storage reads one large file fast and thousands of small ones slowly."""
    return subprocess.run(["git", "archive", "--format=tar", commit], capture_output=True, check=True).stdout


def keep_evaluation(eval_dir: Path, label: str, results_dir: Path, split: str = "test") -> Path:
    """Copy an evaluation's summary of its `split` games into the run's results folder, never over a saved one, and
    its game logs into `~/scrapbench-games`; return the results folder."""
    target = resolve_results_file(results_dir, label, split)
    results = next(Path(eval_dir, "results").glob(f"*/{target.name}"))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as file:
        file.write(results.read_text(encoding="utf-8"))
    games_dir = Path.home() / "scrapbench-games"
    for log in Path(eval_dir, "games").rglob("*.json"):
        destination = games_dir / log.relative_to(Path(eval_dir, "games"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(log.read_bytes())
    return target.parent
