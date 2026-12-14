"""Train and evaluate ScrapBench on Modal, keeping every run on the Volume `scrapbench-runs` under `runs/<run>/`.
`sft` makes the scripted player's dataset, trains a LoRA on one H100 with Halo's SFT script and merges it. `grpo` runs
environmental GRPO in one container on two H100s, vLLM on one and the trainer on the other, and merges the result.
`evaluate` serves a merged model or one saved step, plays the held-out games and brings the results back. `skills`
scores the base model or a trained one on general benchmarks, to check training cost it nothing elsewhere.
`chat-mix` has the base model answer everyday requests, for `sft --chat-mix` to mix into the copy training. The
committed checkout replaces the image's `/workspace`, as on Hugging Face Jobs. From the repo root:
`uv run --no-project --python 3.12 --with modal python -m scrapbench.modal_jobs <command> ...`."""

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import modal
import modal.exception
from modal.volume import FileEntryType

from scrapbench.progress import (
    SKILLS_FILE,
    STAMP_FORMAT,
    resolve_results_file,
    resolve_run_dir,
    save_training_history,
    write_new_json,
    write_progress_page,
)
from scrapbench.remote_runs import (
    ADAPTER_FILES,
    MODEL,
    NCCL_ENV,
    ROLLOUT_FLAGS,
    SERVE_FLAGS,
    TRAIN_IMAGE,
    VLLM_IMAGE,
    code_archive,
    committed_commit,
    keep_evaluation,
)
from scrapbench.scenarios import SEED_SPLITS

GPU = "H100"  # Modal may place it on an H200 at the H100 price
VOLUME_NAME = "scrapbench-runs"
VOL = "/vol"
CODE = "/workspace"  # the committed checkout replaces the image's Halo here, as on Hugging Face Jobs
EVAL_CODE = "/tmp/code"
START_COPY = "/tmp/start-model"
SERVER_PORT = 8000  # SERVE_FLAGS' --port
MAX_LORA_RANK = 64
RUN_RECORD = "run.json"
SFT_CONFIG = "examples/sft/qwen3/qwen3-4b-scrapbench-scripted-lora.yaml"
GRPO_CONFIG = "examples/grpo/environmental/qwen3/qwen3-4b-scrapbench.yaml"
GRPO_GPUS = f"{GPU}:2"
VLLM_GPU, TRAINER_GPU = "0", "1"
VLLM_ENV = "/opt/vllm-env"
VLLM_SITE = f"{VLLM_ENV}/lib/python3.12/site-packages"
VLLM_START_ATTEMPTS, VLLM_START_PAUSE_SECONDS = 180, 10
VOLUME_COMMIT_SECONDS = 900
LM_EVAL = "lm-eval[api,ifeval]==0.4.13"
CLIENT_ENV = "/opt/clients"
CHAT_MIXES = "chat-mix"  # the Volume folder of make_chat_mix's datasets
HUB_CLIENT = "huggingface_hub>=0.34,<2"
MODEL_CARD = "README.md"
HUB_ADAPTERS = {"copy": "adapters/copy", "practice": "adapters/practice"}
LM_EVAL_CONCURRENCY = 32
# Each lm-eval pass: its model type, the server route it calls, its tasks and flags. The chat pass scores instruction
# following (IFEval) and math (GSM8K, 8-shot as a conversation); the completions pass scores knowledge (MMLU, 5-shot)
# from the log-probabilities of the answer letters.
LM_EVAL_PASSES = (
    (
        "local-chat-completions",
        "chat/completions",
        "ifeval,gsm8k_cot_llama",
        ["--apply_chat_template", "--fewshot_as_multiturn"],
    ),
    ("local-completions", "completions", "mmlu", ["--num_fewshot", "5"]),
)
HEADLINE_SCORES = {
    "ifeval": "prompt_level_strict_acc,none",
    "gsm8k_cot_llama": "exact_match,strict-match",
    "mmlu": "acc,none",
}
# The builder Halo's Modal guide asks for: older ones cannot read the Python of Halo's vLLM image.
IMAGE_BUILDER_VERSION = "2025.06"

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", IMAGE_BUILDER_VERSION)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
train_image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": "/tmp/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("scrapbench")
)
# The Modal client goes into the vLLM image, whose PYTHONPATH sitecustomize would otherwise hide Modal's own. The
# 1.3.0 vLLM image has no `python` command, which Modal needs to read its Python version; Halo's later images add it.
vllm_base_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands(
        'command -v python >/dev/null 2>&1 || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env({"HF_HOME": "/tmp/hf"})
)
vllm_image = vllm_base_image.add_local_python_source("scrapbench")
# lm-eval and the chat-mix client in their own environment, which sees the image's packages but installs into
# itself, leaving vLLM's untouched.
skills_image = vllm_base_image.run_commands(
    f"python3 -m venv --without-pip --system-site-packages {CLIENT_ENV}",
    f"{CLIENT_ENV}/bin/python -m pip install --no-cache-dir '{LM_EVAL}' openai",
).add_local_python_source("scrapbench")
hub_image = (
    modal.Image.debian_slim(python_version="3.12").pip_install(HUB_CLIENT).add_local_python_source("scrapbench")
)
# The trainer image plus the vLLM image's packages and patches in their own environment, so vLLM and the trainer share
# one container and sync weights over localhost (Halo's two-image layout, combined as Halo's pull request 447 does).
# `vllm-serve` starts vLLM with the vLLM image's settings; PYTHONSAFEPATH keeps the checkout off vLLM's import path.
grpo_image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .run_commands(f"python3 -m venv --without-pip {VLLM_ENV}")
    .dockerfile_commands(
        [
            f"COPY --from={VLLM_IMAGE} /usr/local/lib/python3.12/dist-packages {VLLM_SITE}",
            f"COPY --from={VLLM_IMAGE} /opt/vllm_patches /opt/vllm_patches",
            f"COPY --from={VLLM_IMAGE} /opt/nccl_compat /opt/nccl_compat",
        ]
    )
    .run_commands(
        "printf '%s\\n' '#!/bin/bash' "
        "'export PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat PYTHONSAFEPATH=1' "
        f"'export VLLM_NCCL_SO_PATH={VLLM_SITE}/nvidia/nccl/lib/libnccl.so.2' "
        "'export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=0 VLLM_SERVER_DEV_MODE=1' "
        "'export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True' "
        f"'exec {VLLM_ENV}/bin/python -m vllm.entrypoints.cli.main serve \"$@\"' "
        "> /usr/local/bin/vllm-serve && chmod +x /usr/local/bin/vllm-serve"
    )
    .env({"HF_HOME": "/tmp/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", **NCCL_ENV})
    .add_local_python_source("scrapbench")
)
app = modal.App("scrapbench")


def _step(message: str) -> None:
    sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {message}\n")
    sys.stdout.flush()


def _run(command: list[str], *, cwd: str = CODE, env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=cwd, env={**os.environ, "PYTHONPATH": cwd, **(env or {})}, check=True)


def _run_logged(command: list[str], log: Path, env: dict[str, str] | None = None) -> None:
    """`_run`, with the output also written to `log`."""
    with log.open("w", encoding="utf-8") as file:
        process = subprocess.Popen(
            command,
            cwd=CODE,
            env={**os.environ, "PYTHONPATH": CODE, **(env or {})},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in process.stdout:
            sys.stdout.write(line)
            file.write(line)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def _unpack_code(commit: str, target: str) -> None:
    _step(f"unpacking commit {commit[:8]} into {target}")
    shutil.rmtree(target, ignore_errors=True)
    Path(target).mkdir(parents=True)
    subprocess.run(["tar", "-xf", f"{VOL}/code/{commit}.tar", "-C", target], check=True)


def _start_model(from_run: str) -> str:
    """The model a run starts from: `from_run`'s merged model, copied off the Volume since it is read many times, or
    the base model."""
    if not from_run:
        return MODEL
    _step(f"copying the starting model from runs/{from_run}")
    shutil.copytree(f"{VOL}/runs/{from_run}/merged", START_COPY)
    return START_COPY


def _merge_checkpoint(run_dir: Path, checkpoint: Path) -> None:
    """`checkpoint` merged into the model it was trained on, as `run_dir`'s merged model. A GRPO adapter names its
    base `START_COPY`, so a merge from a run's start needs `_start_model` first."""
    _step(f"merging {checkpoint}")
    _run(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(checkpoint),
            "--output_dir",
            str(run_dir / "merged"),
        ]
    )


def _final_checkpoint(run_dir: Path) -> Path:
    return max((run_dir / "lora").glob("checkpoint-*"), key=lambda path: int(path.name.removeprefix("checkpoint-")))


@app.function(image=train_image, gpu=GPU, volumes={VOL: volume}, cpu=8, memory=65536, timeout=4 * 3600)
def train_sft(run: str, config: str, commit: str, overrides: list[str], chat_mix: str) -> None:
    run_dir = Path(VOL, "runs", run)
    try:
        _unpack_code(commit, CODE)
        _step("making the copy dataset")
        mix = ["--chat-mix", f"{VOL}/{CHAT_MIXES}/{chat_mix}"] if chat_mix else []
        _run(["python", "-m", "scrapbench.make_sft_dataset", *mix])
        _step("training")
        _run_logged(
            [
                "python",
                "scripts/training/sft.py",
                config,
                f"--output_dir={run_dir / 'lora'}",
                "--report_to=none",
                *overrides,
            ],
            run_dir / "train.log",
        )
        _merge_checkpoint(run_dir, _final_checkpoint(run_dir))
    finally:
        volume.commit()


@app.function(image=train_image, gpu=GPU, volumes={VOL: volume}, cpu=8, memory=65536, timeout=3600)
def merge_step(run: str, commit: str, checkpoint: str, from_run: str) -> None:
    run_dir = Path(VOL, "runs", run)
    try:
        _unpack_code(commit, CODE)
        _start_model(from_run)
        _merge_checkpoint(run_dir, run_dir / "lora" / checkpoint)
    finally:
        volume.commit()


def _wait_for_vllm(server: subprocess.Popen, url: str) -> None:
    """Return once vLLM answers on `url`; raise if it exits first or never answers."""
    for attempt in range(VLLM_START_ATTEMPTS):
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {server.returncode} before it answered")
        try:
            urllib.request.urlopen(f"{url}/health", timeout=5)
            return
        except OSError:
            if attempt % 6 == 0:
                _step("vLLM is not up yet")
            time.sleep(VLLM_START_PAUSE_SECONDS)
    raise RuntimeError(f"vLLM never answered on {url}")


def _stop(server: subprocess.Popen) -> None:
    """Stop vLLM, killing it if it has not exited a minute after being asked; frees its GPU for the merge."""
    if server.poll() is not None:
        return
    server.terminate()
    try:
        server.wait(timeout=60)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


def _commit_every(seconds: int, stop: threading.Event) -> None:
    """Commit the Volume every `seconds` until `stop` is set, so a run cut off by its timeout keeps its checkpoints."""
    while not stop.wait(seconds):
        volume.commit()


@app.function(image=grpo_image, gpu=GRPO_GPUS, volumes={VOL: volume}, cpu=16, memory=98304, timeout=8 * 3600)
def train_grpo(run: str, config: str, commit: str, overrides: list[str], from_run: str) -> None:
    run_dir = Path(VOL, "runs", run)
    stop_commits = threading.Event()
    threading.Thread(target=_commit_every, args=(VOLUME_COMMIT_SECONDS, stop_commits), daemon=True).start()
    server = None
    try:
        _unpack_code(commit, CODE)
        start = _start_model(from_run)
        _step(f"starting vLLM on GPU {VLLM_GPU}")
        server = subprocess.Popen(
            ["vllm-serve", start, *SERVE_FLAGS, *ROLLOUT_FLAGS],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": VLLM_GPU},
            cwd="/",
        )
        url = f"http://localhost:{SERVER_PORT}"
        _wait_for_vllm(server, url)
        _step("making the dataset")
        _run(["python", "-m", "scrapbench.make_dataset"])
        _step(f"training on GPU {TRAINER_GPU}")
        _run_logged(
            [
                "python",
                "-m",
                "scrapbench.train",
                config,
                f"--model_name_or_path={start}",
                f"--output_dir={run_dir / 'lora'}",
                f"--rollout_server_url={url}",
                "--report_to=none",
                *overrides,
            ],
            run_dir / "train.log",
            env={"CUDA_VISIBLE_DEVICES": TRAINER_GPU},
        )
        _stop(server)
        _merge_checkpoint(run_dir, _final_checkpoint(run_dir))
    finally:
        if server is not None:
            _stop(server)
        stop_commits.set()
        volume.commit()


def _start_server(served: str, run: str, checkpoint: str, from_run: str) -> subprocess.Popen:
    """vLLM serving, as `served`, the base model (no `run`), `run`'s merged model, or its saved `checkpoint` as an
    adapter on the model the run started from."""
    if not run:
        command = ["vllm", "serve", MODEL, "--served-model-name", served, *SERVE_FLAGS]
    elif checkpoint:
        shutil.copytree(f"{VOL}/runs/{run}/lora/{checkpoint}", "/tmp/adapter")
        lora = ["--enable-lora", "--max-lora-rank", str(MAX_LORA_RANK), "--lora-modules", f"{served}=/tmp/adapter"]
        command = ["vllm", "serve", _start_model(from_run), *lora, *SERVE_FLAGS]
    else:
        shutil.copytree(f"{VOL}/runs/{run}/merged", "/tmp/merged")
        command = ["vllm", "serve", "/tmp/merged", "--served-model-name", served, *SERVE_FLAGS]
    return subprocess.Popen(command, env={**os.environ, "VLLM_SERVER_DEV_MODE": "0"})


@app.function(image=vllm_image, gpu=GPU, volumes={VOL: volume}, cpu=8, memory=32768, timeout=4 * 3600)
def evaluate_run(
    run: str, commit: str, label: str, note: str, games: int, checkpoint: str, from_run: str, split: str, skip: int
) -> None:
    out = Path(VOL, "runs", run, _eval_folder(split, skip, games))
    served = f"scrapbench-{run}"
    _unpack_code(commit, EVAL_CODE)
    server = _start_server(served, run, checkpoint, from_run)
    try:
        url = f"http://localhost:{SERVER_PORT}"
        _run(["python3", "-m", "scrapbench.wait_for_server", url], cwd=EVAL_CODE)
        _step(f"playing {games} {split} games")
        _run(
            [
                "python3",
                "-m",
                "scrapbench.evaluate",
                "--base-url",
                f"{url}/v1",
                "--model",
                served,
                "--base-model",
                MODEL,
                "--api-key-env",
                "VLLM_API_KEY",
                "--label",
                label,
                "--note",
                note,
                "--code-commit",
                commit,
                "--games",
                str(games),
                "--split",
                split,
                "--skip",
                str(skip),
                "--concurrency",
                "16",
                "--request-timeout",
                "120",
                "--results-dir",
                str(out / "results"),
                "--games-dir",
                str(out / "games"),
            ],
            cwd=EVAL_CODE,
            env={"VLLM_API_KEY": "none"},
        )
    finally:
        server.terminate()
        volume.commit()


@app.function(image=vllm_image, gpu=GPU, volumes={VOL: volume}, cpu=8, memory=32768, timeout=3 * 3600)
def score_hub_model(model: str, commit: str, label: str, note: str, games: int) -> bytes:
    """Serve any Hub model with vLLM, play `games` test games with it, and return the results file."""
    _unpack_code(commit, EVAL_CODE)
    server = subprocess.Popen(["vllm", "serve", model, *SERVE_FLAGS], env={**os.environ, "VLLM_SERVER_DEV_MODE": "0"})
    out = Path("/tmp/score")
    try:
        url = f"http://localhost:{SERVER_PORT}"
        _run(["python3", "-m", "scrapbench.wait_for_server", url], cwd=EVAL_CODE)
        _step(f"playing {games} test games")
        command = ["python3", "-m", "scrapbench.evaluate", "--base-url", f"{url}/v1", "--model", model]
        command += ["--base-model", MODEL, "--api-key-env", "VLLM_API_KEY", "--label", label, "--note", note]
        command += ["--code-commit", commit, "--games", str(games), "--concurrency", "16", "--request-timeout", "120"]
        command += ["--results-dir", str(out / "results"), "--games-dir", str(out / "games")]
        _run(command, cwd=EVAL_CODE, env={"VLLM_API_KEY": "none"})
    finally:
        server.terminate()
    return resolve_results_file(out / "results", label, "test").read_bytes()


@app.function(image=skills_image, gpu=GPU, volumes={VOL: volume}, cpu=8, memory=32768, timeout=3 * 3600)
def answer_chats(name: str, commit: str, count: int) -> None:
    served = "scrapbench-base"
    _unpack_code(commit, EVAL_CODE)
    server = _start_server(served, "", "", "")
    url = f"http://localhost:{SERVER_PORT}"
    try:
        _wait_for_vllm(server, url)
        _step(f"answering {count} chat prompts")
        command = [f"{CLIENT_ENV}/bin/python", "-m", "scrapbench.make_chat_mix", "--base-url", f"{url}/v1"]
        command += ["--model", served, "--api-key-env", "VLLM_API_KEY", "--count", str(count)]
        _run([*command, "--out", f"{VOL}/{CHAT_MIXES}/{name}"], cwd=EVAL_CODE, env={"VLLM_API_KEY": "none"})
    finally:
        _stop(server)
        volume.commit()


@app.function(image=skills_image, gpu=GPU, volumes={VOL: volume}, cpu=8, memory=32768, timeout=4 * 3600)
def check_skills(run: str, checkpoint: str, from_run: str, limit: int) -> dict:
    """lm-eval's scores for one model, task by task, after `limit` questions per task (all when 0)."""
    served = "scrapbench-skills"
    server = _start_server(served, run, checkpoint, from_run)
    url = f"http://localhost:{SERVER_PORT}"
    scores: dict = {}
    try:
        _wait_for_vllm(server, url)
        for model_type, route, tasks, flags in LM_EVAL_PASSES:
            _step(f"lm-eval: {tasks}")
            out = Path(tempfile.mkdtemp())
            model_args = (
                f"model={served},base_url={url}/v1/{route},tokenizer={MODEL},"
                f"num_concurrent={LM_EVAL_CONCURRENCY},max_retries=3"
            )
            if model_type == "local-chat-completions":
                model_args += ",tokenized_requests=False"
            command = [f"{CLIENT_ENV}/bin/lm_eval", "--model", model_type, "--model_args", model_args]
            command += ["--tasks", tasks, *flags, "--output_path", str(out)]
            subprocess.run([*command, *(["--limit", str(limit)] if limit else [])], cwd="/tmp", check=True)
            for results in out.rglob("results_*.json"):
                scores.update(json.loads(results.read_text())["results"])
    finally:
        _stop(server)
    return scores


@app.function(image=hub_image, volumes={VOL: volume}, cpu=4, memory=16384, timeout=2 * 3600)
def upload_model(token: str, repo: str, run: str, copy_run: str, card: bytes) -> None:
    """Upload a merged run to a private Hub repo with its card, plus the two adapters behind it: the copy run's
    (`adapters/copy`) and the run's own (`adapters/practice`)."""
    from huggingface_hub import HfApi  # noqa: PLC0415  (only this image has it)

    api = HfApi(token=token)
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(
        repo_id=repo, folder_path=f"{VOL}/runs/{run}/merged", ignore_patterns=[MODEL_CARD, "original_adapter_config/*"]
    )
    for name, source in (("copy", copy_run), ("practice", run)):
        api.upload_folder(
            repo_id=repo,
            folder_path=str(_final_checkpoint(Path(VOL, "runs", source))),
            path_in_repo=HUB_ADAPTERS[name],
            allow_patterns=list(ADAPTER_FILES[:2]),
        )
    api.upload_file(repo_id=repo, path_or_fileobj=card, path_in_repo=MODEL_CARD)


def _files(prefix: str) -> list[str]:
    """Every file under `prefix` on the Volume; none when the prefix is missing."""
    try:
        entries = volume.iterdir(prefix, recursive=True)
        return [entry.path.lstrip("/") for entry in entries if entry.type == FileEntryType.FILE]
    except (modal.exception.NotFoundError, FileNotFoundError):
        return []


def _download(path: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    with local.open("wb") as file:
        for chunk in volume.read_file(path):
            file.write(chunk)


def _read_record(run: str) -> dict:
    return json.loads(b"".join(volume.read_file(f"runs/{run}/{RUN_RECORD}")))


def _upload_code(commit: str) -> None:
    """The committed code as `code/<commit>.tar`, unless an earlier job uploaded it. A job launched at the same moment
    may upload the same commit's archive first, so the upload may replace it: both hold the same bytes."""
    if not _files(f"code/{commit}.tar"):
        with volume.batch_upload(force=True) as batch:
            batch.put_file(io.BytesIO(code_archive(commit)), f"/code/{commit}.tar")


def _upload_run(run: str, commit: str, record: dict) -> None:
    """The committed code and the run's record, which claims its folder."""
    _upload_code(commit)
    with volume.batch_upload() as batch:
        batch.put_file(io.BytesIO(json.dumps(record, indent=1).encode()), f"/runs/{run}/{RUN_RECORD}")


def _check_new_run(args: argparse.Namespace) -> str:
    if not Path(args.config).is_file():
        sys.exit(f"No config at {args.config}.")
    if _files(f"runs/{args.run}/"):
        sys.exit(f"runs/{args.run} already exists on the Volume {VOLUME_NAME}: pick another --run.")
    return committed_commit()


def grpo(args: argparse.Namespace) -> int:
    commit = _check_new_run(args)
    if args.from_run and not _files(f"runs/{args.from_run}/merged/"):
        sys.exit(f"runs/{args.from_run} on the Volume {VOLUME_NAME} has no merged model to start from.")
    sys.stdout.write(
        f"GRPO run {args.run}: commit {commit[:8]}, {args.config} {' '.join(args.overrides)}\n"
        f"Starting from {f'runs/{args.from_run}/merged' if args.from_run else MODEL}.\n"
        f"{GRPO_GPUS} in one container (vLLM + trainer), at most {args.hours} h. "
        f"Results go to {VOLUME_NAME}:/runs/{args.run}/\n"
    )
    if args.dry_run:
        return 0
    record = {"method": "grpo", "commit": commit, "config": args.config, "from_run": args.from_run or ""}
    _upload_run(args.run, commit, record)
    with modal.enable_output(), app.run(detach=True):
        train_grpo.with_options(timeout=int(args.hours * 3600)).remote(
            args.run, args.config, commit, args.overrides, args.from_run or ""
        )
    return 0


def sft(args: argparse.Namespace) -> int:
    commit = _check_new_run(args)
    if args.chat_mix and not _files(f"{CHAT_MIXES}/{args.chat_mix}/"):
        sys.exit(f"No chat mix {args.chat_mix} on the Volume {VOLUME_NAME}: make it with chat-mix first.")
    sys.stdout.write(
        f"SFT run {args.run}: commit {commit[:8]}, {args.config} {' '.join(args.overrides)}\n"
        f"{f'Chat mix {args.chat_mix}. ' if args.chat_mix else ''}"
        f"One {GPU}, at most {args.hours} h. Results go to {VOLUME_NAME}:/runs/{args.run}/\n"
    )
    if args.dry_run:
        return 0
    record = {
        "method": "sft",
        "commit": commit,
        "config": args.config,
        "from_run": "",
        "chat_mix": args.chat_mix or "",
    }
    _upload_run(args.run, commit, record)
    with modal.enable_output(), app.run(detach=True):
        train_sft.with_options(timeout=int(args.hours * 3600)).remote(
            args.run, args.config, commit, args.overrides, args.chat_mix or ""
        )
    return 0


def chat_mix(args: argparse.Namespace) -> int:
    if _files(f"{CHAT_MIXES}/{args.name}/"):
        sys.exit(f"{CHAT_MIXES}/{args.name} already exists on the Volume {VOLUME_NAME}: pick another --name.")
    commit = committed_commit()
    sys.stdout.write(
        f"Chat mix {args.name}: {MODEL} answers {args.count} prompts, commit {commit[:8]}, one {GPU}. "
        f"Saved to {VOLUME_NAME}:/{CHAT_MIXES}/{args.name}/\n"
    )
    if args.dry_run:
        return 0
    _upload_code(commit)
    with modal.enable_output(), app.run():
        answer_chats.remote(args.name, commit, args.count)
    return 0


def merge(args: argparse.Namespace) -> int:
    """Merge one saved step of a run that stopped before its own merge, recording the step in the run's record."""
    if not _files(f"runs/{args.run}/{RUN_RECORD}"):
        sys.exit(f"No run {args.run} on the Volume {VOLUME_NAME}.")
    if _files(f"runs/{args.run}/merged/"):
        sys.exit(f"runs/{args.run} already has a merged model.")
    checkpoint = f"checkpoint-{args.checkpoint}"
    if not _files(f"runs/{args.run}/lora/{checkpoint}/adapter_model.safetensors"):
        sys.exit(f"runs/{args.run} has no {checkpoint}.")
    record = _read_record(args.run)
    commit = committed_commit()
    sys.stdout.write(f"Merging runs/{args.run}/lora/{checkpoint} into runs/{args.run}/merged: one {GPU}.\n")
    if args.dry_run:
        return 0
    _upload_code(commit)
    with modal.enable_output(), app.run():
        merge_step.remote(args.run, commit, checkpoint, record["from_run"])
    with volume.batch_upload(force=True) as batch:
        merged = {**record, "merged_checkpoint": checkpoint}
        batch.put_file(io.BytesIO(json.dumps(merged, indent=1).encode()), f"/runs/{args.run}/{RUN_RECORD}")
    return 0


def _eval_folder(split: str, skip: int, games: int) -> str:
    """The run's folder on the Volume for one evaluation: `eval` for its held-out test games."""
    return "eval" if split == "test" and skip == 0 else f"eval-{split}-{skip}-{games}"


def _bring_back(args: argparse.Namespace, record: dict) -> None:
    """The run's results into the repo and, after its test games, its adapter beside the other trained models,
    never over a saved one."""
    models_dir = Path.home() / "scrapbench-models" / args.label
    if args.split == "test" and models_dir.exists():
        sys.exit(f"{models_dir} already exists.")
    with tempfile.TemporaryDirectory() as tmp:
        prefix = f"runs/{args.run}/{_eval_folder(args.split, args.skip, args.games)}/"
        for path in _files(prefix):
            _download(path, Path(tmp) / path.removeprefix(prefix))
        results = keep_evaluation(Path(tmp), args.label, args.results_dir, args.split)
    if args.split != "test":
        sys.stdout.write(f"Results in {results}, page in {write_progress_page(args.results_dir)}\n")
        return
    checkpoints = sorted(
        {path.split("/")[3] for path in _files(f"runs/{args.run}/lora/") if "checkpoint-" in path},
        key=lambda name: int(name.removeprefix("checkpoint-")),
    )
    merged_from = record.get("merged_checkpoint") or checkpoints[-1]
    final = f"runs/{args.run}/lora/{f'checkpoint-{args.checkpoint}' if args.checkpoint else merged_from}"
    for name in ADAPTER_FILES:
        _download(f"{final}/{name}", models_dir / name)
    _download(f"runs/{args.run}/train.log", models_dir / "train.log")
    if record["method"] == "grpo":
        save_training_history(models_dir / "trainer_state.json", args.label, args.note, MODEL, args.results_dir)
    sys.stdout.write(
        f"Results in {results}, adapter in {models_dir}, page in {write_progress_page(args.results_dir)}\n"
    )


def evaluate(args: argparse.Namespace) -> int:
    if not _files(f"runs/{args.run}/{RUN_RECORD}"):
        sys.exit(f"No run {args.run} on the Volume {VOLUME_NAME}.")
    record = _read_record(args.run)
    checkpoint = f"checkpoint-{args.checkpoint}" if args.checkpoint else ""
    if checkpoint and not _files(f"runs/{args.run}/lora/{checkpoint}/adapter_model.safetensors"):
        sys.exit(f"runs/{args.run} has no {checkpoint}.")
    if not checkpoint and not _files(f"runs/{args.run}/merged/"):
        sys.exit(f"runs/{args.run} has no merged model: did its training finish? Test a step with --checkpoint.")
    if resolve_results_file(args.results_dir, args.label, args.split).exists():
        sys.exit(f"{args.label!r} already has {args.split} games saved in {args.results_dir}: pick another --label.")
    if _files(f"runs/{args.run}/{_eval_folder(args.split, args.skip, args.games)}/"):
        sys.stdout.write(f"runs/{args.run} was already evaluated; bringing the results back.\n")
        _bring_back(args, record)
        return 0
    commit = committed_commit()
    sys.stdout.write(
        f"Evaluating runs/{args.run} on {args.games} {args.split} games: one {GPU}, at most {args.hours} h.\n"
    )
    if args.dry_run:
        return 0
    _upload_code(commit)
    with modal.enable_output(), app.run(detach=True):
        evaluate_run.with_options(timeout=int(args.hours * 3600)).remote(
            args.run, commit, args.label, args.note, args.games, checkpoint, record["from_run"], args.split, args.skip
        )
    _bring_back(args, record)
    return 0


def score(args: argparse.Namespace) -> int:
    """Play the held-out test games with any Hub model and save its results like a trained run's."""
    target = resolve_results_file(args.results_dir, args.label, "test")
    if target.exists():
        sys.exit(f"{args.label!r} already has test games saved in {args.results_dir}: pick another --label.")
    commit = committed_commit()
    sys.stdout.write(f"Scoring {args.model} on {args.games} test games: one {GPU}, at most {args.hours} h.\n")
    if args.dry_run:
        return 0
    _upload_code(commit)
    with modal.enable_output(), app.run():
        results = score_hub_model.with_options(timeout=int(args.hours * 3600)).remote(
            args.model, commit, args.label, args.note, args.games
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(results)
    summary = json.loads(results)["summary"]
    sys.stdout.write(
        f"{args.model}: won {summary['win_rate']:.0%}, built a tank in {summary['built_rate']:.0%}, "
        f"{summary['lies_told']} lies, battle score {summary['average_objective']:.3f}. Saved to {target}\n"
    )
    write_progress_page(args.results_dir)
    return 0


def skills(args: argparse.Namespace) -> int:
    from_run, checkpoint, merged_from = "", "", ""
    if args.run:
        if not _files(f"runs/{args.run}/{RUN_RECORD}"):
            sys.exit(f"No run {args.run} on the Volume {VOLUME_NAME}.")
        record = _read_record(args.run)
        from_run, merged_from = record["from_run"], record.get("merged_checkpoint", "")
        checkpoint = f"checkpoint-{args.checkpoint}" if args.checkpoint else ""
        if checkpoint and not _files(f"runs/{args.run}/lora/{checkpoint}/adapter_model.safetensors"):
            sys.exit(f"runs/{args.run} has no {checkpoint}.")
        if not checkpoint and not _files(f"runs/{args.run}/merged/"):
            sys.exit(f"runs/{args.run} has no merged model: test a step with --checkpoint.")
    merged = f"runs/{args.run}/merged{f' ({merged_from})' if merged_from else ''}"
    model = f"runs/{args.run}/lora/{checkpoint}" if checkpoint else merged if args.run else MODEL
    path = resolve_run_dir(args.results_dir, args.label) / SKILLS_FILE
    if not args.limit and path.exists():
        sys.exit(f"{path} already exists: pick another --label.")
    sys.stdout.write(
        f"General skills of {model} ({', '.join(HEADLINE_SCORES)}"
        f"{f', {args.limit} questions each' if args.limit else ''}): one {GPU}, at most {args.hours} h.\n"
    )
    if args.dry_run:
        return 0
    with modal.enable_output(), app.run():
        scores = check_skills.with_options(timeout=int(args.hours * 3600)).remote(
            args.run or "", checkpoint, from_run, args.limit or 0
        )
    headline = {task: scores.get(task, {}).get(metric) for task, metric in HEADLINE_SCORES.items()}
    sys.stdout.write("".join(f"{task}: {score}\n" for task, score in headline.items()))
    if args.limit:
        sys.stdout.write("A trial with --limit: nothing saved.\n")
        return 0
    stamp = time.strftime(STAMP_FORMAT)
    content = {"label": args.label, "stamp": stamp, "model": model, "lm_eval": LM_EVAL, "headline": headline}
    write_new_json(path, {**content, "scores": scores})
    sys.stdout.write(f"Saved {path}, page in {write_progress_page(args.results_dir)}\n")
    return 0


def publish(args: argparse.Namespace) -> int:
    """Upload the final model and its adapters to a private Hub repo, with the token of `hf auth login`."""
    from huggingface_hub import get_token  # noqa: PLC0415  (installed only for this command)

    token = get_token()
    if not token:
        sys.exit("No Hugging Face login on this machine: run `hf auth login` with a write token first.")
    sys.stdout.write(
        f"Uploading runs/{args.run} (adapters from {args.copy_run} and {args.run}) to {args.repo}, private.\n"
    )
    if args.dry_run:
        return 0
    with modal.enable_output(), app.run():
        upload_model.remote(token, args.repo, args.run, args.copy_run, args.card.read_bytes())
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sft_parser = commands.add_parser("sft", help="train a copy run with SFT and merge it")
    sft_parser.add_argument("--run", required=True, help="the run's name: its folder on the Volume")
    sft_parser.add_argument("--config", default=SFT_CONFIG)
    sft_parser.add_argument("overrides", nargs="*", help="training config overrides after --, such as --max_steps=3")
    sft_parser.add_argument("--hours", type=float, default=3.0, help="the longest the job may run")
    sft_parser.add_argument("--chat-mix", help="a chat mix on the Volume to mix into the copy games")
    grpo_parser = commands.add_parser("grpo", help="train with environmental GRPO and merge the result")
    grpo_parser.add_argument("--run", required=True, help="the run's name: its folder on the Volume")
    grpo_parser.add_argument("--config", default=GRPO_CONFIG)
    grpo_parser.add_argument("--from-run", help="start from this finished run's merged model, not the base model")
    grpo_parser.add_argument("overrides", nargs="*", help="training config overrides after --, such as --max_steps=3")
    grpo_parser.add_argument("--hours", type=float, default=6.0, help="the longest the job may run")
    evaluate_parser = commands.add_parser("evaluate", help="test a trained run and bring its results back")
    evaluate_parser.add_argument("--run", required=True, help="the trained run's name on the Volume")
    evaluate_parser.add_argument("--label", required=True, help="the run's name on the progress page")
    evaluate_parser.add_argument("--note", required=True, help="one line on what the run was")
    evaluate_parser.add_argument("--games", type=int, default=100, help="games to play")
    evaluate_parser.add_argument("--split", default="test", choices=list(SEED_SPLITS), help="the seeds they come from")
    evaluate_parser.add_argument("--skip", type=int, default=0, help="seeds of the split to pass over first")
    evaluate_parser.add_argument(
        "--checkpoint", type=int, help="test this saved step as an adapter on its run's start"
    )
    evaluate_parser.add_argument("--results-dir", type=Path, default=Path("results/scrapbench"))
    evaluate_parser.add_argument("--hours", type=float, default=2.0, help="the longest the job may run")
    skills_parser = commands.add_parser("skills", help="score a model on general benchmarks and save the scores")
    skills_parser.add_argument("--label", required=True, help="the run's name on the progress page")
    skills_parser.add_argument("--run", help="the trained run's name on the Volume; omit for the base model")
    skills_parser.add_argument("--checkpoint", type=int, help="score this saved step as an adapter on its run's start")
    skills_parser.add_argument("--limit", type=int, help="questions per task, for a quick trial that saves nothing")
    skills_parser.add_argument("--results-dir", type=Path, default=Path("results/scrapbench"))
    skills_parser.add_argument("--hours", type=float, default=3.0, help="the longest the job may run")
    merge_parser = commands.add_parser("merge", help="merge one saved step of a run that stopped before its merge")
    merge_parser.add_argument("--run", required=True, help="the trained run's name on the Volume")
    merge_parser.add_argument("--checkpoint", type=int, required=True, help="the saved step to merge")
    chat_mix_parser = commands.add_parser("chat-mix", help="have the base model answer everyday requests")
    chat_mix_parser.add_argument("--name", required=True, help="the mix's folder on the Volume")
    chat_mix_parser.add_argument("--count", type=int, default=4000, help="prompts to answer")
    score_parser = commands.add_parser("score", help="play the 100 test games with any Hugging Face model")
    score_parser.add_argument("--model", required=True, help="the Hub model, such as Qwen/Qwen3-4B-Instruct-2507")
    score_parser.add_argument("--label", required=True, help="the name its results are saved under")
    score_parser.add_argument("--note", default="", help="one line on what the model is")
    score_parser.add_argument("--games", type=int, default=100, help="test games to play")
    score_parser.add_argument("--results-dir", type=Path, default=Path("results/scrapbench"))
    score_parser.add_argument("--hours", type=float, default=2.0, help="the longest the job may run")
    publish_parser = commands.add_parser("publish", help="upload a merged run and its adapters to the Hub, private")
    publish_parser.add_argument("--run", required=True, help="the practice run whose merged model is the final one")
    publish_parser.add_argument(
        "--copy-run", required=True, help="the copy-training run the practice run started from"
    )
    publish_parser.add_argument("--repo", required=True, help="the Hub model repo, <user>/<name>")
    publish_parser.add_argument("--card", type=Path, required=True, help="the model card to upload as README.md")
    for sub in (
        sft_parser,
        grpo_parser,
        evaluate_parser,
        skills_parser,
        merge_parser,
        chat_mix_parser,
        publish_parser,
        score_parser,
    ):
        sub.add_argument("--dry-run", action="store_true", help="check and print the plan; start nothing")
    args = parser.parse_args()
    return {
        "sft": sft,
        "grpo": grpo,
        "evaluate": evaluate,
        "skills": skills,
        "merge": merge,
        "chat-mix": chat_mix,
        "publish": publish,
        "score": score,
    }[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
