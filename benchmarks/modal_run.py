"""Runs the tests and the benchmarks on a GPU rented from Modal.

    modal run benchmarks/modal_run.py --gpu A100 --command "python benchmarks/step.py --out /out/step.jsonl"

What the command writes in /out comes back in `--out`.
"""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
DICTIONARY_LEARNING = "https://github.com/saprmarks/dictionary_learning/archive/0c9c134.zip"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.16.0", "triton==3.9.0", "safetensors", "pytest", "einops")
    .pip_install("sae-lens==6.61.5", "eai-sparsify==1.3.5")
    .run_commands(f"pip install --no-deps {DICTIONARY_LEARNING}")
    .pip_install("zstandard")
    .add_local_dir(ROOT, "/code", ignore=[".git", "**/__pycache__"])
)
app = modal.App("flash-sae", image=image)


@app.function(timeout=2400, retries=0, max_containers=1)
def execute(command: str) -> tuple[int, dict[str, bytes]]:
    import os
    import subprocess

    os.makedirs("/out", exist_ok=True)
    code = subprocess.run(command, shell=True, cwd="/code").returncode
    return code, {p.name: p.read_bytes() for p in Path("/out").iterdir()}


@app.local_entrypoint()
def main(command: str, gpu: str = "T4", out: str = "results"):
    code, files = execute.with_options(gpu=gpu, cpu=4, memory=16384).remote(command)
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (Path(out) / name).write_bytes(content)
    raise SystemExit(code)
