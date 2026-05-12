"""Explicit GPU-gated Modal probes for SakanaAI/KAME.

This file is separate from the CPU health shell because Modal may build every
image referenced in an app file. Running this file is the approval gate for GPU
and heavyweight dependency work.

Examples:
  modal run modal/kame_modal_inference_gpu.py --stage gpu_probe
"""

from __future__ import annotations

import json
import pathlib

import modal

APP_NAME = "mindexpander-kame-inference-gpu"
REPO_LOCAL = pathlib.Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
outputs = modal.Volume.from_name("kame-outputs", create_if_missing=True)

gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "ffmpeg", "libsndfile1", "curl", "build-essential")
    .pip_install("uv")
    .add_local_dir(str(REPO_LOCAL), remote_path="/workspace/kame", copy=True)
    .run_commands("cd /workspace/kame && uv pip install --system -e .")
)


@app.function(image=gpu_image, gpu="A10G", cpu=4, memory=32768, timeout=600, volumes={"/cache": hf_cache, "/outputs": outputs})
def gpu_probe() -> str:
    import torch

    payload = {
        "ok": True,
        "stage": "gpu_probe",
        "torch": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_started": True,
        "model_download_started": False,
    }
    pathlib.Path("/outputs/kame_inference_gpu_probe.json").write_text(json.dumps(payload, indent=2))
    outputs.commit()
    hf_cache.commit()
    return json.dumps(payload, indent=2)


@app.local_entrypoint()
def main(stage: str = "gpu_probe"):
    if stage != "gpu_probe":
        raise SystemExit(f"unknown stage: {stage}")
    print(gpu_probe.remote())
