"""CPU-only Modal inference shell for SakanaAI/KAME.

This file intentionally contains no GPU functions or heavyweight KAME install so
`modal run ... --stage health` and `modal deploy ...` stay cheap and cannot
accidentally build/start GPU inference.

Use `modal/kame_modal_inference_gpu.py` for the explicit GPU probe/server lane.
"""

from __future__ import annotations

import json
import pathlib

import modal

APP_NAME = "mindexpander-kame-inference"
REPO_LOCAL = pathlib.Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
outputs = modal.Volume.from_name("kame-outputs", create_if_missing=True)

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi", "uvicorn")
    .add_local_dir(str(REPO_LOCAL), remote_path="/workspace/kame", copy=True)
)


@app.function(image=cpu_image, cpu=0.25, memory=512, timeout=120, scaledown_window=60)
@modal.asgi_app()
def api():
    from fastapi import FastAPI

    web = FastAPI(title="MindExpander KAME Inference Shell")

    @web.get("/health")
    def health():
        return {
            "ok": True,
            "app": APP_NAME,
            "gpu_started": False,
            "model_download_started": False,
            "note": "CPU health shell only. GPU probes live in modal/kame_modal_inference_gpu.py.",
        }

    return web


@app.function(image=cpu_image, cpu=0.25, memory=512, timeout=120, volumes={"/outputs": outputs})
def health_job() -> str:
    payload = {"ok": True, "stage": "health", "gpu_started": False, "model_download_started": False}
    pathlib.Path("/outputs/kame_inference_health.json").write_text(json.dumps(payload, indent=2))
    outputs.commit()
    return json.dumps(payload, indent=2)


@app.local_entrypoint()
def main(stage: str = "health"):
    if stage != "health":
        raise SystemExit("Only CPU health is available here. Use modal/kame_modal_inference_gpu.py for GPU stages.")
    print(health_job.remote())
