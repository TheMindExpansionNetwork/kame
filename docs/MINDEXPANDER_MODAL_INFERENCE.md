# MindExpander Modal KAME Inference Setup

This fork adds `modal/kame_modal_inference.py`, a safe Modal inference shell for KAME.

## Stages

```bash
cd /opt/data/hermes-agent
source venv/bin/activate
set -a; source /opt/data/.env; set +a

modal run /opt/data/workspace/kame-workbench/kame/modal/kame_modal_inference.py --stage health
modal run /opt/data/workspace/kame-workbench/kame/modal/kame_modal_inference_gpu.py --stage gpu_probe
modal deploy /opt/data/workspace/kame-workbench/kame/modal/kame_modal_inference.py
```

- `health`: CPU-only job, no GPU/model download.
- `/health`: CPU-only web endpoint after deploy.
- `gpu_probe`: checks Torch/CUDA on A10G without loading the KAME model.

## Full server notes

The upstream `kame.server_oracle` path requires:

- `OPENAI_API_KEY` for oracle chat completions.
- Google Cloud Speech-to-Text credentials if ASR is enabled.
- For a no-ASR smoke, pass `--no-enable-asr` to the server path.

The CPU web shell intentionally does not start the full server or load weights on public health checks. A GPU server endpoint should be added only after the fine-tuned/cleaned checkpoint path is available from `kame_finetune` outputs.
