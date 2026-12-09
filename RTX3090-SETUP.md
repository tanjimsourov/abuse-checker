# RTX 3090 / CUDA 12.7 driver / 12 logical CPU threads

Starting profile for Vast instance 64802802: 24 GiB RTX 3090, 12 logical CPU threads, approximately 32 GB RAM, 229 GB disk. CUDA 12.6 PyTorch 2.10.0 / torchvision 0.25.0 and ONNX Runtime GPU 1.20.1 (CUDA 12.x, cuDNN 9). No host driver upgrade is needed just to try this runtime. Actual driver and real CUDA detector smoke tests are required.

The existing full BF16 Qwen weights and both visual detectors remain enabled. The default 640m profile samples every 1 s, rechecks at 0.5 s within a 4 s radius, and uses a 0.55 NudeNet threshold. Frame limits, source hashing and review policy are unchanged. The existing adaptive CUDA batch fallback preserves all requested frames. Initial 4 frames per inference group; reduce to 2 if repeated memory pressure occurs. Initial 8 library threads (not a hard CPU allocation); compare 4 and 6 in a representative pilot. One model worker per GPU. Do not run karaoke or K2 concurrently. CPU decoding, uploads and model initialization still take time. There is no promised utilization or per-video speed. Models are retained within each scan batch, not across the API's separate scan jobs.

## Native startup on Vast.ai

Install FFmpeg, Python 3.11 with venv, git and Nginx (if you use the HTTPS proxy). If Python 3.11 is absent, install it using your normal environment or uv. Set PYTHON_BIN to the actual Python 3.11 executable. Run:

```bash
bash run-rtx3090-api.sh --check
```

The first invocation installs dependencies and prepares pinned models. The check loads both models and runs real CUDA smoke inference. Do not run the full batch if that fails. If upgrading an existing CUDA 12.8 environment, stop the service first, move `.venv-abuse` aside (for example to a directory outside the checkout), and then rerun the check. Keep models and reports. The new installer does not automatically delete your environment.

After a successful check, inject a new private `ABUSE_CHECKER_API_TOKEN` and use `bash run-rtx3090-api.sh` to bind the private upload API at 127.0.0.1:8765. Configure the authenticated HTTPS proxy as described in API-SETUP.md and BATCH-SETUP.md. The new instance has a different public IP and port; obtain a new certificate for that IP. Do not expose plain HTTP publicly or disable certificate verification.

For direct local scans: `CPU_THREADS=8 BATCH_FRAMES=4 bash run-native.sh --source ./inputs --gpus 0`. For Docker: `docker compose up --build --exit-code-from abuse-checker`; ensure the Docker host has the NVIDIA Container Toolkit and set INPUT_DIR in .env. The Compose workflow is a local scan, not the upload API.

## Pilot and monitoring

Run the Windows upload client with `--max-batches 1` and compare the same representative videos on a separate state/output folder for each configuration. Use `bash run-rtx3090-api.sh --monitor` in a second terminal. Check peak VRAM, scan duration, GPU utilization, technical failures and coverage before selecting the fastest settings. `CPU_THREADS=4 BATCH_FRAMES=2 bash run-rtx3090-api.sh` is the conservative alternative. Reserve space for two uploaded batches and the model weights. With a 229 GB disk, keep the existing 60 GiB per-batch cap and 10 GiB free-space reserve or reduce batch size if necessary. Do not increase both without measuring.

References: https://pytorch.org/get-started/previous-versions/ and https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html .
