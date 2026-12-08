# Model and dependency notes

Reference sources checked 25 November 2026. Verify and retain the exact license files for the binaries/models you deploy. No model weights or third-party source files are redistributed in this package.

| Component | Evidence and implementation choice |
|---|---|
| NudeNet 3.4.2 | Publisher documents bundled 320n and the detect API: https://pypi.org/project/nudenet/ . PyPI metadata says MIT, while current upstream v3/LICENSE is AGPL-3.0: https://raw.githubusercontent.com/notAI-tech/NudeNet/v3/LICENSE . Resolve the exact package/weight terms and your intended integration; do not assume a universally permissive license from the package index. |
| Qwen2.5-VL-7B-Instruct | Official card declares Apache-2.0: https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct . Preparation pins revision cc594898137f460bfe9f0759e9844b3ce807cfb5. Single-frame prompted results are unvalidated triage for this music-video domain. |
| PyTorch/CUDA | Published Torch/torchvision installation pairs: https://pytorch.org/get-started/previous-versions/ . Blackwell support began with the Torch 2.7/CUDA12.8 release: https://pytorch.org/blog/pytorch-2-7/ . |
| ONNX Runtime | Match CUDA/cuDNN families and check the actual initialized provider: https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html . The example keeps the CUDA12 package family below 1.27 and uses Torch's CUDA library preload. |
| Transformers | APIs used: https://huggingface.co/docs/transformers/v4.55.4/en/model_doc/qwen2_5_vl . |
| FFmpeg | Media probing/extraction API: https://ffmpeg.org/ffprobe.html and https://ffmpeg.org/ffmpeg.html . Retain the notices applicable to the actual FFmpeg build. |

The user's existing music license is a separate matter from the licenses of the analysis software and model weights. These notes do not change the established music-license arrangement.
