# Replace files in abuse-checker main

Base inspected on GitHub: `tanjimsourov/abuse-checker`, commit `a9b206761c3e5e5a3ab5c6d42e3837d473e00775`.

This ZIP is an overlay containing complete replacement files, NOT a standalone checkout. Extract into that repository root, keeping all other source files, including the API, clients and model adapters. Back up or merge any local changes to these files first, particularly .env if you changed Docker mount paths. No credentials or models are included. GitHub branch creation was denied by the connector (403), so main was not modified.

Changes: PyTorch CUDA 12.6 and ONNX Runtime GPU 1.20.1; 8 CPU threads (override up to 12 for this machine); 4 initial frames per inference batch (existing adaptive downshift to smaller batches remains active); full BF16 model; unchanged first/second pass sampling and human review semantics; installer locking and version marker; native launcher reuses prepared Python environment. No karaoke, K2 or music-analysis branch added. See RTX3090-SETUP.md for deployment and pilot instructions.

Local verification: launcher regression tests with subprocess stubs; shell syntax; ZIP integrity. No live CUDA, real model inference, package installation, Docker build, API throughput or detection-accuracy test was possible here. The original full repository regression suite was not rerun; run `PYTHONPATH=tools python -m unittest discover -s tests -v` in the updated checkout and perform `bash run-rtx3090-api.sh --check` on the GPU before production.
