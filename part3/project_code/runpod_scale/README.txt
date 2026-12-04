RunPod Qwen scale comparison

Upload runpod_scale.zip to /workspace and unzip it. Use a GPU-enabled NVIDIA/PyTorch RunPod image.
From the RunPod terminal:
  cd /workspace
  unzip runpod_scale.zip
  cd runpod_scale
  bash run.sh

The script creates an isolated Python 3.12 environment, installs a CUDA 12.8 build of PyTorch 2.9.0 and fixed runtime dependencies, validates the frozen inputs, then runs the two pinned models sequentially.
Both models use FP32, identical zero-shot message contents and raw next-token A/B/C scoring. It reruns both models on GPU; no CPU scores are reused. It does not fine-tune or apply class offsets.

Each model evaluates 9 synthetic sanity-check cases and 74 previously inspected dev items. These are exploratory results, not final held-out test results. The official test and outer evaluation data are not included.

When finished, download runpod_results_<timestamp>.zip before deleting the instance. It contains predictions, metrics, environment details, pinned model versions, frozen inputs, scripts and the inference log. Downloaded model weights and virtual environments are not included.

HF model weights are cached under /workspace/hf-cache unless HF_HOME is set. The container needs internet access to install packages and download the pinned public models. No account password or Hugging Face token is required for these public models.

Package validation was performed locally; CUDA inference has not been run on RunPod by this assistant.
