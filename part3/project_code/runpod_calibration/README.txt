RunPod fit-only calibration supplement

Upload runpod_calibration.zip to /workspace. Run:
  cd /workspace
  unzip runpod_calibration.zip
  cd runpod_calibration
  bash run.sh

If /workspace/runpod_scale/.venv-runpod exists, reuse that environment and /workspace/hf-cache weights. Otherwise create an isolated environment and download the pinned model. No password is required.

Only 59 fixed fit-only calibration examples are scored on the pinned Qwen2.5-1.5B model. FP32 and TF32-disabled settings match the original RunPod comparison. A fixed class-offset grid and tie-breaking rule are selected solely on calibration macro-F1. The frozen offsets are saved before evaluating the 74 saved dev score vectors. Neither dev nor test labels select the offsets. No LoRA or parameter training occurs.

The dev logits are reused from the original GPU run. A different GPU may introduce small numerical differences in fresh calibration logits; both hardware environments are recorded. The result remains exploratory because the dev set has been inspected repeatedly.

Download runpod_calibration_results_<timestamp>.zip after completion. Old results are never overwritten. The package has been validated locally; the 59 GPU calibration predictions have not yet been executed by the assistant.
