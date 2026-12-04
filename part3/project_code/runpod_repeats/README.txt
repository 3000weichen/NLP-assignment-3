LoRA training-seed replication

Upload runpod_repeats.zip to /workspace. Run:
  cd /workspace
  unzip runpod_repeats.zip
  cd runpod_repeats
  bash run.sh

Six runs: ranks8/16 x training seeds0/3/5, ordinary answer-token loss only, three fixed epochs, original fit294/dev74. The primary checkpoint is always epoch3; no per-seed best-dev-epoch selection. Each run saves a final_adapter and final_epoch.json, plus all epoch curves and dev predictions. Do not select an unusually high intermediate epoch from these repeats.

USE_HUB_KERNELS=NO is explicit for self-test, fresh zero-shot baseline, training and evaluation. Qwen1.5B model revision, FP32 and TF32-disabled settings remain fixed. The original seed42 best-epoch results are a separate historical reference and are not pooled into the predeclared three-seed summary. Mean/SD describe training-seed variation on one inspected dev set, not statistical independence or generalization.

The script reuses the existing GPU environment and model cache when possible. Standard input, class-loss and frozen-base self-tests run before the six GPU jobs. No OOD, paraphrase or official-test data are included. No post-LoRA calibration on the old fit calibration subset.

On normal success download runpod_repeats_results_<timestamp>.zip. If inference/training exits with an error, a _failed.zip is also created with partial outputs, log and exit status; it is not a completed experiment. Download it for diagnosis. The script does not automatically stop or terminate the Pod. Base weights and environments are excluded; final adapter weights are included.

This package has been prepared/tested locally using a tiny random model; six full GPU training runs have not been executed by the assistant. Prepare robustness data locally while GPU is stopped. Start GPU only when ready to submit.
