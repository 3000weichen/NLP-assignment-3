RunPod prompting + LoRA adaptation experiment

Upload runpod_adaptation.zip to /workspace. Run:
  cd /workspace
  unzip runpod_adaptation.zip
  cd runpod_adaptation
  bash run.sh

Default 'all' runs prompting, then LoRA. To split work:
  bash run.sh prompting
  bash run.sh lora
Each invocation creates a distinct timestamped output folder. Do not start multiple copies simultaneously on the same GPU.

Data: 294 fit tweets, 74 dev tweets, original seed-0 fold-0 partitions. No outer-evaluation or official test examples. No LoRA class calibration is performed; its fit set includes the earlier 59 calibration examples, which therefore cannot be treated as independent calibration data after training.

Prompting: fresh zero-shot baseline; 1/3 demonstrations per class x selection seeds 0/3/5; fixed grouped class order. Paired reverse-order control reuses exactly the same three examples as shots1/seed0. Demonstrations are sampled only from fit. Additional temperature 0.5/1.0 x seeds 0/3/5 samples from the restricted A/B/C distribution using saved zero-shot scores; these are not free-form text-generation experiments.

LoRA: four configurations, rank 8/16 x ordinary/class-weighted loss. Alpha=2r, attention q/k/v/o projections, dropout .05, LR .0002, three epochs, microbatch 2 x accumulation 4, training seed 42. Base weights frozen; only adapters optimized. Class weights N_fit/(3*n_class) use fit labels only. Loss is full-vocabulary cross-entropy at the answer token only, multiplied by per-example class weight then averaged. Prompts are not loss targets. All training/inference FP32 with TF32 disabled. The best epoch is selected by dev macro-F1, ties earliest. Results are tuning results, not final unbiased test estimates. Four configurations use only one training seed; uncertainty still needs follow-up.

Self-tests run before GPU work: input hashes and partition isolation; example selection/order control; a tiny randomly initialized Qwen model checks the answer-only weighted objective, adapter gradients/updates and unchanged frozen base weights. These tests are functional gates, not guarantees of classification performance. A negative prompting outcome does not prevent LoRA: it is a separate supervised intervention.

Outputs: prompting predictions, examples, sampling controls, epoch histories, dev predictions, best adapters, trainable/total parameter counts, times, peak allocated VRAM, environment and protocol. At completion download runpod_adaptation_results_<timestamp>.zip before deleting the instance. Adapter weights are included; base model weights are excluded.

The runtime script reuses /workspace/runpod_scale/.venv-runpod and cached Qwen weights if available, installing pinned PEFT and Accelerate. Otherwise it builds a separate environment. Needs a CUDA-enabled instance; a 24GB GPU is the intended target. Actual runtime/VRAM must be measured, not assumed. No GPU adaptation experiment has been executed locally by this assistant.

After results return: compare few-shot variability, order sensitivity, sampling variability, rank/loss tradeoffs and resource costs; freeze the chosen procedure before outer-fold evaluation. OOD, paraphrase robustness, additional stress test and final test remain separate work. See the accompanying oral preparation guide in part3/oral_preparation/project_answers.txt.
