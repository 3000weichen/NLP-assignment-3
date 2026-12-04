FROZEN REVIEWED ROBUSTNESS EVALUATION - NO RETRAINING

Upload runpod_robustness.zip to /workspace on a GPU Pod, then run:
    cd /workspace
    unzip runpod_robustness.zip
    cd runpod_robustness
    bash run.sh

Existing adapters are included: rank8, ordinary loss, fixed epoch3, seeds0/3/5.
Only base Qwen2.5-1.5B weights may need downloading; reuse your existing Pod cache.
Default HF_HOME=/workspace/hf-cache matches the earlier packages. Override HF_HOME
only if you intentionally stored your previous model cache elsewhere.

The run evaluates zero-shot, one-shot/class selection seed0, and all three adapters.
90 inputs/system: 18 synthetic OOD + 28 originals + 28 approved rewrites + 16 pair sides.
No training, dev checkpoint selection, calibration or official test access occurs.
It uses the original instruction, ABC map and FP32 standard kernels (TF32 disabled).

The three human-reviewed JSONL files and original source manifest are preserved.
Two paraphrases were rejected before inference. Frozen export and SHA256 hashes
are checked before the run. Rejected examples never enter the diagnostic metrics.

Download runpod_robustness_results_DATE_TIME.zip when complete. Check status says
completed=true. A failed ZIP preserves logs and partial output; it is not a complete run.
Report is results/DATE_TIME/report.md. Full predictions, per-class metrics,
paraphrase consistency / correct-to-wrong rates and pair correctness are saved.

Interpretation: the OOD set is SYNTHETIC style shift, not natural external data.
Paraphrases derive from inspected dev. This is exploratory diagnostic evidence.
Seed SD is training variability, not uncertainty over the deployment population.
Project1/2 robustness and five-fold matched model comparison are still separate.
