Matched outer-fold comparison

Upload runpod_outer_comparison.zip to /workspace. Run:
  cd /workspace
  unzip runpod_outer_comparison.zip
  cd runpod_outer_comparison
  bash run.sh

This is a larger evaluation workload than the six-run repeat package: five outer folds, three LoRA training seeds per fold, 15 rank8 ordinary-loss fits in total. Also evaluates zero-shot once per text and one-demonstration-per-class prompting with seeds0/3/5 on every outer fold. No rank/loss/epoch hyperparameter search. Training always ends at epoch3. All inputs are the official TRAIN split, not official validation/test.

Every outer fold matches the saved Project1/2 fit/dev/outer IDs. Each LoRA fit only uses that fold's fit examples. Inner dev curves are stored but do not select checkpoints. Outer labels only score predictions, not training/selection. Few-shot demonstrations come only from the fold fit set. Per-fold seed scores are averaged first, then fold means are summarized; neither overlapping folds nor repeated text predictions are independent trials.

Saved Project1 BoW-MLP1 and Project2 weighted fine-tuned GloVe pooling fold results are included. P1 raw prediction CSV could not be hydrated by OneDrive; P1 split IDs and fold_metrics.csv were readable and matched, so P1 uses stored fold scores. P2 outer predictions were matched by sample ID. This is a comparison of complete procedures: tokenizers, training budgets, objectives and selection rules differ. Historical baseline selection used exploratory CV, so this is not an untouched benchmark. The nine early outer pilot examples and repeated development inspection must be disclosed. Official test is reserved for a later frozen final procedure.

USE_HUB_KERNELS=NO is explicit. Both inference and LoRA use pinned Qwen1.5B FP32 on the same GPU. Adapters are reloaded before outer scoring. Handles unequal last microbatches with exact example-count accumulation weighting. Self-test and protocol checks run before GPU work. Existing /workspace model cache and environment are reused where possible.

Outputs: standard zero-shot scores over461 texts, per-fold demonstrations and few-shot outer predictions, 15 final adapters with inner curves and outer predictions, baseline evidence, method summaries, runtime/software metadata. Final adapters are included in the return ZIP; base weights excluded. A _failed.zip is also generated on a normal script error and is explicitly incomplete.

Robustness data are not included here because review remains pending. Completing this package does not mean OOD/paraphrase/minimal-pair experiments are complete. Do not select a new winner or tune epochs on outer results, then describe them as unbiased. Use official test only after final method and analysis are fixed.

The full GPU workload has not been run locally by the assistant. Downloading weights may dominate runtime on a fresh instance; review data locally before paying for idle GPU time.
