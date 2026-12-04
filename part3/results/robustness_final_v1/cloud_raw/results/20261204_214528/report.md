# Frozen reviewed robustness diagnostics

| System | Synthetic OOD F1 | Original F1 | Rewrite F1 | Prediction consistency | Both-correct pairs |
|---|---:|---:|---:|---:|---:|
| zero_shot | 0.174 | 0.172 | 0.146 | 0.929 | 0.000 |
| one_shot_seed0 | 0.167 | 0.157 | 0.217 | 0.964 | 0.000 |
| lora_rank8_seed0 | 0.452 | 0.884 | 0.850 | 0.964 | 0.375 |
| lora_rank8_seed3 | 0.667 | 0.884 | 0.891 | 0.929 | 0.875 |
| lora_rank8_seed5 | 0.667 | 0.884 | 0.884 | 1.000 | 0.875 |

Synthetic OOD: 18 authored examples, not natural out-of-domain evidence.
Paraphrases: 28 approved rewrites of previously inspected dev examples; 2 rejected before inference.
Minimal pairs: 8 manually reviewed pairs; relation accuracy alone can hide two wrong predictions.
Three LoRA runs share the same data. Seed SD measures training variability, not generalization.
No threshold, instruction, weights, epoch or example selection is optimized on these diagnostics.
Project 1/2 robustness inference and matched outer-fold comparison remain separate work.

## Rank8 ordinary-loss seed summary
synthetic_ood: Macro-F1 0.5952, seed sample SD 0.1237.
paraphrase_original: Macro-F1 0.8841, seed sample SD 0.0000.
paraphrase_rewrite: Macro-F1 0.8752, seed sample SD 0.0217.
