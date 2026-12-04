NLP Project 3: stance classification with prompting and LoRA

Task: TweetEval stance_atheism; labels none / against / favor.

Start here
  blog_draft_en.txt              English report draft and evidence index.
  project.ipynb                 Coursework questions.
  current_status.txt            Current completion status and limitations.
  analysis/report_evidence_v1/   Same-dev comparisons, figures and source hashes.
  results/                      Completed experiment outputs; see results/README.txt.

Implementation
  project_code/                 Local diagnostics and cloud experiment scripts.
  project_code/runpod_outer_comparison/  Prepared five-fold comparison; NOT executed.
  robustness_review/            Review UI, reviewed examples and frozen evaluation set.
  tutorial.ipynb, utils/, *.sh  Original tutorial and supporting scripts.

Data and environment
  Main fit/dev partition:294/74 examples. Primary model: pinned Qwen2.5-1.5B-Instruct.
  Cloud procedures declare dependencies and model revision in their local protocols.
  Use USE_HUB_KERNELS=NO and inspect the corresponding run.sh before running.
  Model weights, environments, resource downloads and ZIP uploads are not committed.
  Adapter-dependent inference needs the locally saved adapters or a separately supplied
  copy of them; a code-only Git clone does not include those weights.

Private materials
  oral_preparation/ contains oral answers and Chinese study notes and is ignored by Git.

Interpretation
  Dev was repeatedly inspected. The18-case OOD set is synthetic; paraphrases use28
  reviewed dev examples; stress tests use8 pairs. Treat results as exploratory.
  Do not report the prepared five-fold comparison or optional mitigation as completed.
