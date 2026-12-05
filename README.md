# Cross-Script Few-Shot Learning for Low-Resource Handwritten Character Recognition

Version 1.0.0 — historical source and aggregate evidence release.

## Study overview
The study evaluates cross-script few-shot transfer across Yorùbá, Chakma and Nepali using EfficientNet-B0 and DeiT-Tiny, five shot budgets (1, 5, 10, 20, 50) and three seeds. The production registry contains 18 full-data baselines, 90 ImageNet-initialized controls and 180 transfer experiments. Across 180 matched contrasts, 156 are positive and 24 negative, with a mean macro-F1 gain of 10.2336 percentage points. These are descriptive matched comparisons, not independent statistical observations.

![Experimental framework](figures/experimental_framework.png)

## Selected results
![Few-shot learning curves](figures/F04_fewshot_learning_curves.png)

![Transfer gain by shot](figures/F05A_transfer_gain_by_shot.png)

![Architecture and direction](figures/F06_architecture_directional_heatmaps.png)

![Robustness](figures/F08A_overall_robustness.png)

![Computational efficiency](figures/computational_efficiency.png)

See [all figures and source provenance](figures/README.md). Computational results describe the archived benchmark setting, not universal hardware performance.

## Verify archived results
With Python 3.10 or later, from the extracted repository root, run:

```sh
python verify.py
python verify_configs.py
python analyze_registry.py
python verify_contrasts.py
```

These standard-library utilities verify package hashes, parse historical Python source without executing it, verify recovered configurations, and recalculate matched contrasts from archived metrics. Expected: 288 experiments, 90 controls, 180 contrasts, 156 positive and 24 negative, mean macro-F1 gain 10.2335788221 percentage points. They do not reproduce predictions from images.

## Historical training source
The historical directory contains unchanged recovered implementations. Do not run these scripts as-is: they assume historical Colab paths, data layout, checkpoints and GPU support. Never load untrusted checkpoints. One baseline resume path uses unrestricted deserialization. Exact per-run source attribution and end-to-end training reproduction have not been established. See environment_observed.txt for observed versions, not a validated installation lockfile. Eight original standalone configurations are missing; see audit/configuration_reconciliation.csv. No replacements have been fabricated.

## Historical research notebooks
The notebooks directory contains source-only derivatives of both historical research notebooks (105 baseline and 447 continuation code cells). Outputs and execution metadata are excluded. These are not portable executable pipelines; see notebooks/README.md before using them.

## Evidence and availability
The evidence directory contains selected archived tables, production metrics and computational benchmarking records. Sensitivity summaries are archived results, not newly recomputed here. Original images, frozen manifests, few-shot manifests, held-out predictions and checkpoints are not included in this package. A separate evidence archive is required for prediction-level verification. Third-party images are not redistributed. YARS: https://github.com/Oluwashina90/YORUBA-HANDWRITTEN-CHARACTER-DATABASE

Chakma: https://doi.org/10.17632/rzjphbvz9f.6

Nepali: https://www.kaggle.com/bishwaghimire/datasets (uploader listing; exact dataset identifier unresolved).

## Release status
Original code: MIT. Original evidence and documentation: CC BY 4.0. See LICENSE and RELEASE_REVIEW.md. DOI pending until deposited.
