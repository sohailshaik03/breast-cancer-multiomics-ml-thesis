# Breast Cancer Multi-Omics Outcome Classification

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)
[![License: MIT](https://img.shields.io/badge/code%20licence-MIT-green)](LICENSE)

MSc Bioinformatics thesis project, University of West London (2024), with a leakage-corrected re-analysis (2026).

> **Research and educational use only.** This is a retrospective machine-learning exercise on a public dataset. It is not a diagnostic or prognostic medical device.

## Summary

Four supervised classifiers were compared for predicting recorded patient vital status from 1,936 molecular features in 705 breast cancer samples. **Random Forest was the best-performing model by accuracy** in both the original thesis (90.07%) and the corrected re-analysis (89.36%).

The re-analysis also showed that high accuracy hides weak performance on the rare outcome. Only 13% of patients have label 1, and the models found 21–37% of them.

## Repository contents

| Path | Description |
| --- | --- |
| `BRCA.py` | Current, leakage-corrected analysis (2026) |
| `results/` | Metrics, run log and figures from `BRCA.py` |
| `leakage_check.py` | Runs every combination of split and scaler fit, to separate the effect of each 2026 correction |
| `results/leakage_check.csv` | Output of `leakage_check.py` for all four models |
| `original-2024/BRCA_2024.py` | Original thesis script, as run on Kaggle in 2024 |
| `original-2024/results/` | Metrics, run log and figures from the original script |
| `data.csv` | Feature matrix and `vital.status` labels |
| `thesis.docx` | Thesis document, revised in 2026 to report the corrected re-analysis |
| `requirements.txt` | Python dependencies |
| `LICENSE` | MIT licence for the code |

## Dataset

A public TCGA-derived breast cancer dataset distributed on Kaggle (`brca-multiomics-tcga`). It has 705 samples, 1,936 features and one binary outcome, `vital.status`.

| `vital.status` | Samples | Share |
| --- | ---: | ---: |
| 0 | 611 | 86.7% |
| 1 | 94 | 13.3% |

Features fall into four blocks by prefix. The Kaggle file has no data dictionary, so the meanings below are read from the column names (gene or antibody names after the prefix) and from the values in each block.

| Prefix | Columns | Values in the file | Data type |
| --- | ---: | --- | --- |
| `rs_` | 604 | Continuous, 0 to 21 | RNA-seq gene expression, on a log scale |
| `cn_` | 860 | Whole numbers from −2 to 2 | Gene copy number, from −2 (deep deletion) to 2 (amplification) |
| `mu_` | 249 | 0 or 1 | Somatic mutation in the gene (1 = mutated) |
| `pp_` | 223 | Continuous, about −6 to 7 | Protein level from a reverse-phase protein array (RPPA), named by antibody |

## Original thesis results and the 2026 correction

### What changed

The original 2024 script made two preprocessing choices that are now known to bias evaluation.

1. **Scaling before splitting.** `StandardScaler` was fitted on all 705 samples before the train/test split. The test samples therefore influenced the preprocessing applied to the training data. This is data leakage.
2. **No stratification.** The split did not preserve the class balance. The test set happened to contain 16 positive cases instead of the 19 a stratified split gives.

The corrected `BRCA.py` uses a stratified split and fits the scaler on the training data only. Models, settings and the random seed are otherwise unchanged.

### Side-by-side results

Test set of 141 samples in both runs.

| Model | Accuracy 2024 | Accuracy 2026 | Class-1 recall 2024 | Class-1 recall 2026 | ROC-AUC 2024 | ROC-AUC 2026 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest** | **0.9007** | **0.8936** | 0.1875 | 0.2105 | 0.4965 | 0.6564 |
| Neural network (MLP) | 0.8936 | 0.8794 | 0.2500 | 0.3158 | 0.5685 | 0.5846 |
| Linear SVM | 0.8440 | 0.8298 | 0.2500 | 0.3684 | 0.5935 | 0.6700 |
| Gradient Boosting | 0.8936 | 0.8865 | 0.1875 | 0.3684 | 0.5620 | 0.6562 |

Random Forest has the highest accuracy in both runs. The small drop in accuracy after the correction is expected once leakage is removed.

### How to read these numbers

Accuracy is misleading here. In the 2024 test set, 125 of 141 patients were class 0. A model that always predicts class 0 would score 88.65% and find no class-1 patients. Random Forest scored 90.07% but found 3 of the 16 class-1 patients.

The more informative measures are class-1 recall, F1-score and ROC-AUC, all reported in `results/model_metrics.csv`.

### What each correction changed on its own

`BRCA.py` made both corrections at once. `leakage_check.py` runs every combination of split and scaler fit, with the models, settings and random seed unchanged. Results for all four models are in `results/leakage_check.csv`.

| Split | Scaler fitted on | Random Forest accuracy | Random Forest ROC-AUC | Neural network accuracy |
| --- | --- | ---: | ---: | ---: |
| Random (as in 2024) | All 705 samples (leak) | 90.07% | 0.497 | 89.36% |
| Random | Training samples only | 90.07% | 0.497 | 89.36% |
| Stratified | All 705 samples (leak) | 89.36% | 0.641 | 86.52% |
| Stratified (as in 2026) | Training samples only | 89.36% | 0.640 | 87.94% |

- **The leak was real but small.** On the same split, fitting the scaler on the training samples only changed accuracy by at most 1.4 percentage points (the neural network on the stratified split) and ROC-AUC by at most 0.006, in any model. Standard scaling passes only each feature's mean and standard deviation from the test samples into training.
- **The split mattered more.** Changing which patients were in the test set moved the Random Forest ROC-AUC from 0.50 to 0.64. A single test set of 141 patients is unstable, which is why repeated or nested stratified cross-validation is the better design.
- **The 2024 numbers reproduce.** The first row matches the published 2024 accuracy of all four models. These figures come from a Linux run, so the Random Forest ROC-AUC on the 2026 setup is 0.640 rather than the published 0.656 (see the reproducibility check below), and the Gradient Boosting ROC-AUC on the 2024 setup is 0.550 against 0.562 from the original Kaggle run.

## Current results in full (2026)

| Model | Accuracy | Class-1 precision | Class-1 recall | Class-1 F1 | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.8936 | 1.0000 | 0.2105 | 0.3478 | 0.6564 |
| Neural network (MLP) | 0.8794 | 0.6000 | 0.3158 | 0.4138 | 0.5846 |
| Linear SVM | 0.8298 | 0.3684 | 0.3684 | 0.3684 | 0.6700 |
| Gradient Boosting | 0.8865 | 0.6364 | 0.3684 | 0.4667 | 0.6562 |

## Research question and data: a known mismatch

The thesis title refers to **early detection** of breast cancer. Detection means separating people with cancer from people without it, which needs healthy or normal-tissue controls.

This dataset contains only breast cancer patients, labelled by vital status. It can answer a **prognosis** question (which patients have a poorer outcome), not a detection question. The results above should be read as outcome classification.

A detection study would use, for example, TCGA-BRCA tumour samples with matched normal tissue, or a GEO cohort with healthy controls. A stronger prognosis study would use survival methods that account for follow-up time.

## Methods not used

The thesis text describes several methods as proposed or as general background. None of the following was run, in either version of the code:

- **Cross-validation and hyperparameter tuning.** The 2024 script imports `GridSearchCV`, `cross_val_score` and `LassoCV` but never calls them. Every model uses fixed settings and one train/test split.
- **Feature selection.** All 1,936 features go into every model; there is no Lasso, recursive feature elimination or other selection step.
- **Model interpretation.** No SHAP, LIME or feature-importance analysis, so the project does not identify biomarkers.
- **Other models and data.** No XGBoost (Gradient Boosting is scikit-learn's `GradientBoostingClassifier`), no raw TCGA files (only the preprocessed Kaggle matrix), no batch-effect check and no survival analysis.

## Limitations

- **Single split.** Results come from one train/test split and change with a different split; changing the split alone moved the Random Forest ROC-AUC from 0.50 to 0.64 (see above).
- **High dimensionality.** There are 1,936 features for 705 samples, with no feature selection inside cross-validation, so overfitting is likely.
- **Class imbalance.** No resampling, class weighting or threshold tuning was used.
- **Outcome definition.** Vital status ignores follow-up time. Patients alive at last contact may still have an event later.
- **No external validation.** No independent cohort, calibration analysis or clinical evaluation was performed.

## Reproduce

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python BRCA.py | tee results/run.log
python leakage_check.py
```

`BRCA.py` reads `data.csv` from the repository folder and writes the metrics table and figures to `results/`. `leakage_check.py` writes `results/leakage_check.csv` and takes about a minute. It prints the classification reports and confusion matrices; the `tee` command saves that output as `results/run.log`. The original script, `original-2024/BRCA_2024.py`, reads the Kaggle input path and must be run on Kaggle or with that path changed.

Original Kaggle notebook: https://www.kaggle.com/code/shaiksohaik03/brca-multi-omics-model/notebook

### Reproducibility check

The published `results/` were produced on macOS with Python 3.13 and scikit-learn 1.9. An independent re-run on Linux (Python 3.13.18, scikit-learn 1.9.1, NumPy 2.5.5, pandas 3.1.1, matplotlib 3.11.2, seaborn 0.13.2) reproduced every accuracy, precision, recall, F1 score and confusion matrix exactly. The only difference was the Random Forest ROC-AUC: 0.640 on Linux against 0.656 published. Tree construction is sensitive to tiny floating-point differences between platforms, which shift the predicted probabilities without changing any predicted label.

## Licence

The code (`BRCA.py`, `original-2024/BRCA_2024.py`) is released under the [MIT Licence](LICENSE). `data.csv` is a copy of the public Kaggle dataset `brca-multiomics-tcga`, derived from The Cancer Genome Atlas, and remains under its original terms. The thesis document is the author's own work and is not covered by the code licence.

## Thesis reference

*Development of a Machine Learning-Based Diagnostic Tool for Early Detection of Breast Cancer using Multi-Omics Data Integration.* MSc Bioinformatics thesis, University of West London (2024).
