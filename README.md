# A Multidimensional Benchmarking Framework for Tabular Foundation Models in Healthcare Predictive Analytics

This repository provides the complete experimental code, preprocessed datasets, and evaluation pipeline for benchmarking four tabular foundation models (TabFM, TabPFN, TabDPT, and TabICL) against classical machine learning baselines (Logistic Regression and XGBoost, alongside their Platt-recalibrated counterparts) across ten cleaned, natural-prevalence healthcare classification cohorts.

The framework implements frozen 3-fold stratified cross-validation, leak-free training-prevalence thresholding for imbalanced cohorts, pooled out-of-fold evaluation, 20 standardized metrics, equal-weight composite evaluation (Clinical Model Evaluation Score, CMES), a unified Gaussian perturbation sweep (alpha from 0.00 to 0.50), a within-cohort data-efficiency scaling analysis (10% to 100%), and a classification threshold sensitivity analysis.

---

## Repository Structure

```text
├── raw_predictions/                  # All csv files related to model results, predictions, noise grid, etc.
├── preprocessed_datasets/            # Ten cleaned, natural-prevalence clinical cohorts
├── codes/           
├── Baseline_Codes.py                 # Runs Logistic Regression and XGBoost (uncalibrated and calibrated)
├── TabFM_Codes.py                    # Runs TabFM across all ten benchmark datasets
├── TabPFN_Codes.py                   # Runs TabPFN across all ten benchmark datasets
├── TabDPT_Codes.py                   # Runs TabDPT across all ten benchmark datasets
├── TabICL_Codes.py                   # Runs TabICL across all ten benchmark datasets
├── Figures_and_Tables.py             # Generates Tables 1, 5-13 and Figures 1-8, 11
├── LogiReg_XGBoost_Scaling.py        # Runs scaling analysis for Logistic Regression and XGBoost
├── TabFM_Scaling.py                  # Runs scaling analysis for TabFM
├── TabPFN_Scaling.py                 # Runs scaling analysis for TabPFN
├── TabDPT_Scaling.py                 # Runs scaling analysis for TabDPT
├── TabICL_Scaling.py                 # Runs scaling analysis for TabICL
├── Scaling_Plot.py                   # Generates Figure 9 (Scaling Curves)
├── Sensitivity_Analysis.py           # Generates Figure 10 (Threshold Sensitivity Analysis)
└── README.md
```

---

## Step-by-Step Replication Guide (Google Colab)

All scripts are self-contained and designed to execute in single Google Colab cells. A GPU runtime (T4, V100, or A100) is strongly recommended for tabular foundation models.

### Step 0: Environment Setup and Data Placement

1. Open a new Google Colab notebook and select **Runtime > Change runtime type > T4 GPU** (or higher).
2. Clone this repository or upload the ten cleaned CSV files from the `Preprocessed Datasets/` folder directly into the Colab root directory (`/content/`):
   - `alzheimers_disease_data_preprocessed.csv`
   - `arrhythmia_data_preprocessed.csv`
   - `autism_screening_data_preprocessed.csv`
   - `copd_data_preprocessed.csv`
   - `diabetes_data_preprocessed.csv`
   - `heart_disease_uci_preprocessed.csv`
   - `hepatitis_c_data_preprocessed.csv`
   - `liver_patient_preprocessed.csv`
   - `stroke_data_preprocessed.csv`
   - `thyroid_disease_data_preprocessed.csv`
3. Install required baseline packages:
   ```bash
   pip install optuna xgboost scikit-learn scipy pandas numpy matplotlib
   ```
4. For each tabular foundation model, install its respective pinned environment as instructed inside each model script.

---

### Step 1: Execute Primary Benchmark Models

Run the following scripts in Colab to fit all models across the ten cohorts, perform inner-fold hyperparameter tuning and recalibration for baselines, inject the unified Gaussian perturbation grid, and archive all outputs. Each script saves three files per model: `<Model>_Results.csv`, `<Model>_Noise_Grid.csv`, and `<Model>_Predictions.csv`.

1. **Classical Baselines:**
   - Execute `Baseline_Codes.py` in Colab.
   - Tunes Logistic Regression and XGBoost via 100 Optuna trials over 3 inner folds, fits training-fold Platt calibrators via internal 3-fold cross-validation, and saves output files for `Logistic Regression`, `XGBoost`, `LogReg_Calibrated`, and `XGBoost_Calibrated`.

2. **Tabular Foundation Models (run each script in order):**
   - Execute `TabFM_Codes.py` to evaluate TabFM.
   - Execute `TabPFN_Codes.py` to evaluate TabPFN.
   - Execute `TabDPT_Codes.py` to evaluate TabDPT.
   - Execute `TabICL_Codes.py` to evaluate TabICL.

*Note: All output files will be saved in `/content/`.*

---

### Step 2: Generate Primary Figures, Tables, and Statistical Tests

Once all six primary model outputs (and the two calibrated baselines) are present in `/content/`:

1. Execute `Figures_and_Tables.py`.
2. This script automatically:
   - Audits all CSV files for completeness and zero missing values.
   - Computes equal-weight CMES (FCS = 1 - FC) and builds `Composite_Results.csv` and `Noise_Grid_All_Models.csv`.
   - Executes the omnibus Friedman test, Kendall's W, and post-hoc Wilcoxon tests with Holm-Bonferroni correction for both primary and Platt-recalibrated baseline comparisons.
   - Exports formatted summary CSVs: Table 1 (Cohort Stratification), Table 5 (20-Metric Aggregation), Table 6 (Metric Win Counts), Tables 7-9 (Primary Statistical Comparisons), Tables 10-11 (Recalibrated Baseline Comparisons), Table 12 (Sample-Size Ordering), and Table 13 (Perturbation Spectrum).
   - Generates and saves high-resolution publication figures (PNG and PDF):
     - **Figure 1:** Overall CMES Heatmap, Paired Gains, and Rank Distributions.
     - **Figure 2:** Dimension-Specific Composite Profiles (FCS, PPCS, PCCS, RCS).
     - **Figure 3:** Pooled Out-of-Fold AUROC (with 95% Bootstrap CIs), Sensitivity vs. Specificity, and PPV vs. NPV.
     - **Figure 4:** Calibration Error (ECE bubble size), Brier Score, NLL Distributions, and Calibration Slope vs. Intercept.
     - **Figure 5:** Disparate Impact by Dataset (0.80 threshold), Mean Disparity Heatmap, and Fairness vs. Discrimination.
     - **Figure 6:** Robustness to Feature Noise at alpha = 0.10.
     - **Figure 7:** Critical-Difference Diagram, Holm-Adjusted p-Value Matrix, and Rank Trajectories.
     - **Figure 8:** Performance Across Cohort Sample Size N (251 to 4,908).
     - **Figure 11:** Unified Perturbation-Magnitude Sweep across alpha in [0.00, 0.50].

---

### Step 3: Run Data-Efficiency Scaling Analysis (10% to 100%)

To evaluate few-shot sample efficiency across moderate (Alzheimers), imbalanced (Thyroid), and severely imbalanced (Stroke) clinical regimes:

1. Execute the scaling scripts for each model family:
   - Run `LogiReg_XGBoost_Scaling.py` (evaluates Logistic Regression and XGBoost across 10%, 30%, 50%, 70%, and 100% training subsets on fixed 20% test partitions).
   - Run `TabFM_Scaling.py`.
   - Run `TabPFN_Scaling.py`.
   - Run `TabDPT_Scaling.py`.
   - Run `TabICL_Scaling.py`.
2. Execute `Scaling_Plot.py`:
   - Aggregates test-set F1-score trajectories across all training subsets.
   - Generates and saves **Figure 9** (`scaling_analysis.png` and `.pdf`).

---

### Step 4: Run Classification Threshold Sensitivity Analysis

To verify that the prevalence-aware threshold rule for imbalanced cohorts (Stroke, Thyroid, Hepatitis) does not artificially alter model rankings:

1. Ensure the six primary `<Model>_Predictions.csv` files are located in `/content/`.
2. Execute `Sensitivity_Analysis.py`.
3. This script:
   - Evaluates nine threshold rules strictly on Stroke, Thyroid, and Hepatitis (0.5x, 0.75x, 1.0x [primary], 1.25x, 1.5x, 2.0x training prevalence, and fixed cutoffs 0.20, 0.30, and 0.50), while keeping the other seven cohorts fixed at 0.50.
   - Evaluates all threshold-dependent pooled out-of-fold metrics with zero retraining.
   - Confirms that fixed 0.50 creates undefined metrics on Stroke due to zero positive predictions, whereas prevalence-aware cutoffs maintain complete cohort validity.
   - Generates and saves **Figure 10** (`f_threshold_robustness.png` and `.pdf`).

---

## Hardware and Dependencies

- **Operating System:** Ubuntu 22.04 LTS (tested on Google Colab).
- **Python Version:** 3.10+
- **Key Libraries:**
  - `torch >= 2.0.0`
  - `optuna >= 3.3.0`
  - `xgboost >= 1.7.0`
  - `scikit-learn >= 1.3.0`
  - `scipy >= 1.11.0`
  - `pandas >= 2.0.0`
  - `numpy >= 1.24.0`
  - `matplotlib >= 3.7.0`
- **Tabular Foundation Model Packages:**
  - TabFM: `tabfm == 1.0.0`
  - TabPFN: `tabpfn == 2.0.0`
  - TabDPT: `tabdpt == 1.3`
  - TabICL: `tabicl == 2.0`

---

## License and Ethical Compliance

All datasets used in this study are secondary, de-identified public healthcare datasets obtained from the UCI Machine Learning Repository and Kaggle, utilized in strict compliance with their open-access licenses. Institutional review board approval and patient informed consent were exempt under applicable regulations.
