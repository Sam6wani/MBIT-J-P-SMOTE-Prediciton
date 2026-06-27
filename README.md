# README #
# MBTI Personality Prediction Experiment Setup

This repository contains a Python-based machine learning pipeline for MBTI personality prediction from text. The experiments compare baseline and stylistic feature models across the four MBTI dimensions: **E/I**, **S/N**, **T/F**, and **J/P**.

The pipeline supports multiple classifiers and imbalance-handling strategies, including Logistic Regression, Linear Support Vector Classification, LightGBM, SMOTE, Borderline-SMOTE, and ADASYN.

---

## 1. Dataset

The main dataset used in this project is the **Plank and Hovy Twitter MBTI corpus**. Dataset files should be placed inside the `dataset/` directory.

Expected dataset examples:

```text
50g.all
100g.all
200g.all
500g.all
1000g.all
2000g.all
mbti_kaggle_plank_hovy_style_clean.csv
```

For Plank and Hovy-style `.all` files, each row should contain:

```text
MBTI label    gender    tweet count    user text
```

For the Kaggle-style CSV file, the script expects the following columns:

```text
type
clean_posts
```

---

## 2. Required Python Libraries

Install the required dependencies before running the experiments:

```bash
pip install numpy pandas scipy scikit-learn imbalanced-learn nltk spacy lightgbm emoji tqdm transformers
```

The project also uses the original Plank and Hovy feature extraction module. The source folder should be available at:

```text
twitter_mbti-master/src
```

This path is added in the code so that the `Featurizer` module can be imported.

---

## 3. Feature Representations

The experiment pipeline supports the following feature groups:

| Feature matrix | Description |
|---|---|
| `X_ph` | Plank and Hovy-style stable features |
| `X_pos` | Part-of-speech ratio features |
| `X_mixed_word_tag` | Mixed word-tag n-gram features |
| `X_entropy` | Punctuation entropy feature |
| `X_ei_lexicon` | E/I axis lexicon features |
| `X_sn_lexicon` | S/N axis lexicon features |
| `X_jp_lexicon` | J/P axis lexicon features |

The active experiment configuration uses a late-fusion setup with:

```text
X_ph + X_pos + X_mixed_word_tag
```

The default late-fusion feature weights are:

| Feature matrix | Weight |
|---|---:|
| `X_ph` | 0.80 |
| `X_pos` | 0.10 |
| `X_mixed_word_tag` | 0.10 |

---

## 4. Models

The experiments compare three classifier families:

| Abbreviation | Model |
|---|---|
| `LR` | Logistic Regression |
| `SVM` | Linear Support Vector Classification with probability calibration |
| `LGBM` | LightGBM classifier |

Logistic Regression and SVM use class weighting where applicable. LightGBM is configured as a binary classifier with balanced class weights.

---

## 5. Resampling Methods

The experiment configuration includes the following imbalance-handling settings:

| Method | Description |
|---|---|
| `None` | No resampling |
| `Borderline-SMOTE` | Boundary-focused minority over-sampling |
| `ADASYN` | Adaptive Synthetic Sampling |

Resampling should be applied only within the training folds during cross-validation to avoid data leakage. This ensures that synthetic samples are generated only from training data and are not influenced by the test fold.

---

## 6. Evaluation Setup

The experiments use **ten-fold stratified cross-validation**. Stratification preserves the class distribution of each MBTI dimension across folds.

The reported evaluation metrics are:

```text
Macro-F1
Macro-recall
Majority-class baseline
Random baseline
```

Macro-F1 and macro-recall are included because the MBTI dimensions are not perfectly balanced. Accuracy alone may overestimate performance when a model favours the majority class.

---

## 7. Experiment Configuration

Experiments are controlled through the `model_setup.json` file. Each experiment defines:

```text
result_name
model_label
model_type
resampling_method
target MBTI axes
feature matrices
feature weights
```

This configuration-based structure makes the experiments easier to reproduce and extend. New models, feature combinations, or resampling strategies can be added by editing the JSON file instead of rewriting the main execution script.

---

## 8. Running the Experiments

Run the experiment by passing the dataset filename as a command-line argument:

```bash
python long_exec.py 2000g.all
```

Example runs:

```bash
python long_exec.py 50g.all
python long_exec.py 500g.all
python long_exec.py 1000g.all
python long_exec.py 2000g.all
python long_exec.py mbti_kaggle_plank_hovy_style_clean.csv
```

---

## 9. Output Files

For each dataset, the script prints the model comparison table in the terminal and saves the results as a CSV file.

Output files are saved using the following format:

```text
outputs/26-06/mbti_model_comparison_results_<dataset_name>.csv
```

Each output table contains the model name and performance scores for the MBTI dimensions.

---

## 10. Hardware Requirements

A multi-core CPU is recommended because the pipeline performs repeated feature extraction, vectorisation, model training, and ten-fold cross-validation across several experimental conditions.

Minimum recommended specifications:

```text
CPU: Multi-core processor
RAM: 16 GB minimum
Storage: Sufficient space for datasets, feature matrices, and output CSV files
```

Recommended specifications:

```text
CPU: 6 cores or higher
RAM: 32 GB or higher
Storage: SSD preferred
```

Higher memory capacity is recommended when running large n-gram feature spaces, LightGBM models, or resampling-based experiments.

---

## 11. Reproducibility Notes

The main training and validation functions use a fixed random seed of `1234` to improve reproducibility across repeated runs.

Before replication, ensure that:

```text
1. Dataset files are placed inside the dataset/ directory.
2. model_setup.json is located in the project root.
3. The Plank and Hovy feature extraction folder is available at twitter_mbti-master/src.
4. Required Python packages are installed.
5. The output directory exists before saving results.
6. The active feature blocks in long_exec.py match the feature names used in model_setup.json.
```

If lexicon-based features are enabled in `model_setup.json`, the corresponding lexicon feature extraction blocks must also be enabled in the execution script.

---

## 12. Suggested Project Structure

```text
project_root/
│
├── dataset/
│   ├── 50g.all
│   ├── 100g.all
│   ├── 200g.all
│   ├── 500g.all
│   ├── 1000g.all
│   └── 2000g.all
│
├── outputs/
│   └── 26-06/
│
├── twitter_mbti-master/
│   └── src/
│
├── function_initializer.py
├── long_exec.py
├── model_setup.json
└── README.md
```

