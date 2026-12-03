# Unsupervised Autoencoder-Based Detection of Credit Card Fraud

Code for my senior thesis, *Unsupervised Autoencoder-Based Detection of Credit Card Fraud: A Comparison with Isolation Forest and One-Class SVM* (Kavin Kaarthik Prasanna, Physics, Keck Science Department, Claremont McKenna College, December 2026).

An autoencoder is trained only on legitimate transactions and scores each test transaction by its reconstruction error. It is compared with two standard unsupervised baselines, Isolation Forest and One-Class SVM, on the same test set.

## Data

ULB Credit Card Fraud Detection dataset ([Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)): 284,807 transactions over two days, 492 of them fraudulent. The CSV is not included in this repository. Download `creditcard.csv` from Kaggle.

## Scripts

The work was done in four Google Colab notebooks, run in order. Each one is here in two forms: the notebook (`AutoEnco01.ipynb` to `AutoEnco04.ipynb`), which shows the printed results and figures from the final runs under each cell, and a plain Python export of the same code (`01_data_prep.py` to `04_failure_analysis.py`). Each one reads its inputs from and saves its outputs to a Google Drive folder (`PATH` at the top of each file), so change that path to run them elsewhere.

| Script | Notebook | What it does |
|---|---|---|
| `01_data_prep.py` | `AutoEnco01.ipynb` | Loads the data, engineers features (log-Amount, sine/cosine hour of day), splits legitimate transactions 70/15/15 (seed 42), adds all 492 frauds to the test set, and fits the scaler on the training set only |
| `02_autoencoder.py` | `AutoEnco02.ipynb` | Trains the 31-20-14-8-14-20-31 autoencoder (seed 42) with early stopping and saves the reconstruction-error scores and bottleneck codes |
| `03_baselines_eval.py` | `AutoEnco03.ipynb` | Fits Isolation Forest and One-Class SVM, compares all three models (average precision, ROC-AUC, review budgets) and repeats the comparison over five seeds |
| `04_failure_analysis.py` | `AutoEnco04.ipynb` | Profiles caught fraud, missed fraud and false alarms at the 1% review budget, breaks recall down by amount and time of day, projects the bottleneck codes with PCA, and runs the bottleneck-size sweep |

## Split

| Set | Legitimate | Fraud | Total |
|---|---|---|---|
| Training | 199,020 | 0 | 199,020 |
| Validation | 42,647 | 0 | 42,647 |
| Test | 42,648 | 492 | 43,140 |

## Results (as printed in the final runs)

**Main autoencoder (seed 42):** early stopping at epoch 65, best validation loss 0.37048 at epoch 60. The median reconstruction error is 0.2522 for legitimate test transactions; fraud's median is 35.6 times higher.

**Single run (seed 42):**

| Model | Average precision | ROC-AUC | Precision at 1% | Recall at 1% |
|---|---|---|---|---|
| Autoencoder | 0.723 | 0.946 | 0.754 | 0.661 |
| One-Class SVM | 0.679 | 0.950 | 0.759 | 0.665 |
| Isolation Forest | 0.450 | 0.952 | 0.513 | 0.449 |

**Five seeds (0 to 4), mean ± standard deviation:**

| Model | Average precision | ROC-AUC | Precision at 1% | Recall at 1% |
|---|---|---|---|---|
| Autoencoder | 0.738 ± 0.022 | 0.943 ± 0.008 | 0.783 ± 0.040 | 0.686 ± 0.035 |
| One-Class SVM | 0.608 ± 0.051 | 0.950 ± 0.001 | 0.704 ± 0.029 | 0.617 ± 0.025 |
| Isolation Forest | 0.462 ± 0.021 | 0.949 ± 0.002 | 0.521 ± 0.021 | 0.457 ± 0.019 |

Autoencoder average precision by seed: 0.771, 0.717, 0.732, 0.749, 0.722. Isolation Forest: 0.445, 0.493, 0.475, 0.450, 0.448.

**Bottleneck sweep (seeds 0 to 2, mean ± standard deviation).** Only the middle layer changes. The surrounding layers stay at 20 and 14, so at 16 and 32 the narrowest layer is the 14-neuron layer.

| Bottleneck | Average precision | Validation MSE |
|---|---|---|
| 4 | 0.687 ± 0.050 | 0.501 ± 0.027 |
| 8 | 0.740 ± 0.028 | 0.392 ± 0.010 |
| 16 | 0.688 ± 0.085 | 0.363 ± 0.053 |
| 32 | 0.661 ± 0.027 | 0.367 ± 0.019 |

The results come from one dataset covering two days and should be read as an exploratory comparison.
