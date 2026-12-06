# Prediction of Students' Academic Performance Using the Random Forest Algorithm

Individual project for [course name], [your name], [date].

## Overview
This project predicts whether a secondary-school student passes (final grade G3 >= 10 on a 0-20 scale)
using a Random Forest classifier. It is compared against Logistic Regression, a Decision Tree and a
majority-class baseline, in two scenarios:

- **Scenario A:** with the first- and second-period grades (G1, G2)
- **Scenario B:** without G1 and G2, using only demographic, social and school-related features

## Dataset
UCI *Student Performance* dataset (Cortez & Silva, 2008), also available on Kaggle.

| Dataset | Students | Attributes | Pass rate |
|---|---|---|---|
| Math | 395 | 33 | 67.1% |
| Portuguese | 649 | 33 | 84.6% |

No missing values or duplicate rows. The classes are imbalanced, so a model that predicts
"pass" for everyone already reaches 67.1% (Math) and 84.6% (Portuguese) accuracy.

## Project structure
```
data/                      student-mat.csv, student-por.csv
figures/                   saved plots
main.ipynb                 full analysis notebook
results_holdout.csv        hold-out test results
results_cv.csv             repeated cross-validation results
g1g2_impact_tuned_rf.csv   Scenario A vs B comparison (tuned Random Forest)
requirements.txt
environment.yml
```

## Run
1. Create and activate the environment:
   `conda env create -f environment.yml` then `conda activate ml`
   (or: `conda create -n ml python=3.13`, `conda activate ml`, `pip install -r requirements.txt`)
2. Make sure `student-mat.csv` and `student-por.csv` are in the `data/` folder
3. Open `main.ipynb` in VS Code, select the `ml` kernel, and Run All

## Method
- Target: pass = 1 if G3 >= 10, else 0. G3 is never used as a feature.
- Categorical features are one-hot encoded inside a scikit-learn `Pipeline`
  (scaling is only used for Logistic Regression; Random Forest does not need it).
- 80/20 stratified train/test split, `random_state=42`.
- Random Forest tuned with `RandomizedSearchCV` (30 candidates, 5-fold stratified CV on the
  training set only, scoring = ROC-AUC).
- Hold-out metrics: accuracy, precision, recall, F1, ROC-AUC, and recall of the failing class.
- Repeated 5-fold cross-validation (3 repeats) on the full data for the models without tuning.
- Feature importance: permutation importance on the test set (metric: drop in ROC-AUC).

## Results

### Tuned Random Forest, hold-out test set
| Dataset | Scenario | Accuracy | ROC-AUC | F1 | Recall of failing class |
|---|---|---|---|---|---|
| Math | A: with G1, G2 | 0.886 | 0.942 | 0.909 | 0.962 |
| Math | B: without G1, G2 | 0.671 | 0.626 | 0.783 | 0.231 |
| Portuguese | A: with G1, G2 | 0.892 | 0.932 | 0.937 | 0.600 |
| Portuguese | B: without G1, G2 | 0.792 | 0.648 | 0.880 | 0.200 |

### Cross-validation (5-fold x 3 repeats): accuracy / ROC-AUC
| Dataset | Scenario | Logistic Regression | Decision Tree | Random Forest (default) |
|---|---|---|---|---|
| Math | A | 0.921 / 0.975 | 0.884 / 0.919 | 0.905 / 0.972 |
| Math | B | 0.685 / 0.673 | 0.683 / 0.578 | 0.695 / 0.692 |
| Portuguese | A | 0.919 / 0.952 | 0.918 / 0.878 | 0.927 / 0.968 |
| Portuguese | B | 0.846 / 0.788 | 0.827 / 0.716 | 0.848 / 0.839 |

### Main findings
- With G1 and G2, all models perform well (ROC-AUC about 0.92-0.98). Random Forest is comparable to
  Logistic Regression: the differences are within one cross-validation standard deviation.
- G2 is by far the most important feature in Scenario A. G1 gets a lower score because it is
  strongly correlated with G2.
- Without G1 and G2, accuracy is close to the majority-class baseline. The models retain only weak
  ranking ability (ROC-AUC about 0.63-0.84), with Random Forest best in both datasets in the CV results.
- Without previous grades, the models detect only a small share of failing students (recall 0.20-0.23
  for the tuned Random Forest), so they are not reliable for individual early-warning decisions.
- Past class failures is the most important non-grade predictor in both datasets (Scenario B).

## Limitations
- Small datasets and small test sets (79 and 130 students): single-split differences of one or two
  students are not meaningful.
- Data comes from two schools in one country; results may not generalise.
- G3 = 0 likely reflects students who dropped out or did not sit the exam.
- Math and Portuguese files contain many of the same students, so they are not independent samples.
- Feature importance shows association, not causation. Personal attributes (e.g. sex, family
  background) should not be used to label or limit students.

## References
- Cortez, P., & Silva, A. (2008). Using data mining to predict secondary school student performance.
  *Proceedings of the 5th Future Business Technology Conference.*
- Breiman, L. (2001). Random Forests. *Machine Learning, 45*(1), 5-32.
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR, 12*, 2825-2830.