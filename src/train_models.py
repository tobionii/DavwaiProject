# Phase 3: train and compare models that predict diabetes risk

from pathlib import Path                                   # handles file paths on any OS
import numpy as np                                         # maths helpers (arrays, np.full)
import pandas as pd                                        # loads and holds the CSV tables
from sklearn.compose import ColumnTransformer              # applies different steps to different columns
from sklearn.pipeline import Pipeline                      # chains steps so they run in order
from sklearn.impute import SimpleImputer                   # fills missing values (gaps)
from sklearn.preprocessing import StandardScaler, OneHotEncoder  # scales numbers; turns categories into 0/1 columns
from sklearn.linear_model import LogisticRegression        # simple model: adds weighted inputs, outputs a probability
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier  # tree-based models
from sklearn.model_selection import train_test_split, cross_val_score  # splits data; scores with cross-validation
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss  # scoring metrics

BASE = Path(__file__).resolve().parent.parent              # project root folder (two levels up from this file)
dev = pd.read_csv(BASE / 'data/processed/p_merged.csv')    # 2017-2020 data: used for training
test = pd.read_csv(BASE / 'data/processed/demo_ghb_bmx_diq_merged.csv')  # 2021-2023 data: final test only
assert list(dev.columns) == list(test.columns)             # stop if the two files have different columns
num = ['RIDAGEYR', 'BMXBMI', 'BMXWAIST']                   # numeric inputs: age, BMI, waist
cat = ['RIAGENDR', 'RIDRETH3']                             # categorical inputs: sex, ethnicity codes
X_train, X_cal, y_train, y_cal = train_test_split(         # split 2017-2020 into train (75%) and calibration (25%)
    dev[num + cat], dev['diabetes'], test_size=0.25,       # X = inputs, y = answer (0/1)
    stratify=dev['diabetes'], random_state=42)             # stratify keeps diabetes share equal; random_state = repeatable
X_test, y_test = test[num + cat], test['diabetes']         # 2021-2023 inputs and answers, for the final test

def prep(scale):                                           # builds the preprocessing steps
    steps = [('impute', SimpleImputer(strategy='median'))] # fill numeric gaps with the median
    if scale:                                              # only logistic regression needs scaling
        steps.append(('scale', StandardScaler()))          # make numbers a similar size (mean 0, spread 1)
    cats = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),  # fill category gaps with most common value
                     ('onehot', OneHotEncoder(handle_unknown='ignore'))])  # 0/1 column per category; ignore unseen codes
    return ColumnTransformer([('num', Pipeline(steps), num),   # apply numeric steps to numeric columns
                              ('cat', cats, cat)])             # apply category steps to category columns

models = {                                                 # the three models to compare
    'logistic': Pipeline([('prep', prep(True)), ('model', LogisticRegression(max_iter=1000))]),  # scaled inputs
    #'forest': Pipeline([('prep', prep(False)), ('model', RandomForestClassifier(min_samples_leaf=20, random_state=42))]),  # many trees; leaves need 20+ people
    #'boosting': Pipeline([('prep', prep(False)), ('model', GradientBoostingClassifier(random_state=42))]),  # trees built one after another
}
for name, m in models.items():                             # loop through each model
    cv = -cross_val_score(m, X_train, y_train, cv=5, scoring='neg_brier_score').mean()  # 5-fold Brier score on training data (lower = better; sign flipped back)
    p = m.fit(X_train, y_train).predict_proba(X_test)[:, 1]  # train on all training data, get risk (0-1) for each 2021-2023 person
    print(name, cv, roc_auc_score(y_test, p),              # print: model, CV Brier, ROC-AUC (ranking quality)
          average_precision_score(y_test, p),              # PR-AUC (precision-recall quality)
          brier_score_loss(y_test, p))                     # test Brier (calibration/accuracy of risk numbers)

base = np.full(len(y_test), y_train.mean())                # baseline: predict the average diabetes rate for everyone
print('baseline', roc_auc_score(y_test, base), average_precision_score(y_test, base), brier_score_loss(y_test, base))  # scores to beat
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay

final = CalibratedClassifierCV(models['logistic'], method='isotonic', cv=5).fit(X_train, y_train)

p_cal = final.predict_proba(X_cal)
p_test = final.predict_proba(X_test)
CalibrationDisplay.from_predictions(y_test, p_test[:, 1], n_bins=10, strategy='uniform')
plt.savefig(BASE / 'calibration.png')

yc = y_cal.to_numpy()
scores = 1 - p_cal[np.arange(len(yc)), yc]
q = {}
for c in (0, 1):
    s = scores[yc == c]
    level = min(1.0, np.ceil((len(s) + 1) * 0.9) / len(s))
    q[c] = np.quantile(s, level, method='higher')

sets = np.column_stack([(1 - p_test[:, c]) <= q[c] for c in (0, 1)])
for c in (0, 1):
    print('class', c, 'coverage', sets[y_test == c, c].mean())
print('unsure', (sets.sum(axis=1) == 2).mean())