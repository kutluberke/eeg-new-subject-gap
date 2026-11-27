import warnings
warnings.filterwarnings("ignore", message="Montage name")

import mne
mne.set_log_level("WARNING")

import numpy as np
import pandas as pd
from moabb.utils import set_download_dir
from pathlib import Path
ROOT = Path(__file__).resolve().parent  # proje klasörü (sabit yol yok)
set_download_dir(str(ROOT / "data"))

from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

SEED = 42
np.random.seed(SEED)
SUBJECT = 1
CLASSES = ["feet", "left_hand", "right_hand", "tongue"]

ds = BNCI2014_001()
paradigm = MotorImagery(n_classes=4)
X, y, meta = paradigm.get_data(dataset=ds, subjects=[SUBJECT])
y = np.asarray(y, dtype=str)

train = (meta["session"] == "0train").to_numpy()
test = (meta["session"] == "1test").to_numpy()

clf = make_pipeline(CSP(n_components=8, log=True), LDA())
clf.fit(X[train], y[train])
pred = clf.predict(X[test])

acc = balanced_accuracy_score(y[test], pred)
n = int(test.sum())
thr = 0.25 + 1.645 * np.sqrt(0.25 * 0.75 / n)

print(f"Kişi {SUBJECT} | eğitim={int(train.sum())} test={n}")
print(f"Dengeli doğruluk: {acc:.3f} | şans eşiği (tek taraflı %5): {thr:.3f}")
cm = confusion_matrix(y[test], pred, labels=CLASSES)
print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES))

pd.DataFrame([{
    "subject": SUBJECT, "protocol": "within-subject cross-session",
    "method": "CSP8+LDA", "balanced_acc": acc, "n_test": n, "chance_thr": thr,
}]).to_csv(ROOT / "results" / "02_baseline_s1.csv", index=False)