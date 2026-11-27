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
from sklearn.metrics import balanced_accuracy_score

SEED = 42
np.random.seed(SEED)
OUT = str(ROOT / "results")

ds = BNCI2014_001()
paradigm = MotorImagery(n_classes=4)

rows, preds = [], []
for s in range(1, 10):
    X, y, meta = paradigm.get_data(dataset=ds, subjects=[s])
    y = np.asarray(y, dtype=str)
    train = (meta["session"] == "0train").to_numpy()
    test = (meta["session"] == "1test").to_numpy()

    clf = make_pipeline(CSP(n_components=8, log=True), LDA())
    clf.fit(X[train], y[train])
    pred = clf.predict(X[test])

    n = int(test.sum())
    acc = balanced_accuracy_score(y[test], pred)
    thr = 0.25 + 1.645 * np.sqrt(0.25 * 0.75 / n)
    rows.append({"subject": s, "protocol": "within-subject cross-session",
                 "method": "CSP8+LDA", "balanced_acc": acc,
                 "n_test": n, "chance_thr": thr, "above_chance": acc > thr})
    preds += [{"subject": s, "y_true": a, "y_pred": b} for a, b in zip(y[test], pred)]
    print(f"Kişi {s}: {acc:.3f}  (eşik {thr:.3f})", flush=True)

df = pd.DataFrame(rows)
print("\nOrtalama: %.3f | std: %.3f | medyan: %.3f | min: %.3f | max: %.3f" % (
    df.balanced_acc.mean(), df.balanced_acc.std(ddof=1),
    df.balanced_acc.median(), df.balanced_acc.min(), df.balanced_acc.max()))
print("Şans üstü kişi sayısı:", int(df.above_chance.sum()), "/ 9")

df.to_csv(OUT + r"\03_modeA_hepsi.csv", index=False)
pd.DataFrame(preds).to_csv(OUT + r"\03_modeA_tahminler.csv", index=False)
