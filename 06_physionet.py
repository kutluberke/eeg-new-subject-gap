"""PhysioNet MI, 40 kişi, sol/sağ el, CSP8+LDA. Protokol: notlar\protokol.md (Ek veri seti: PhysioNet MI).
Mod A: kişi-içi, koşu bazlı 3 katlı çapraz doğrulama (2 koşuyla eğit, 1 koşuyla test).
Mod B: LOSO, bırakılan kişiden hiçbir veri eğitimde yok; test = bırakılan kişinin tüm denemeleri.
"""
import warnings
warnings.filterwarnings("ignore")

import mne
mne.set_log_level("ERROR")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from moabb.utils import set_download_dir
from pathlib import Path
ROOT = Path(__file__).resolve().parent  # proje klasörü (sabit yol yok)
set_download_dir(str(ROOT / "data"))

from moabb.datasets import PhysionetMI
from moabb.paradigms import MotorImagery
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score

SEED = 42
np.random.seed(SEED)
OUT = str(ROOT / "results")
SUBJECTS = list(range(1, 41))   # protokol: ilk 40 kişi, elle seçim yok

ds = PhysionetMI(imagined=True)
paradigm = MotorImagery(n_classes=2, events=["left_hand", "right_hand"])
X, y, meta = paradigm.get_data(dataset=ds, subjects=SUBJECTS)
X = X.astype(np.float32)
y = np.asarray(y, dtype=str)
subj = meta["subject"].to_numpy().astype(int)
run = meta["run"].to_numpy().astype(int)
print("Veri:", X.shape, "| kişi sayısı:", len(set(subj)), "| koşular:", sorted(set(run)), flush=True)


def yeni_model():
    return make_pipeline(CSP(n_components=8, log=True), LDA())


rows, preds = [], []
for s in SUBJECTS:
    own = subj == s
    n = int(own.sum())
    thr = 0.5 + 1.645 * np.sqrt(0.25 / n)   # tek taraflı %5 şans eşiği

    # Mod A: koşu bazlı 3 katlı CV, tahminler 3 turdan toplanır
    pred_A = np.empty(n, dtype=y.dtype)
    idx_own = np.where(own)[0]
    for r in sorted(set(run[own])):
        tr = own & (run != r)
        te = own & (run == r)
        clf = yeni_model().fit(X[tr], y[tr])
        pred_A[np.isin(idx_own, np.where(te)[0])] = clf.predict(X[te])
    acc_A = balanced_accuracy_score(y[own], pred_A)

    # Mod B: LOSO, aynı n denemede test
    train = subj != s
    assert not (train & own).any()          # sızıntı kontrolü
    clf = yeni_model().fit(X[train], y[train])
    pred_B = clf.predict(X[own])
    acc_B = balanced_accuracy_score(y[own], pred_B)

    rows.append({"subject": s, "n_test": n, "n_train_B": int(train.sum()),
                 "acc_A": acc_A, "acc_B": acc_B, "chance_thr": thr,
                 "above_A": acc_A > thr, "above_B": acc_B > thr})
    preds += [{"subject": s, "y_true": a, "pred_A": b, "pred_B": c}
              for a, b, c in zip(y[own], pred_A, pred_B)]
    print(f"Kişi {s:2d}: A {acc_A:.3f} | B {acc_B:.3f} | eşik {thr:.3f}", flush=True)
    # her kişiden sonra kaydet (yarıda kesilirse kaybolmasın)
    pd.DataFrame(rows).to_csv(OUT + r"\06_physionet_A_vs_B.csv", index=False)

pd.DataFrame(preds).to_csv(OUT + r"\06_physionet_tahminler.csv", index=False)

d = pd.DataFrame(rows)
diff = (d.acc_A - d.acc_B).to_numpy()
print("\nMod A -> ortalama %.3f | std %.3f | medyan %.3f | şans eşiği üstü %d/%d" % (
    d.acc_A.mean(), d.acc_A.std(ddof=1), d.acc_A.median(), int(d.above_A.sum()), len(d)))
print("Mod B -> ortalama %.3f | std %.3f | medyan %.3f | şans eşiği üstü %d/%d" % (
    d.acc_B.mean(), d.acc_B.std(ddof=1), d.acc_B.median(), int(d.above_B.sum()), len(d)))

rng = np.random.default_rng(SEED)
boot = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(10000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
dz = diff.mean() / diff.std(ddof=1)
w = wilcoxon(d.acc_A.to_numpy(), d.acc_B.to_numpy())
print("\nFark (A-B): ortalama %+.3f | %%95 bootstrap GA [%+.3f, %+.3f]" % (diff.mean(), lo, hi))
print("A'nın B'den iyi olduğu kişi: %d/%d | Cohen d_z: %.2f" % (int((diff > 0).sum()), len(d), dz))
print("Wilcoxon: istatistik=%.1f, p=%.4f (n=%d)" % (w.statistic, w.pvalue, len(d)))
