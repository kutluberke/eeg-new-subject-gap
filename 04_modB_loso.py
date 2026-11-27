import warnings
warnings.filterwarnings("ignore", message="Montage name")

import mne
mne.set_log_level("WARNING")

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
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
X, y, meta = paradigm.get_data(dataset=ds, subjects=list(range(1, 10)))
X = X.astype(np.float32)
y = np.asarray(y, dtype=str)
subj = meta["subject"].to_numpy().astype(int)
sess = meta["session"].to_numpy()
print("Veri:", X.shape, "| kişiler:", sorted(set(subj)), flush=True)

rows, preds = [], []
for s in range(1, 10):
    train = subj != s                      # bırakılan kişiden hiç veri yok
    test = (subj == s) & (sess == "1test")  # Mod A ile aynı test kümesi
    assert not (train & (subj == s)).any()

    clf = make_pipeline(CSP(n_components=8, log=True), LDA())
    clf.fit(X[train], y[train])
    pred = clf.predict(X[test])

    n = int(test.sum())
    acc = balanced_accuracy_score(y[test], pred)
    thr = 0.25 + 1.645 * np.sqrt(0.25 * 0.75 / n)
    rows.append({"subject": s, "protocol": "leave-one-subject-out",
                 "method": "CSP8+LDA", "balanced_acc": acc,
                 "n_train": int(train.sum()), "n_test": n,
                 "chance_thr": thr, "above_chance": acc > thr})
    preds += [{"subject": s, "y_true": a, "y_pred": b} for a, b in zip(y[test], pred)]
    print(f"Kişi {s}: {acc:.3f}  (eşik {thr:.3f})", flush=True)

b = pd.DataFrame(rows)
b.to_csv(OUT + r"\04_modeB_loso.csv", index=False)
pd.DataFrame(preds).to_csv(OUT + r"\04_modeB_tahminler.csv", index=False)

print("\nMod B -> Ortalama: %.3f | std: %.3f | medyan: %.3f | min: %.3f | max: %.3f" % (
    b.balanced_acc.mean(), b.balanced_acc.std(ddof=1),
    b.balanced_acc.median(), b.balanced_acc.min(), b.balanced_acc.max()))
print("Şans üstü kişi sayısı:", int(b.above_chance.sum()), "/ 9")

a = pd.read_csv(OUT + r"\03_modeA_hepsi.csv").sort_values("subject")
b = b.sort_values("subject")
diff = a.balanced_acc.to_numpy() - b.balanced_acc.to_numpy()
print("\nKişi-içi (A) - kişiler-arası (B), kişi bazında fark:")
for s, d in zip(a.subject, diff):
    print(f"  Kişi {s}: {d:+.3f}")
print("Ortalama fark (A-B): %.3f | A'nın B'den iyi olduğu kişi: %d / 9" % (diff.mean(), int((diff > 0).sum())))
w = wilcoxon(a.balanced_acc.to_numpy(), b.balanced_acc.to_numpy())
print("Wilcoxon eşleştirilmiş test: istatistik=%.1f, p=%.4f (n=9, çıkarım zayıf, yalnızca yön göstergesi)" % (w.statistic, w.pvalue))

pd.DataFrame({"subject": a.subject.to_numpy(), "acc_A": a.balanced_acc.to_numpy(),
              "acc_B": b.balanced_acc.to_numpy(), "diff_A_minus_B": diff}
             ).to_csv(OUT + r"\04_A_vs_B.csv", index=False)
