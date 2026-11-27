r"""EEGNet-8,2 PhysioNet MI üzerinde (40 kişi, sol/sağ el). Protokol: notlar\protokol.md
(EEGNet, PhysioNet MI üzerinde). Model/eğitim 05_eegnet.py ile, bölünme 06_physionet.py ile aynı.
Mod A: kişi-içi, koşu bazlı 3 katlı CV.  Mod B: LOSO, bırakılan kişiden hiçbir veri eğitimde yok.
Kaldığı yerden devam eder: bitmiş kişiler CSV'den okunur, tekrar eğitilmez.
Çalıştır:  python -u 09_physionet_eegnet.py   (CSV'ler Excel'de açıkken çalıştırma)
"""
import time
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import mne
mne.set_log_level("ERROR")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import wilcoxon
from moabb.utils import set_download_dir
ROOT = Path(__file__).resolve().parent  # proje klasörü (sabit yol yok)
set_download_dir(str(ROOT / "data"))
from moabb.datasets import PhysionetMI
from moabb.paradigms import MotorImagery
from sklearn.metrics import balanced_accuracy_score

SEED = 42
OUT = ROOT / "results"
F_ROWS = OUT / "09_physionet_eegnet_A_vs_B.csv"
F_PRED = OUT / "09_physionet_eegnet_tahminler.csv"
SUBJECTS = list(range(1, 41))
EPOCHS = {"A": 300, "B": 100}      # protokol: BNCI ile aynı, erken durdurma yok
LR, BATCH = 1e-3, 64


class EEGNet(nn.Module):           # 05_eegnet.py ile birebir aynı
    def __init__(self, n_ch, n_t, n_cls, F1=8, D=2, F2=16, k=64, drop=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(drop))
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(drop))
        with torch.no_grad():
            n_flat = self.block2(self.block1(torch.zeros(1, 1, n_ch, n_t))).numel()
        self.fc = nn.Linear(n_flat, n_cls)

    def forward(self, x):
        return self.fc(self.block2(self.block1(x)).flatten(1))

    @torch.no_grad()
    def max_norm(self):
        w = self.block1[2].weight
        w.copy_(torch.renorm(w, 2, 0, 1.0))
        self.fc.weight.copy_(torch.renorm(self.fc.weight, 2, 0, 0.25))


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def fit_predict(Xtr, ytr, Xte, n_epochs, seed=SEED):
    set_seed(seed)
    model = EEGNet(Xtr.shape[1], Xtr.shape[2], 2)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.CrossEntropyLoss()
    Xtr_t, ytr_t = torch.from_numpy(Xtr).unsqueeze(1), torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for ep in range(n_epochs):
        perm = torch.randperm(len(ytr_t), generator=g)
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            lossf(model(Xtr_t[idx]), ytr_t[idx]).backward()
            opt.step()
            model.max_norm()
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(Xte).unsqueeze(1)).argmax(1).numpy()


ds = PhysionetMI(imagined=True)
paradigm = MotorImagery(n_classes=2, events=["left_hand", "right_hand"], resample=128)
X, y_str, meta = paradigm.get_data(dataset=ds, subjects=SUBJECTS)
X = (X * 1e6).astype(np.float32)                    # V -> µV
y_str = np.asarray(y_str, dtype=str)
classes = sorted(set(y_str))
y = np.array([classes.index(c) for c in y_str], dtype=np.int64)
subj = meta["subject"].to_numpy().astype(int)
run = meta["run"].to_numpy().astype(int)
print("Veri:", X.shape, "| sınıflar:", classes, "| koşular:", sorted(set(run)), flush=True)

# kaldığı yerden devam
rows = pd.read_csv(F_ROWS).to_dict("records") if F_ROWS.exists() else []
preds = pd.read_csv(F_PRED).to_dict("records") if F_PRED.exists() else []
done = {int(r["subject"]) for r in rows}
if done:
    print("Daha önce biten kişiler atlanıyor:", sorted(done), flush=True)

for s in SUBJECTS:
    if s in done:
        continue
    t0 = time.time()
    own = subj == s
    idx_own = np.where(own)[0]
    n = int(own.sum())
    thr = 0.5 + 1.645 * np.sqrt(0.25 / n)

    # Mod A: koşu bazlı 3 katlı CV
    pred_A = np.empty(n, dtype=np.int64)
    for r in sorted(set(run[own])):
        tr, te = own & (run != r), own & (run == r)
        pred_A[np.isin(idx_own, np.where(te)[0])] = fit_predict(X[tr], y[tr], X[te], EPOCHS["A"])
    acc_A = balanced_accuracy_score(y[own], pred_A)
    tA = time.time() - t0

    # Mod B: LOSO
    train = subj != s
    assert not (train & own).any()          # sızıntı kontrolü
    pred_B = fit_predict(X[train], y[train], X[own], EPOCHS["B"])
    acc_B = balanced_accuracy_score(y[own], pred_B)

    rows.append({"subject": s, "n_test": n, "n_train_B": int(train.sum()),
                 "acc_A": acc_A, "acc_B": acc_B, "chance_thr": thr,
                 "above_A": acc_A > thr, "above_B": acc_B > thr})
    preds += [{"subject": s, "y_true": classes[a], "pred_A": classes[b], "pred_B": classes[c]}
              for a, b, c in zip(y[own], pred_A, pred_B)]
    pd.DataFrame(rows).to_csv(F_ROWS, index=False)
    pd.DataFrame(preds).to_csv(F_PRED, index=False)
    print(f"Kişi {s:2d}: A {acc_A:.3f} | B {acc_B:.3f} | eşik {thr:.3f} | "
          f"A {tA:.0f} s, B {time.time()-t0-tA:.0f} s", flush=True)

d = pd.DataFrame(rows).sort_values("subject")
diff = (d.acc_A - d.acc_B).to_numpy()
print("\nEEGNet Mod A -> ortalama %.3f | std %.3f | medyan %.3f | eşik üstü %d/%d" % (
    d.acc_A.mean(), d.acc_A.std(ddof=1), d.acc_A.median(), int(d.above_A.sum()), len(d)))
print("EEGNet Mod B -> ortalama %.3f | std %.3f | medyan %.3f | eşik üstü %d/%d" % (
    d.acc_B.mean(), d.acc_B.std(ddof=1), d.acc_B.median(), int(d.above_B.sum()), len(d)))


def ozet(a, b, etiket):
    diff = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(SEED)
    boot = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(10000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    w = wilcoxon(a, b)
    print("%s: ortalama %+.3f | %%95 GA [%+.3f, %+.3f] | ilk büyük %d/%d | d_z %.2f | Wilcoxon p=%.4f" % (
        etiket, diff.mean(), lo, hi, int((diff > 0).sum()), len(diff),
        diff.mean() / diff.std(ddof=1), w.pvalue))


print()
ozet(d.acc_A, d.acc_B, "Fark A-B (EEGNet)      ")
if len(d) == 40:
    c = pd.read_csv(OUT / "06_physionet_A_vs_B.csv").sort_values("subject")
    assert (c.subject.to_numpy() == d.subject.to_numpy()).all()
    ozet(d.acc_A.to_numpy(), c.acc_A.to_numpy(), "EEGNet - CSP, Mod A    ")
    ozet(d.acc_B.to_numpy(), c.acc_B.to_numpy(), "EEGNet - CSP, Mod B    ")
