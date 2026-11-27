"""EEGNet-8,2 (Lawhern 2018), saf torch. Protokol: notlar\protokol.md (EEGNet ayrıntı).
Kullanım:  python 05_eegnet.py --seed 42            (ana sonuç)
           python 05_eegnet.py --seed 43 --seed 44  (yalnızca oynaklık göstergesi)
"""
import argparse
import time
import warnings
warnings.filterwarnings("ignore", message="Montage name")

import mne
mne.set_log_level("WARNING")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from moabb.utils import set_download_dir
from pathlib import Path
ROOT = Path(__file__).resolve().parent  # proje klasörü (sabit yol yok)
set_download_dir(str(ROOT / "data"))
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
from sklearn.metrics import balanced_accuracy_score

OUT = str(ROOT / "results")
EPOCHS = {"A": 300, "B": 100}   # protokol: sabit, erken durdurma yok
LR, BATCH = 1e-3, 64

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, action="append")
ap.add_argument("--mode", choices=["A", "B"], action="append")
args = ap.parse_args()
SEEDS = args.seed or [42]
MODES = args.mode or ["A", "B"]


class EEGNet(nn.Module):
    def __init__(self, n_ch, n_t, n_cls, F1=8, D=2, F2=16, k=64, drop=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),  # depthwise (uzamsal)
            nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(drop))
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),                    # separable
            nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(drop))
        with torch.no_grad():
            n_flat = self.block2(self.block1(torch.zeros(1, 1, n_ch, n_t))).numel()
        self.fc = nn.Linear(n_flat, n_cls)

    def forward(self, x):
        return self.fc(self.block2(self.block1(x)).flatten(1))

    @torch.no_grad()
    def max_norm(self):  # Lawhern 2018: depthwise <= 1, sınıflandırıcı <= 0.25
        w = self.block1[2].weight
        w.copy_(torch.renorm(w, 2, 0, 1.0))
        self.fc.weight.copy_(torch.renorm(self.fc.weight, 2, 0, 0.25))


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def fit_predict(Xtr, ytr, Xte, n_epochs, seed):
    set_seed(seed)
    model = EEGNet(Xtr.shape[1], Xtr.shape[2], 4)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lossf = nn.CrossEntropyLoss()
    Xtr_t = torch.from_numpy(Xtr).unsqueeze(1)
    ytr_t = torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for ep in range(n_epochs):
        perm = torch.randperm(len(ytr_t), generator=g)
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = lossf(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
            model.max_norm()
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(Xte).unsqueeze(1)).argmax(1).numpy()


ds = BNCI2014_001()
paradigm = MotorImagery(n_classes=4, resample=128)  # 8-32 Hz, 0-4 s (CSP ile aynı)
X, y_str, meta = paradigm.get_data(dataset=ds, subjects=list(range(1, 10)))
X = (X * 1e6).astype(np.float32)                    # V -> µV
classes = sorted(set(y_str))
y = np.array([classes.index(c) for c in y_str], dtype=np.int64)
subj = meta["subject"].to_numpy().astype(int)
sess = meta["session"].to_numpy()
print("Veri:", X.shape, "| sınıflar:", classes, flush=True)

for seed in SEEDS:
    rows, preds = [], []
    for mode in MODES:
        for s in range(1, 10):
            test = (subj == s) & (sess == "1test")
            if mode == "A":
                train = (subj == s) & (sess == "0train")
            else:
                train = subj != s                       # bırakılan kişiden hiç veri yok
                assert not (train & (subj == s)).any()
            t0 = time.time()
            pred = fit_predict(X[train], y[train], X[test], EPOCHS[mode], seed)
            n = int(test.sum())
            acc = balanced_accuracy_score(y[test], pred)
            thr = 0.25 + 1.645 * np.sqrt(0.25 * 0.75 / n)
            rows.append({"seed": seed, "mode": mode, "subject": s, "method": "EEGNet-8,2",
                         "balanced_acc": acc, "n_train": int(train.sum()), "n_test": n,
                         "chance_thr": thr, "above_chance": acc > thr})
            preds += [{"seed": seed, "mode": mode, "subject": s,
                       "y_true": classes[a], "y_pred": classes[b]} for a, b in zip(y[test], pred)]
            print(f"seed {seed} | Mod {mode} | Kişi {s}: {acc:.3f} (eşik {thr:.3f}) | {time.time()-t0:.0f} s",
                  flush=True)
        # her mod bittikçe kaydet (yarıda kesilirse kaybolmasın)
        pd.DataFrame(rows).to_csv(OUT + rf"\05_eegnet_seed{seed}.csv", index=False)
        pd.DataFrame(preds).to_csv(OUT + rf"\05_eegnet_tahminler_seed{seed}.csv", index=False)

    r = pd.DataFrame(rows)
    for mode in MODES:
        m = r[r["mode"] == mode].balanced_acc
        print(f"\nseed {seed} Mod {mode} -> Ortalama: {m.mean():.3f} | std: {m.std(ddof=1):.3f} | "
              f"medyan: {m.median():.3f} | şans üstü: {int(r[r['mode'] == mode].above_chance.sum())}/9")
