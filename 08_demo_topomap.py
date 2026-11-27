"""Demo için CSP beyin haritalarını (desenlerini) JSON'a yazar: demo\\topo_data.json

Sadece görselleştirme içindir, doğruluk ölçmez ve sonuçları değiştirmez.
- Veri seti 1 (BNCI2014_001): her kişi için CSP, Mod A ile aynı şekilde yalnızca 0train oturumuyla eğitilir.
- Veri seti 2 (PhysioNet MI): her kişi için CSP, kişinin tüm denemeleriyle eğitilir (sadece harita için).
- "all": tüm kişilerin aynı verisi birleştirilip tek CSP eğitilir.
Her harita = ilk CSP deseni (patterns_[0]); en büyük mutlak değer +1 olacak şekilde ölçeklenir
(CSP desenlerinin işareti keyfidir, renk yönü tek başına anlam taşımaz).

Çalıştır:  python 08_demo_topomap.py   (.venv açıkken; veri zaten data\\ altında indirili)
"""
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import mne
mne.set_log_level("ERROR")

import numpy as np
from moabb.utils import set_download_dir

ROOT = Path(__file__).resolve().parent
set_download_dir(str(ROOT / "data"))

from moabb.datasets import BNCI2014_001, PhysionetMI
from moabb.paradigms import MotorImagery
from mne.decoding import CSP

SEED = 42
np.random.seed(SEED)


def positions(info):
    """Elektrotların 2B konumu, merkez 0 ve yarıçap ~1 olacak şekilde."""
    lay = mne.channels.make_eeg_layout(info)
    xy = lay.pos[:, :2] + lay.pos[:, 2:] / 2
    xy = xy - xy.mean(axis=0)
    xy = xy / np.abs(xy).max() * 0.92
    xy[:, 1] = -xy[:, 1]  # ekranda yukarı = burun
    return lay.names, xy


def first_pattern(X, y):
    csp = CSP(n_components=8, log=True)
    csp.fit(X, y)
    p = np.asarray(csp.patterns_[0], dtype=float)
    p = p / np.abs(p).max()
    if p[np.abs(p).argmax()] < 0:
        p = -p
    return [round(float(v), 4) for v in p]


def export(ds, paradigm, subjects, train_mask_fn):
    out, pooled_X, pooled_y, names, xy = {}, [], [], None, None
    for s in subjects:
        epochs, y, meta = paradigm.get_data(dataset=ds, subjects=[s], return_epochs=True)
        X = epochs.get_data(copy=False)
        y = np.asarray(y, dtype=str)
        m = train_mask_fn(meta)
        if names is None:
            names, xy = positions(epochs.info)
            assert list(names) == list(epochs.ch_names), "kanal sırası uyuşmuyor"
        out[str(s)] = first_pattern(X[m], y[m])
        pooled_X.append(X[m]); pooled_y.append(y[m])
        print(f"  kişi {s} tamam", flush=True)
    out["all"] = first_pattern(np.concatenate(pooled_X), np.concatenate(pooled_y))
    return {"channels": list(names), "xy": np.round(xy, 4).tolist(), "patterns": out}


print("Veri seti 1 (BNCI2014_001)...", flush=True)
d1 = export(BNCI2014_001(), MotorImagery(n_classes=4), range(1, 10),
            lambda meta: (meta["session"] == "0train").to_numpy())

print("Veri seti 2 (PhysioNet MI)...", flush=True)
d2 = export(PhysionetMI(imagined=True), MotorImagery(n_classes=2, events=["left_hand", "right_hand"]),
            range(1, 41), lambda meta: np.ones(len(meta), dtype=bool))

OUT = ROOT / "demo" / "topo_data.json"
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps({"version": 1, "seed": SEED, "d1": d1, "d2": d2}, ensure_ascii=False), encoding="utf-8")
print(f"d1: {len(d1['channels'])} kanal, {len(d1['patterns'])} harita | "
      f"d2: {len(d2['channels'])} kanal, {len(d2['patterns'])} harita")
print("Yazıldı:", OUT, f"({OUT.stat().st_size/1024:.0f} KB)")
