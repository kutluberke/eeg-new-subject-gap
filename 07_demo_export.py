"""Demo için sonuçları tek bir JSON'a toplar: demo\\demo_data.json

Hiçbir model eğitmez, sadece results\\ içindeki hazır CSV'leri okur.
Çalıştır:  python 07_demo_export.py   (proje klasöründe, .venv açıkken)
CSV'ler Excel'de açıkken çalıştırma.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
OUT_DIR = ROOT / "demo"
SEED = 42

CLS4 = ["left_hand", "right_hand", "feet", "tongue"]
CLS2 = ["left_hand", "right_hand"]


def r4(x):
    return None if x is None else round(float(x), 4)


def stats(a, b):
    """06_physionet.py ile aynı istatistik (seed 42 bootstrap)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = a - b
    rng = np.random.default_rng(SEED)
    boot = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(10000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    w = wilcoxon(a, b)
    return {
        "mean_a": r4(a.mean()), "mean_b": r4(b.mean()),
        "mean_diff": r4(diff.mean()), "ci95": [r4(lo), r4(hi)],
        "n_a_better": int((diff > 0).sum()),
        "dz": r4(diff.mean() / diff.std(ddof=1)),
        "wilcoxon_p": r4(w.pvalue), "n": int(len(diff)),
    }


def conf(df, true_col, pred_col, classes):
    """Kişi başına ve toplam karışıklık matrisi (sayı). Satır gerçek, sütun tahmin."""
    out = {}
    for s, g in df.groupby("subject"):
        m = pd.crosstab(g[true_col], g[pred_col]).reindex(index=classes, columns=classes, fill_value=0)
        out[str(int(s))] = m.to_numpy().astype(int).tolist()
    tot = np.sum([np.array(v) for v in out.values()], axis=0)
    out["all"] = tot.astype(int).tolist()
    return out


def model_block(subj_df, thr, cm_a, cm_b, extra=None):
    subj = [{"id": int(r.subject), "a": r4(r.a), "b": r4(r.b)} for r in subj_df.itertuples()]
    blk = {
        "subjects": subj,
        "stats": stats(subj_df.a, subj_df.b),
        "above_thr_a": int((subj_df.a > thr).sum()),
        "above_thr_b": int((subj_df.b > thr).sum()),
        "cm": {"a": cm_a, "b": cm_b},
    }
    if extra:
        blk.update(extra)
    return blk


# ---------------- Veri seti 1: BNCI2014_001 ----------------
THR1 = 0.29197302736331593
a = pd.read_csv(RES / "03_modeA_hepsi.csv")[["subject", "balanced_acc"]].rename(columns={"balanced_acc": "a"})
b = pd.read_csv(RES / "04_modeB_loso.csv")[["subject", "balanced_acc"]].rename(columns={"balanced_acc": "b"})
csp1 = a.merge(b, on="subject").sort_values("subject")
assert len(csp1) == 9

cm_csp_a = conf(pd.read_csv(RES / "03_modeA_tahminler.csv"), "y_true", "y_pred", CLS4)
cm_csp_b = conf(pd.read_csv(RES / "04_modeB_tahminler.csv"), "y_true", "y_pred", CLS4)

# EEGNet seed 42: Mod A yedek dosyada, Mod B ana dosyada
ea = pd.read_csv(RES / "05_eegnet_modA_seed42_yedek.csv")
eb = pd.read_csv(RES / "05_eegnet_seed42.csv")
assert set(ea["mode"]) == {"A"} and set(eb["mode"]) == {"B"}
eeg1 = (ea[["subject", "balanced_acc"]].rename(columns={"balanced_acc": "a"})
        .merge(eb[["subject", "balanced_acc"]].rename(columns={"balanced_acc": "b"}), on="subject")
        .sort_values("subject"))
assert len(eeg1) == 9

ep = pd.read_csv(RES / "05_eegnet_tahminler_seed42.csv")
cm_eeg_b = conf(ep[ep["mode"] == "B"], "y_true", "y_pred", CLS4)
cm_eeg_a = conf(ep[ep["mode"] == "A"], "y_true", "y_pred", CLS4) if (ep["mode"] == "A").any() else None

seeds = {}
for sd in (43, 44):
    f = RES / f"05_eegnet_seed{sd}.csv"
    if f.exists():
        d = pd.read_csv(f)
        A = d[d["mode"] == "A"]["balanced_acc"]
        B = d[d["mode"] == "B"]["balanced_acc"]
        seeds[str(sd)] = {"mean_a": r4(A.mean()), "mean_b": r4(B.mean()),
                          "above_thr_a": int((A > THR1).sum()), "above_thr_b": int((B > THR1).sum())}

d1 = {
    "name": "BNCI2014_001 (BCI Competition IV-2a)",
    "n": 9, "channels": 22, "classes": CLS4,
    "chance": 0.25, "thr": r4(THR1), "n_test": 288, "se_points": 2.6,
    "mode_a": "Kişinin 0train oturumuyla eğit, 1test oturumuyla test et",
    "mode_b": "Diğer 8 kişinin iki oturumuyla eğit (~4608 deneme), aynı 1test oturumunda test et",
    "models": {
        "csp": model_block(csp1, THR1, cm_csp_a, cm_csp_b),
        "eegnet": model_block(eeg1, THR1, cm_eeg_a, cm_eeg_b, {"other_seeds": seeds}),
    },
}

# ---------------- Veri seti 2: PhysioNet MI ----------------
p = pd.read_csv(RES / "06_physionet_A_vs_B.csv").rename(columns={"acc_A": "a", "acc_B": "b"}).sort_values("subject")
assert len(p) == 40
THR2 = float(p["chance_thr"].iloc[0])
pp = pd.read_csv(RES / "06_physionet_tahminler.csv")
d2 = {
    "name": "PhysioNet MI (MOABB PhysionetMI), kişi 1-40",
    "n": 40, "channels": 64, "classes": CLS2,
    "chance": 0.5, "thr": r4(THR2), "n_test": int(p["n_test"].iloc[0]), "se_points": 7.5,
    "mode_a": "Kişinin 3 koşusunda koşu bazlı 3 katlı çapraz doğrulama",
    "mode_b": "Diğer 39 kişinin tüm denemeleriyle eğit (~1755), kişinin aynı ~45 denemesinde test et",
    "models": {
        "csp": model_block(p[["subject", "a", "b"]], THR2,
                           conf(pp, "y_true", "pred_A", CLS2), conf(pp, "y_true", "pred_B", CLS2)),
        "eegnet": None,  # aşağıda: 09 sonuçları varsa doldurulur
    },
}

# EEGNet, Veri seti 2 (09_physionet_eegnet.py). Dosya yoksa ya da eksikse None kalır.
fe, fep = RES / "09_physionet_eegnet_A_vs_B.csv", RES / "09_physionet_eegnet_tahminler.csv"
if fe.exists() and fep.exists():
    pe = pd.read_csv(fe).rename(columns={"acc_A": "a", "acc_B": "b"}).sort_values("subject")
    if len(pe) == 40:
        ppe = pd.read_csv(fep)
        d2["models"]["eegnet"] = model_block(pe[["subject", "a", "b"]], THR2,
                                             conf(ppe, "y_true", "pred_A", CLS2), conf(ppe, "y_true", "pred_B", CLS2))
    else:
        print(f"UYARI: {fe.name} {len(pe)} satır (40 bekleniyordu), Veri seti 2 EEGNet atlandı")

data = {"version": 1, "seed": SEED, "datasets": {"d1": d1, "d2": d2}}
OUT_DIR.mkdir(exist_ok=True)
out = OUT_DIR / "demo_data.json"
out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

# Kontrol çıktısı: proje notlarındaki sayılarla karşılaştır
for k, ds in data["datasets"].items():
    for m, blk in ds["models"].items():
        if blk is None:
            print(f"{k} {m:6s}: yok")
            continue
        s = blk["stats"]
        print(f"{k} {m:6s}: A %{100*s['mean_a']:.1f} | B %{100*s['mean_b']:.1f} | "
              f"fark {100*s['mean_diff']:+.1f} | eşik üstü A {blk['above_thr_a']}/{ds['n']} B {blk['above_thr_b']}/{ds['n']} | "
              f"p={s['wilcoxon_p']:.3f}" + ("" if blk["cm"]["a"] else " | UYARI: Mod A karışıklık matrisi yok"))
print("Yazıldı:", out, f"({out.stat().st_size/1024:.0f} KB)")
