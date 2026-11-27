"""Ek istatistikler (results/ içindeki CSV'lerden, yeni model eğitimi yok).

1) Keşif: Mod A ve Mod B doğrulukları arasındaki Spearman sıra korelasyonu
   (protokolde yoktu, Mod B sonuçlarına bakıldıktan sonra soruldu).
2) EEGNet - CSP eşleştirilmiş farkı, Mod A ve Mod B'de ayrı ayrı
   (09_physionet_eegnet.py ile aynı yöntem: seed 42 bootstrap, Wilcoxon, d_z).

Çıktı: results/10_ek_istatistik.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent  # proje klasörü (sabit yol yok)
RES = ROOT / "results"
SEED = 42


def oku():
    """Her veri seti ve model için kişi başına a (Mod A) ve b (Mod B) doğruluğu."""
    a = pd.read_csv(RES / "03_modeA_hepsi.csv")[["subject", "balanced_acc"]].rename(columns={"balanced_acc": "a"})
    b = pd.read_csv(RES / "04_modeB_loso.csv")[["subject", "balanced_acc"]].rename(columns={"balanced_acc": "b"})
    csp1 = a.merge(b, on="subject")

    ea = pd.read_csv(RES / "05_eegnet_modA_seed42_yedek.csv")
    eb = pd.read_csv(RES / "05_eegnet_seed42.csv")
    eeg1 = (ea[ea["mode"] == "A"][["subject", "balanced_acc"]].rename(columns={"balanced_acc": "a"})
            .merge(eb[eb["mode"] == "B"][["subject", "balanced_acc"]].rename(columns={"balanced_acc": "b"}), on="subject"))

    ren = {"acc_A": "a", "acc_B": "b"}
    csp2 = pd.read_csv(RES / "06_physionet_A_vs_B.csv")[["subject", "acc_A", "acc_B"]].rename(columns=ren)
    eeg2 = pd.read_csv(RES / "09_physionet_eegnet_A_vs_B.csv")[["subject", "acc_A", "acc_B"]].rename(columns=ren)

    out = {}
    for k, d, n in [(("d1", "csp"), csp1, 9), (("d1", "eegnet"), eeg1, 9),
                    (("d2", "csp"), csp2, 40), (("d2", "eegnet"), eeg2, 40)]:
        d = d.sort_values("subject").reset_index(drop=True)
        assert len(d) == n, (k, len(d))
        out[k] = d
    return out


def fark(x, y):
    """x - y eşleştirilmiş farkı: ortalama, %95 bootstrap GA, x>y sayısı, d_z, Wilcoxon p."""
    x, y = np.asarray(x), np.asarray(y)
    diff = x - y
    rng = np.random.default_rng(SEED)
    boot = np.array([rng.choice(diff, size=len(diff), replace=True).mean() for _ in range(10000)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"ortalama_fark": diff.mean(), "ga95_alt": lo, "ga95_ust": hi,
            "ilk_buyuk": int((diff > 0).sum()), "d_z": diff.mean() / diff.std(ddof=1),
            "p": wilcoxon(x, y).pvalue}


D = oku()
rows = []

# 1) Spearman: Mod A sıralaması Mod B'de korunuyor mu? (keşif amaçlı)
for (ds, model), d in D.items():
    r = spearmanr(d.a, d.b)
    rows.append({"analiz": "spearman_A_B", "veri_seti": ds, "model": model, "n": len(d),
                 "deger": r.statistic, "p": r.pvalue})

# 2) EEGNet - CSP, her veri setinde Mod A ve Mod B ayrı
for ds in ("d1", "d2"):
    e, c = D[(ds, "eegnet")], D[(ds, "csp")]
    assert (e.subject.to_numpy() == c.subject.to_numpy()).all()
    for mod in ("a", "b"):
        s = fark(e[mod], c[mod])
        rows.append({"analiz": "eegnet_eksi_csp_mod" + mod.upper(), "veri_seti": ds, "model": "eegnet-csp",
                     "n": len(e), "deger": s.pop("ortalama_fark"), **s})

out = pd.DataFrame(rows)
out.to_csv(RES / "10_ek_istatistik.csv", index=False)
pd.set_option("display.width", 160)
print(out.round(4).to_string(index=False))
print("\nKaydedildi: results/10_ek_istatistik.csv")
