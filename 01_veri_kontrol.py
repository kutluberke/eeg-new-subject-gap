from moabb.utils import set_download_dir
from pathlib import Path
ROOT = Path(__file__).resolve().parent  # proje klasörü (sabit yol yok)
set_download_dir(str(ROOT / "data"))  # veri OneDrive'a değil buraya insin

from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

ds = BNCI2014_001()
paradigm = MotorImagery(n_classes=4)  # sol el, sağ el, ayak, dil

X, y, meta = paradigm.get_data(dataset=ds, subjects=[1])

print("X şekli (deneme, kanal, zaman):", X.shape)
print("Etiketler:", sorted(set(y)))
print("Sınıf dağılımı:\n", meta.assign(label=y).groupby(["session", "label"]).size())
print(meta.head())
