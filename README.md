# EEG motor imagery: model hiç görmediği birinde de çalışır mı?

**Canlı demo:** https://eeg-new-subject-gap-demo.vercel.app/

## Soru
Beyin sinyalinden (EEG), bir kişinin hangi hareketi hayal ettiğini tahmin edebilir miyiz? Daha önemlisi: bu tahmin, modelin eğitimde hiç görmediği bir insanda da çalışır mı?

İki senaryoyu karşılaştırıyoruz:
- **Aynı kişi** (kodda Mod A): Model, test edilen kişinin kendi verisiyle eğitilir.
- **Yeni kişi** (kodda Mod B, leave-one-subject-out): Model, test edilen kişi hariç herkesle eğitilir. Bırakılan kişinin hiçbir verisi eğitimde yoktur.

İki senaryo her kişide **aynı test denemeleriyle** ölçülür, yani karşılaştırma eşleştirilmiştir.

## Protokol
Protokol modellerden önce yazıldı ve sonuçlar görüldükten sonra değiştirilmedi: [`notlar/protokol.md`](notlar/protokol.md). Beklentiler ölçümden önce `notlar/` klasörüne yazıldı.

- Metrik: dengeli doğruluk (balanced accuracy).
- Modeller: CSP (8 bileşen, sabit) + LDA ve EEGNet-8,2 (Lawhern ve ark. 2018, saf PyTorch).
- Test verisiyle hiçbir ayar yapılmadı: sabit epoch, erken durdurma ve doğrulama kümesi yok.
- Seed 42 ana sonuç. EEGNet için seed 43 ve 44 yalnızca oynaklık göstergesi.
- Kişi bazında "şanstan iyi" eşiği: tek taraflı %5 binom eşiği.

| | Veri seti 1 | Veri seti 2 |
|---|---|---|
| Kaynak | BCI Competition IV-2a (MOABB `BNCI2014_001`) | PhysioNet EEG Motor Movement/Imagery (MOABB `PhysionetMI`) |
| Kişi | 9 | 40 (kişi 1-40, elle seçim yok) |
| Sınıf | 4: sol el, sağ el, ayak, dil (şans %25) | 2: sol el, sağ el (şans %50) |
| Kanal / pencere | 22 kanal, 8-32 Hz, ipucundan sonra 0-4 sn | 64 kanal, 8-32 Hz, 0-3 sn |
| Aynı kişi: eğitim | Kişinin 1. günüyle (288 deneme) eğit, 2. günüyle test et | Aynı gün kaydedilen 3 koşu üzerinde koşu bazlı 3 katlı çapraz doğrulama (~30 deneme ile eğit) |
| Yeni kişi: eğitim | Diğer 8 kişinin iki günü (4608 deneme) | Diğer 39 kişinin tüm denemeleri (1755 deneme) |
| Test (kişi başı) | 288 deneme | 45 deneme |
| Şanstan iyi eşiği | %29,2 | %62,3 |
| Tek kişide standart hata | ~2,6 puan | ~7,5 puan |

## Sonuçlar

### Veri seti 1 (9 kişi)

| Model | Aynı kişi | Yeni kişi | Fark (aynı - yeni) | Yeni kişide şanstan iyi |
|---|---|---|---|---|
| CSP8 + LDA | %60,6 | %40,0 | 20,6 puan | 6/9 |
| EEGNet-8,2 (seed 42) | %67,4 | %44,6 | 22,8 puan | 8/9 |

- İki modelde de **9 kişinin 9'unda** yeni kişi doğruluğu, aynı kişi doğruluğundan düşük (Wilcoxon p = 0,004, n = 9).
- EEGNet ek seed'ler: seed 43 → %64,3 / %45,0; seed 44 → %66,4 / %44,5. Ortalama kararlı, ama tek bir kişinin sonucu seed'ler arasında 10 puana kadar oynayabiliyor.
- EEGNet ve CSP karşılaştırması (seed 42): Aynı kişi senaryosunda EEGNet ortalama 6,8 puan önde (9 kişinin 7'sinde). Yeni kişi senaryosunda 4,6 puan önde (6'sında), ama bu farkın büyük kısmı tek kişiden (kişi 1) geliyor. Kişi 1 çıkarılınca yeni kişi farkı 1,3 puana düşüyor. Bu bir yön göstergesi, EEGNet'in üstün olduğuna kanıt değil.

### Veri seti 2 (40 kişi)

| Model | Aynı kişi | Yeni kişi | Fark (aynı - yeni) | Yeni kişide şanstan iyi |
|---|---|---|---|---|
| CSP8 + LDA | %60,8 | %61,6 | -0,8 puan (%95 GA [-3,8, +2,3]) | 16/40 |
| EEGNet-8,2 (seed 42) | %61,7 | %71,6 | -10,0 puan (%95 GA [-13,4, -6,7]) | 31/40 |

- **CSP:** 40 kişide iki senaryo arasında belirgin bir fark görülmedi (Wilcoxon p = 0,43, Cohen d_z = -0,08; aynı kişi senaryosu kişilerin 19'unda daha iyi, 1 eşit).
- **EEGNet:** Burada yön ters: yeni kişi senaryosu ortalama 10 puan daha iyi. 40 kişinin 32'sinde yeni kişi senaryosu daha yüksek (Wilcoxon p < 0,001, d_z = -0,93).
- **EEGNet ve CSP karşılaştırması:** Aynı kişi senaryosunda fark yok (EEGNet +0,8 puan, p = 0,45). Yeni kişi senaryosunda EEGNet 10,0 puan önde (%95 GA [+7,0, +13,0], 40 kişinin 36'sında, d_z = 1,01). Yani EEGNet'in kazancı neredeyse tamamen çok veriyle eğitildiği senaryodan geliyor.

### İki veri seti neden farklı sonuç verdi?
Veri seti 2'deki sonuç, Veri seti 1'deki bulguyu **çürütmüyor**, çünkü iki veri setindeki "aynı kişi" senaryosu aynı şeyi ölçmüyor:

- **Veri seti 1:** Model, kişinin **başka bir günde** kaydedilmiş verisinden **288 denemeyle** öğreniyor. Günler arası değişim var, ama eğitim verisi bol.
- **Veri seti 2:** Model, kişinin **aynı gün** kaydedilmiş diğer koşularından yalnızca **~30 denemeyle** öğreniyor. Günler arası değişim yok (aynı kişi lehine), ama eğitim verisi çok az (aynı kişi aleyhine).

CSP'de bu iki etki birbirini götürüyor olabilir. EEGNet'te tablo daha net: derin ağ ~30 denemeyle CSP'nin önüne geçemiyor (ikisi de ~%61), ama 39 kişinin ~1755 denemesini görünce belirgin şekilde iyileşiyor.

Sade okuma: **bu kurulumda, verinin çok olması kişiye özel olmasından daha önemli olabilir.** Doğru cümle şu: "Veri seti 2'de, farklı bir kurulumda (aynı gün, kişi başı ~30 eğitim denemesi) CSP'de fark görülmedi, EEGNet'te yeni kişi senaryosu daha iyiydi." Bu veriyle veri miktarının ve kişiye özel olmanın etkisi birbirinden ayrılamıyor; bunun için iki senaryoya eşit miktarda eğitim verisi vermek gerekir. Ayrıca iki veri setinin sınıf sayısı (4 ve 2) ve kanal sayısı (22 ve 64) farklı, doğruluklar birbiriyle doğrudan kıyaslanamaz.

## Keşif amaçlı bulgu
Yeni kişi sonuçlarına baktıktan sonra şunu sorduk: aynı kişi testinde iyi olan kişiler, yeni kişi testinde de iyi mi? Veri seti 1'de iki senaryonun doğrulukları arasındaki Spearman sıra korelasyonu ρ = 0,82 (p = 0,007, n = 9; EEGNet ile ρ = 0,88). Sıralama büyük ölçüde korunuyor. En belirgin istisna kişi 1: CSP ile aynı kişide %74, yeni kişide %32.

Veri seti 2'de de aynı hesap yapıldı: CSP ile ρ = 0,50, EEGNet ile ρ = 0,57 (n = 40). Bu test ölçümden önce protokole yazılmadığı için o da keşif amaçlı. Tüm değerler `results/10_ek_istatistik.csv` dosyasında.

Dikkat: İki senaryo aynı test denemelerini kullanıyor. Kişinin kaydı temizse ikisi de iyi, gürültülüyse ikisi de kötü çıkar. Yani bu ilişkinin bir kısmı yalnızca sinyal kalitesinden geliyor olabilir. Bu veriyle ikisi ayrılamıyor.

## Sınırlamalar
- Yeni kişi senaryosunun eğitim kümesi, aynı kişi senaryosununkinden çok daha büyük (Veri seti 1'de 16 kat, Veri seti 2'de ~58 kat). Fark kısmen veri miktarından da gelebilir.
- Yeni kişi senaryosu "naif" LOSO: kişiler arası hizalama ya da uyarlama (ör. Euclidean alignment) yok.
- Veri seti 1'de n = 9. Buradaki testler kanıt değil, yön göstergesi.
- Tek kişide hata payı Veri seti 1'de ~2,6 puan, Veri seti 2'de ~7,5 puan (1 standart hata). Birbirine yakın kişileri sıralamak anlamlı değil.
- 40 kişilik "şanstan iyi" sayımlarında, %5 eşikle model hiç çalışmasa bile ~2 kişi şans eseri eşiği geçer.
- EEGNet ana sonucu tek seed (42). Derin ağlar seed'e duyarlı. Veri seti 2'de EEGNet yalnızca seed 42 ile çalıştırıldı.

## Çalıştırma
Python 3.12 ile:

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Veriler ilk çalıştırmada MOABB tarafından `data/` klasörüne otomatik indirilir (repoda yok). Scriptler sırayla:

| Script | Ne yapar | Çıktı (`results/`) |
|---|---|---|
| `01_veri_kontrol.py` | Veri seti 1'i indirir, şekli ve sınıfları gösterir | - |
| `02_baseline_s1.py` | Kişi 1'de CSP+LDA, aynı kişi | `02_baseline_s1.csv` |
| `03_baseline_hepsi.py` | 9 kişide CSP+LDA, aynı kişi | `03_modeA_*.csv` |
| `04_modB_loso.py` | 9 kişide CSP+LDA, yeni kişi + iki senaryonun karşılaştırması | `04_*.csv` |
| `05_eegnet.py --seed 42` | EEGNet, Veri seti 1, iki senaryo (CPU'da birkaç saat) | `05_eegnet_*.csv` |
| `06_physionet.py` | Veri seti 2'de CSP+LDA, iki senaryo | `06_physionet_*.csv` |
| `07_demo_export.py` | CSV'lerden demo verisini üretir | `demo/demo_data.json` |
| `08_demo_topomap.py` | Demo için CSP beyin haritaları | `demo/topo_data.json` |
| `09_physionet_eegnet.py` | EEGNet, Veri seti 2 | `09_physionet_eegnet_*.csv` |
| `10_ek_istatistik.py` | CSV'lerden Spearman ρ ve EEGNet - CSP karşılaştırması (model eğitimi yok) | `10_ek_istatistik.csv` |

Not: Seed 42 EEGNet sonucu iki ayrı çalıştırmadan geldi (aynı kişi: `05_eegnet_modA_seed42_yedek.csv`, yeni kişi: `05_eegnet_seed42.csv`). Kod deterministik; iki çalıştırmada ortak kişilerin sonuçları birebir aynı çıktı.

Demo sitesi `demo/` klasöründeki statik dosyalardır. Yerelde açmak için: `cd demo` ve `python -m http.server`.

## Lisans
MIT. Ayrıntı: [`LICENSE`](LICENSE).

## Kaynaklar
- Tangermann, M. ve ark. (2012). Review of the BCI Competition IV. *Frontiers in Neuroscience*, 6, 55.
- Schalk, G. ve ark. (2004). BCI2000: A general-purpose brain-computer interface system. *IEEE TBME*, 51(6), 1034-1043.
- Goldberger, A. L. ve ark. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215-e220.
- Lawhern, V. J. ve ark. (2018). EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces. *Journal of Neural Engineering*, 15(5), 056013.
- Jayaram, V. ve Barachant, A. (2018). MOABB: trustworthy algorithm benchmarking for BCIs. *Journal of Neural Engineering*, 15(6), 066011.
- Gramfort, A. ve ark. (2013). MEG and EEG data analysis with MNE-Python. *Frontiers in Neuroscience*, 7, 267.

### Veri ve yazılım atfı
- **Veri seti 1:** BCI Competition IV 2a (Tangermann ve ark., 2012).
- **Veri seti 2:** PhysioNet EEG Motor Movement/Imagery (Schalk ve ark., 2004; Goldberger ve ark., 2000). PhysioNet üzerinden [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) lisansıyla kullanılmıştır.
- **Yazılım:** MOABB (Jayaram ve Barachant, 2018), MNE-Python (Gramfort ve ark., 2013), EEGNet (Lawhern ve ark., 2018).

