# EEG motor imagery: kişi-içi ve kişiler-arası genelleme

> Taslak. Bölümler proje ilerledikçe doldurulacak.

## Soru
Beyin sinyalinden (EEG), bir kişinin sol el, sağ el, ayak ya da dil hareketini hayal ettiğini tahmin edebilir miyiz? Bu tahmin, modelin daha önce hiç görmediği bir insanda da çalışır mı?

## Veri ve protokol
_(doldurulacak: BNCI2014_001, 9 kişi, 4 sınıf; Mod A / Mod B tanımı; metrik; protokol modelden önce yazıldı, bkz. `notlar/protokol.md`)_

## Sonuçlar
Dengeli doğruluk, 9 kişinin ortalaması (şans %25). EEGNet için üç rastgele başlangıcın (seed 42, 43, 44) ortalaması; ana sonuç seed 42, diğer ikisi yalnızca oynaklık göstergesi.

| Yöntem | Mod A (kişi-içi) | Mod B (kişiler-arası) |
|---|---|---|
| CSP8 + LDA | %60,6 | %40,0 |
| EEGNet-8,2 | %66,0 | %44,7 |

Kişi-içi senaryoda EEGNet, ortalamada CSP+LDA'dan daha yüksek doğruluk verdi (%66,0'a karşı %60,6; 9 kişinin 6'sında). Kişiler-arası senaryoda fark küçük (+4,7 puan) ve büyük kısmı tek bir kişiden (kişi 1) geliyor; onu çıkarınca fark yaklaşık 1,5 puana düşüyor. Bu yüzden EEGNet'in üstünlüğü için yeterli veri yok. 9 kişiyle sonuçlar kesin değil, yön göstergesi.

EEGNet'in ortalaması seed'ler arasında kararlı (Mod B'de 0,5 puan, Mod A'da 3 puan oynadı), ama kişi bazında oynak: tek bir kişinin sonucu seed'ler arasında 10 puana kadar değişti.

Ham sonuçlar: `results/` klasörü (`04_modeB_loso.csv`, `04_A_vs_B.csv`, `05_eegnet_seed*.csv`).

## Keşif amaçlı bulgu (protokolde yoktu)
Mod B sonuçlarına baktıktan sonra şu soruyu sorduk: kişi-içi testte (Mod A) başarılı olan kişiler, hiç görülmedikleri kişiler-arası testte (Mod B) de başarılı mı? 9 kişide Mod A ve Mod B doğrulukları arasındaki Spearman sıra korelasyonu ρ = 0,82 (p = 0,007) çıktı. Yani sıralama büyük ölçüde korunuyor. En belirgin istisna kişi 1: Mod A'da %74 ile en iyilerden biri olmasına rağmen Mod B'de %32'ye düşüyor.

Bu bulguyu dikkatle okumak gerekiyor:
- Hipotez veriye bakıldıktan sonra kuruldu ve yalnızca 9 kişiye dayanıyor. Kesin bir sonuç değil, bir ipucu.
- İki mod aynı test oturumunu kullanıyor. Kişinin o günkü kaydı temizse iki mod da iyi, gürültülüyse ikisi de kötü çıkar. Bu nedenle ilişkinin bir kısmı "kişinin kendi içinde tutarlı olması" değil, yalnızca sinyal kalitesi olabilir. Bu veriyle ikisi ayrılamıyor.
- Bu hipotez, daha çok kişili bir veri setinde ölçümden önce yazılarak yeniden test edilecek.

Hesap: `results/04_A_vs_B.csv` üzerinde `scipy.stats.spearmanr(acc_A, acc_B)`.

## Sınırlamalar
_(doldurulacak: Mod B eğitim kümesi Mod A'dan 16 kat büyük; Mod B naif LOSO, kişiler arası hizalama yok; n=9)_


EEGNet, CSP+LDA'ya göre ortalamada daha yüksek doğruluk verdi: kişi-içinde %67,4'e karşı %60,6 (9 kişinin 7'sinde daha iyi), kişiler-arası testte %44,6'ya karşı %40,0 (6'sında daha iyi). Kişiler-arası farkın büyük kısmı tek bir kişiden (kişi 1) geliyor, onu çıkarınca fark yaklaşık 1,3 puana düşüyor. Yani tek seed ve 9 kişiyle bu fark bir yön göstergesi, kanıt değil. Her iki yöntemde de kişi-içi doğruluk kişiler-arasından yüksek çıktı.
