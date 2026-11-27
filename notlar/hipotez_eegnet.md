Hipotez (EEGNet seed 42 Mod B sonuçları tamamlanmadan yazıldı, 24 Kasım 2026, ~09:20 yerel saat)

Durum: EEGNet Mod B'de yalnızca Kişi 1-3 görülmüştü (Kişi 1 %62,8 | Kişi 2 %31,6 | Kişi 3 %71,2). Kalan 6 kişi (4-9) görülmemişti.
Bu hipotezi Berke önerdi; yapay zekâ asistanı ölçülebilir hâle getirdi.

Hipotez:
Mod A'da CSP8+LDA doğruluğu düşük olan kişilerde (%55'in altı: kişi 2, 5, 6, 7),
EEGNet'in Mod B kazancı (EEGNet Mod B - CSP Mod B, puan) daha büyük olur
(%55 ve üstü olan kişilere göre: kişi 1, 3, 4, 8, 9).

Nasıl bakılacak (sonuç geldikten sonra, önceden belirlendi):
- Kişi bazında kazanç = EEGNet Mod B - CSP Mod B (04_modeB_loso.csv'den).
- İki grubun kazanç ortalamalarını karşılaştır (5'e 4 kişi, yalnızca yön göstergesi, anlamlılık testi yapılmayacak).
- Ek: Mod A CSP doğruluğu ile kazanç arasında Spearman (n=9, yalnızca yön göstergesi).

Uyarılar:
- "Çelişki" ölçülemiyor; bu hipotez "iki günü çelişen kişi" değil "CSP'nin zorlandığı kişi" üzerine kurulu.
- n=9, tek seed (42). Sonuç yön göstergesidir, kanıt değil.
- Eşik %55 elle seçildi; sonuçları görünce değiştirilmeyecek.

SONUÇ (24 Kasım 2026, seed 42, 9 kişinin tamamı görüldükten sonra): DESTEKLENMEDİ.
- Düşük grup (kişi 2, 5, 6, 7) ort. kazanç +1,6 puan; diğer grup (1, 3, 4, 8, 9) +6,9 puan. Beklenenin tersi.
- Kişi 1 hariç diğer grup +1,0 puan (düşük grup +1,6): fark gürültü düzeyinde, işaret yok. Tersine görünen fark kişi 1'den (+30,9) geliyor.
