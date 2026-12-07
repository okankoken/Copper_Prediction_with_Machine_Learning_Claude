# Bakır tahmini — son veri: 21-30 Kas 2026

Oluşturulma 2026-12-07T21:40:00+00:00 UTC · kod `36d07ce` · 288.0 sn

Son 10 günlük dönem ortalaması: **12.059 USD/t**

## Tahmin (10 günlük dönem ortalamaları)

| Dönem | Tahmin USD/t | Değişim | Geçmiş hata (MAPE) | Yön isabeti |
|---|---:|---:|---:|---:|
| 1-10 Ara 2026 | 12.165 | 0,9% | %1,7 | %66 |
| 11-20 Ara 2026 | 12.122 | 0,5% | %3,2 | %59 |
| 21-31 Ara 2026 | 12.181 | 1,0% | %4,2 | %53 |
| 1-10 Oca 2027 | 12.103 | 0,4% | %5,0 | %52 |
| 11-20 Oca 2027 | 12.041 | -0,2% | %5,7 | %52 |
| 21-31 Oca 2027 | 12.091 | 0,3% | %6,5 | %49 |
| 1-10 Şub 2027 | 12.172 | 0,9% | %6,8 | %53 |
| 11-20 Şub 2027 | 12.231 | 1,4% | %7,3 | %53 |
| 21-28 Şub 2027 | 12.200 | 1,2% | %7,7 | %58 |
| 1-10 Mar 2027 | 12.165 | 0,9% | %8,2 | %56 |
| 11-20 Mar 2027 | 12.138 | 0,6% | %8,7 | %56 |
| 21-31 Mar 2027 | 12.173 | 0,9% | %9,0 | %54 |
| 1-10 Nis 2027 | 12.230 | 1,4% | %9,5 | %55 |
| 11-20 Nis 2027 | 12.354 | 2,4% | %10,3 | %53 |
| 21-30 Nis 2027 | 12.344 | 2,4% | %10,8 | %52 |
| 1-10 May 2027 | 12.365 | 2,5% | %11,2 | %52 |
| 11-20 May 2027 | 12.375 | 2,6% | %11,6 | %50 |
| 21-31 May 2027 | 12.347 | 2,4% | %12,2 | %50 |
| 1-10 Haz 2027 | 12.405 | 2,9% | %12,7 | %50 |
| 11-20 Haz 2027 | 12.344 | 2,4% | %13,2 | %46 |
| 21-30 Haz 2027 | 12.361 | 2,5% | %13,6 | %46 |
| 1-10 Tem 2027 | 12.225 | 1,4% | %13,8 | %46 |
| 11-20 Tem 2027 | 12.207 | 1,2% | %13,9 | %46 |
| 21-31 Tem 2027 | 12.123 | 0,5% | %13,9 | %49 |
| 1-10 Ağu 2027 | 12.088 | 0,2% | %13,9 | %51 |
| 11-20 Ağu 2027 | 12.153 | 0,8% | %13,9 | %50 |
| 21-31 Ağu 2027 | 12.188 | 1,1% | %14,1 | %53 |
| 1-10 Eyl 2027 | 12.169 | 0,9% | %16,6 | %47 |
| 11-20 Eyl 2027 | 12.110 | 0,4% | %16,7 | %47 |
| 21-30 Eyl 2027 | 12.069 | 0,1% | %16,9 | %47 |
| 1-10 Eki 2027 | 12.166 | 0,9% | %17,0 | %48 |
| 11-20 Eki 2027 | 12.194 | 1,1% | %17,1 | %50 |
| 21-31 Eki 2027 | 12.232 | 1,4% | %17,2 | %54 |
| 1-10 Kas 2027 | 12.089 | 0,2% | %17,4 | %56 |
| 11-20 Kas 2027 | 12.134 | 0,6% | %17,6 | %57 |
| 21-30 Kas 2027 | 11.993 | -0,6% | %17,7 | %57 |

## Geriye dönük karne

'Fiyat aynı kalır' tahminine göre hatadaki azalma (%), pozitif = daha iyi.

| Model | 1 ay | 3 ay | 6 ay | 12 ay |
|---|---:|---:|---:|---:|
| ML tahmini (3 modelin ortalaması) | 0,6 | -0,7 | -6,1 | -5,7 |
| ElasticNet (bakır + makro) | 1,8 | -1,0 | -8,4 | -16,5 |
| LightGBM (bakır + makro + haber) | -2,6 | -10,6 | -13,0 | 1,9 |
| ElasticNet (bakır + haber) | 4,2 | 7,1 | 7,6 | -12,4 |
| LME vadeli eğrisi | 6,2 | 1,9 | 2,0 | 1,7 |

## Haber duyarlılığı katkısı

Haberli ElasticNet'in habersiz ElasticNet'e göre hata azalması (%), aynı dönemde.

| Ufuk | Gözlem | Katkı | p |
|---|---:|---:|---:|
| 1 ay | 204 | 0,8 | 0,348 |
| 3 ay | 193 | 5,0 | 0,078 |
| 6 ay | 175 | 6,2 | 0,140 |
| 12 ay | 139 | -30,8 | 0,806 |

## Tahmini en çok etkileyen girdiler (3 ay)

**Yukarı itenler:** Japonya 10 yıllık faiz (12 aylık değişim) (43 $); Çin sabit sermaye yatırımı (12 aylık değişim) (24 $); Bakır 12 aylık ortalamadan sapma (17 $); BYD (3 aylık değişim) (13 $); Çin sanayi üretimi (12 aylık değişim) (12 $); Bakır 6 aylık getiri (7 $); Bakır 3 aylık getiri (5 $); ABD ÜFE (12 aylık değişim) (3 $)

**Aşağı çekenler:** Eaton (elektrik ekipmanı) (3 aylık değişim) (-67 $); Fed faizi (12 aylık değişim) (-26 $); Altın (12 aylık değişim) (-10 $); Çinko fiyatı (12 aylık değişim) (-10 $); Çin ÜFE (12 aylık değişim) (-10 $); NVIDIA (12 aylık değişim) (-9 $); LME bakır stoku 12 aylık değişim (-9 $); Peru dizel fiyatı (12 aylık değişim) (-8 $)

## Sınırlar

- Veriler güncel sürümdür; geçmişte ilk yayımlanan değerler değildir.
- Haber verisi 2017'den başlar.
- Yatırım tavsiyesi değildir.
