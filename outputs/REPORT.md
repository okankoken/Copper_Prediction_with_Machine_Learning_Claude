# Bakır tahmini — son veri: 21-30 Kas 2026

Oluşturulma 2026-12-08T18:17:39+00:00 UTC · kod `b3998ad` · 852.7 sn

Son 10 günlük dönem ortalaması: **12.059 USD/t**

## Tahmin (10 günlük dönem ortalamaları)

| Dönem | Tahmin USD/t | Değişim | Geçmiş hata (MAPE) | Yön isabeti |
|---|---:|---:|---:|---:|
| 1-10 Ara 2026 | 12.133 | 0,6% | %1,8 | %65 |
| 11-20 Ara 2026 | 12.190 | 1,1% | %3,3 | %58 |
| 21-31 Ara 2026 | 12.225 | 1,4% | %4,3 | %53 |
| 1-10 Oca 2027 | 12.215 | 1,3% | %5,1 | %55 |
| 11-20 Oca 2027 | 12.176 | 1,0% | %5,8 | %54 |
| 21-31 Oca 2027 | 12.165 | 0,9% | %6,6 | %55 |
| 1-10 Şub 2027 | 12.306 | 2,0% | %7,0 | %56 |
| 11-20 Şub 2027 | 12.311 | 2,1% | %7,5 | %54 |
| 21-28 Şub 2027 | 12.267 | 1,7% | %7,9 | %53 |
| 1-10 Mar 2027 | 12.263 | 1,7% | %8,4 | %53 |
| 11-20 Mar 2027 | 12.285 | 1,9% | %8,9 | %52 |
| 21-31 Mar 2027 | 12.445 | 3,2% | %9,2 | %53 |
| 1-10 Nis 2027 | 12.526 | 3,9% | %9,2 | %57 |
| 11-20 Nis 2027 | 12.762 | 5,8% | %9,6 | %58 |
| 21-30 Nis 2027 | 12.625 | 4,7% | %9,9 | %56 |
| 1-10 May 2027 | 12.803 | 6,2% | %10,3 | %59 |
| 11-20 May 2027 | 12.847 | 6,5% | %10,5 | %59 |
| 21-31 May 2027 | 12.933 | 7,2% | %10,9 | %59 |
| 1-10 Haz 2027 | 12.780 | 6,0% | %11,2 | %61 |
| 11-20 Haz 2027 | 12.691 | 5,2% | %11,5 | %62 |
| 21-30 Haz 2027 | 12.898 | 7,0% | %11,8 | %61 |
| 1-10 Tem 2027 | 12.871 | 6,7% | %11,8 | %63 |
| 11-20 Tem 2027 | 12.845 | 6,5% | %11,7 | %64 |
| 21-31 Tem 2027 | 12.774 | 5,9% | %11,9 | %65 |
| 1-10 Ağu 2027 | 12.801 | 6,1% | %12,0 | %66 |
| 11-20 Ağu 2027 | 12.798 | 6,1% | %12,0 | %67 |
| 21-31 Ağu 2027 | 12.884 | 6,8% | %12,2 | %66 |
| 1-10 Eyl 2027 | 12.659 | 5,0% | %12,3 | %65 |
| 11-20 Eyl 2027 | 12.809 | 6,2% | %12,6 | %64 |
| 21-30 Eyl 2027 | 12.556 | 4,1% | %12,9 | %64 |
| 1-10 Eki 2027 | 12.695 | 5,3% | %13,1 | %65 |
| 11-20 Eki 2027 | 12.716 | 5,4% | %13,6 | %66 |
| 21-31 Eki 2027 | 12.729 | 5,5% | %13,9 | %67 |
| 1-10 Kas 2027 | 12.660 | 5,0% | %14,3 | %69 |
| 11-20 Kas 2027 | 12.640 | 4,8% | %14,6 | %66 |
| 21-30 Kas 2027 | 12.672 | 5,1% | %15,0 | %65 |

## Geriye dönük karne

'Fiyat aynı kalır' tahminine göre hatadaki azalma (%), pozitif = daha iyi.

| Model | 1 ay | 3 ay | 6 ay | 12 ay |
|---|---:|---:|---:|---:|
| Birleşik tahmin (modellerin isabete göre ağırlıklı ortalaması) | -2,5 | -3,6 | 1,6 | 7,5 |
| ElasticNet (tüm girdiler) | -1,3 | -1,1 | -10,0 | -17,4 |
| LightGBM (tüm girdiler + haber) | -4,8 | -11,4 | -11,5 | 4,4 |
| ElasticNet (bakır + haber) | 4,7 | 7,2 | 0,4 | -25,9 |
| ElasticNet (korelasyonla seçilen girdiler) | -10,1 | -12,3 | 4,1 | -4,8 |
| ExtraTrees ormanı (seçilen girdiler) | -3,5 | -2,4 | 1,5 | 3,5 |
| LightGBM (seçilen girdiler) | -11,0 | -9,3 | -1,5 | 4,1 |
| Derin öğrenme: çok katmanlı ağ (MLP) | -9,8 | -18,0 | -8,5 | 2,9 |
| Derin öğrenme: zaman serisi ağı (GRU) | -18,9 | -27,6 | -7,2 | 5,3 |
| LME vadeli eğrisi | 6,2 | 1,9 | 2,0 | 1,7 |

## Haber duyarlılığı katkısı

Haberli ElasticNet'in habersiz ElasticNet'e göre hata azalması (%), aynı dönemde.

| Ufuk | Gözlem | Katkı | p |
|---|---:|---:|---:|
| 1 ay | 204 | 5,8 | 0,017 |
| 3 ay | 193 | 5,1 | 0,074 |
| 6 ay | 175 | 9,9 | 0,067 |
| 12 ay | 139 | -33,3 | 0,798 |

## Model ağırlıkları (son tahmin)

| Model | 1 ay | 3 ay | 6 ay | 12 ay |
|---|---:|---:|---:|---:|
| ElasticNet (tüm girdiler) | 13% | 13% | 13% | 13% |
| ElasticNet (bakır + haber) | 13% | 15% | 15% | 12% |
| ElasticNet (korelasyonla seçilen girdiler) | 13% | 12% | 17% | 12% |
| ExtraTrees ormanı (seçilen girdiler) | 13% | 13% | 12% | 11% |
| LightGBM (tüm girdiler + haber) | 13% | 12% | 11% | 14% |
| LightGBM (seçilen girdiler) | 12% | 12% | 11% | 12% |
| Derin öğrenme: zaman serisi ağı (GRU) | 11% | 11% | 11% | 12% |
| Derin öğrenme: çok katmanlı ağ (MLP) | 12% | 12% | 11% | 13% |

## Bakırın gelecekteki fiyatıyla en güçlü ilişkili girdiler

| Girdi | Aynı ay | En güçlü ilişki | Gecikme | Ufuk | Korelasyon |
|---|---:|---|---:|---:|---:|
| ABD sanayi üretimi | 0,05 | 12 aylık değişim | 4 ay | 11 ay | -0,74 |
| Antofagasta | 0,71 | 1 aylık değişim | 0 ay | 1 ay | 0,35 |
| Bakır madencileri ETF (COPX) | 0,82 | 1 aylık değişim | 0 ay | 1 ay | 0,32 |
| Southern Copper | 0,68 | 1 aylık değişim | 0 ay | 1 ay | 0,31 |
| Peru BVL | 0,49 | 1 aylık değişim | 0 ay | 1 ay | 0,28 |

## Sınırlar

- Veriler güncel sürümdür; geçmişte ilk yayımlanan değerler değildir.
- Haber verisi 2017'den başlar.
- Yatırım tavsiyesi değildir.
