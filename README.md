# 🟠 Copper Prediction with Machine Learning — Claude

LME bakır nakit fiyatı için 12 ay ileri tahmin. Her ay üç döneme bölünüyor (1–10, 11–20, 21–ay sonu),
yani toplam **36 dönemlik tek bir tahmin** üretiliyor.

🌐 **Canlı panel:** https://copper-prediction-with-machine-learning-claude.streamlit.app/
(sayfalar: Tahmin · Korelasyon · Haberler · Veri)

## Ne yapıyor?

1. **Veri:** LME günlük bakır fiyatı ve stokları (2008+) ve 152 seri: metaller, LME/SHFE stokları, enerji,
   kurlar, faizler, ABD/Avrupa/Asya/Çin/Türkiye ekonomisi, G20 öncü göstergesi, ülke borsa endeksleri, bakır
   şirketi hisseleri, Peru maliyetleri, belirsizlik/jeopolitik risk, Baltık kuru yük ve liman trafiği,
   2010'dan beri bakır haber başlıkları ve GDELT haberleri (2017+).
2. **Haber duyarlılığı:** GDELT'in haber tonu ve haber ilgisi ölçülüyor. Bakır haber başlıkları ayrıca
   **FinBERT** (finans metinleri için eğitilmiş BERT modeli) ile olumlu/olumsuz puanlanıyor.
3. **Korelasyon taraması:** Her serinin 1 ve 12 aylık değişimi, 0–12 ay gecikmeyle, bakırın sonraki
   1–12 aylık değişimiyle karşılaştırılıyor (aynı ay dahil). Her tahmin gününde, yalnızca o güne kadarki
   veriyle, her ufuk için eski ve yeni dönemde aynı yönde en güçlü ilişkiyi gösteren 20 girdi seçiliyor.
4. **Modeller (8):**
   - ElasticNet: bakır + makro · LightGBM: bakır + makro + haber · ElasticNet: bakır + haber.
   - Taranmış girdilerle ElasticNet, ExtraTrees, LightGBM.
   - Derin öğrenme: çok katmanlı ağ (MLP) ve GRU (son 6 dönemi sırayla okuyan ağ), 36 ufku birlikte tahmin ediyor.
   Yayımlanan tek tahmin, modellerin son 3 yıldaki isabetine göre ağırlıklandırılmış birleşimi.
5. **Optimizasyon:** Hiperparametreler her yıl, arada boşluk bırakan zaman serisi çapraz doğrulamasıyla
   yeniden seçiliyor. ElasticNet için alpha ve L1 oranı ayarlanıyor; LightGBM için 7 parametrede rastgele
   arama yapılıyor.
6. **Dürüst test:** 2015'ten bu yana her 10 günlük dönem için, yalnızca o gün bilinebilecek veriyle
   yeniden eğitim ve tahmin yapılıyor (426 başlangıç × 36 ufuk). Testler, gelecekteki verinin geçmiş
   tahmine sızmadığını doğruluyor.
7. **Korelasyon sayfası:** Her girdinin aynı ay ve gecikmeli korelasyonu (gecikme × ufuk ısı haritası),
   modelin bugün seçtiği girdiler ve bunların yukarı/aşağı işareti.

## Kullanım (Windows PC)

```bat
cd /d D:\Copper_Prediction_with_Machine_Learning_Claude
run.cmd setup       :: ilk sefer: .venv ve tüm kütüphaneler
run.cmd update      :: günlük iş: VM'den veri + haberler + model + testler + GitHub
run.cmd run         :: sadece model ve tahmin (~15 dk)
run.cmd test        :: sızıntı ve tutarlılık testleri
run.cmd dashboard   :: panel: http://localhost:8510
```

LME ve makro ham verileri hâlâ VM'deki `Copper_Prediction_with_Machine_Learning` projesinin Airflow
akışından gelir; `run.cmd data` bunları SSH ile (`train@127.0.0.1`) kopyalar. Başka bir kaynak için
`COPPER_SOURCE_PROJECT` (yerel klasör) ya da `COPPER_SOURCE_SSH` (`kullanıcı@sunucu:yol`) ayarlanabilir.
Linux/VM'de `run.sh` aynı işleri yapar.

## Yapı

```text
copperlab/
  config.py     ayarlar, 152 serilik kaynak listesi (yayın gecikmeleriyle), Türkçe adlar
  dekad.py      10 günlük dönem takvimi
  data.py       bakır dönem fiyatları, makro veriler, tahmin başlangıcı koruması
  news.py       GDELT haber tonu/ilgisi + başlıklar, FinBERT puanlama
  features.py   girdiler ve hedefler
  experts.py    ElasticNet / LightGBM / haberli ElasticNet, yıllık hiperparametre ayarı
  leadlag.py    aynı ay ve gecikmeli korelasyon tablosu
  screen.py     her tahmin gününde korelasyonla girdi seçimi
  selected.py   seçilen girdilerle ElasticNet / ExtraTrees / LightGBM
  deep.py       MLP ve GRU (PyTorch)
  combine.py    isabete göre ağırlıklı birleşim
  newshist.py   2010+ haber başlıklarından aylık duyarlılık
  metrics.py    hata ölçüleri, Diebold–Mariano testi
  pipeline.py   uçtan uca çalıştırma, arşiv
  report.py     outputs/REPORT.md
app/            Streamlit: Tahmin, Korelasyon, Haberler, Veri sayfaları
tests/          sızıntı ve tutarlılık testleri
```

## Çıktılar (`outputs/`)

| Dosya | İçerik |
|---|---|
| `forecast_latest.csv` | 36 dönemlik tahmin ve her dönemin geçmiş hata oranı |
| `leadlag_correlations.csv` | Seri × dönüşüm × gecikme × ufuk korelasyonları |
| `leadlag_summary.csv` | Her serinin aynı ay ve en güçlü gecikmeli korelasyonu, güvenilirlik |
| `model_inputs_latest.csv` | Bugünkü tahminde seçilen girdiler ve işaretleri |
| `input_selection_frequency.csv` | 2015'ten beri hangi girdinin ne sıklıkla seçildiği |
| `model_weights_latest.csv` | Birleşimdeki model ağırlıkları |
| `metrics_by_horizon.csv` | Model × ufuk başına geriye dönük ölçüler |
| `news_sentiment.csv` | 10 günlük haber tonu, ilgi ve FinBERT duyarlılığı |
| `news_value_test.csv` | Haber eklemenin tahmini iyileştirip iyileştirmediği |
| `tuning.csv` | Her yıl seçilen hiperparametreler |
| `REPORT.md`, `run_manifest.json`, `archive/` | Özet rapor, çalıştırma kaydı, yayımlanmış tahminler |

> Araştırma amaçlıdır, yatırım tavsiyesi değildir.
