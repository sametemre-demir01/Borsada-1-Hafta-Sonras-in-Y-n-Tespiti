# Borsada 1 Hafta Sonrasının Yön Tespiti

Bu proje, hisse senedi verilerini kullanarak **1 hafta sonrası için fiyat yönünü** tahmin etmeyi amaçlar. Çalışmada teknik göstergeler, kural tabanlı bir model, genetik algoritma ile eşik optimizasyonu ve makine öğrenmesi tabanlı bir ensemble yaklaşımı birlikte kullanılır.

## Proje Özeti

Proje iki ana aşamadan oluşur:

1. **Veri hazırlama**
   - Yahoo Finance üzerinden geçmiş hisse verisi çekilir.
   - Teknik göstergeler hesaplanır.
   - 5 gün sonrası için yön etiketi üretilir: `Yükseliş`, `Düşüş`, `Sabit`.

2. **Modelleme ve değerlendirme**
   - Kural tabanlı model oluşturulur.
   - Genetik algoritma ile en iyi eşik değerleri bulunur.
   - Logistic Regression ve Decision Tree modelleri eğitilir.
   - Bu modeller, kural tabanlı model ile birlikte **ensemble** yapıda birleştirilir.

## Kullanılan Teknik Göstergeler

- RSI
- MACD
- Bollinger Bantları
- Stokastik Osilatör
- ATR
- ADX
- CCI
- OBV ve OBV farkı
- Hareketli Ortalama (MA)

## Klasör Yapısı

```text
KODLAMA/
  kod.py                         # Ana çalışma dosyası
  veri_cek.py                    # Veri çekme / ön işleme denemesi
  veriler.csv                    # Örnek veri dosyası
  gercek_borsa_verisi.csv        # Ham veri örneği
  genisletilmis_borsa_verisi.csv # Genişletilmiş veri örneği
  *.png                          # Üretilmiş grafik çıktıları
```

## Kurulum

Python 3.10+ önerilir.

```bash
pip install -r requirements.txt
```

## Çalıştırma

### 1) Veri çekme

Aşağıdaki komut Yahoo Finance üzerinden veri çeker ve işlenmiş CSV üretir:

```bash
python KODLAMA/kod.py fetch --ticker AAPL --start 2022-01-01 --end 2023-01-01 --output KODLAMA/veriler.csv
```

### 2) Ensemble modeli eğitme ve değerlendirme

Mevcut veri dosyası üzerinden genetik algoritmayı çalıştırır ve ensemble model sonuçlarını üretir:

```bash
python KODLAMA/kod.py ensemble --data KODLAMA/veriler.csv --population_size 10 --generations 10 --mutation_rate 0.1 --mutation_range 0.005 --plot --save_fig --presentation
```

## Üretilen Çıktılar

Kod çalıştığında aşağıdaki çıktılar üretilebilir:

- `fitness_history.png`
- `confusion_matrix.png`
- `lr_confusion_matrix.png`
- `dt_confusion_matrix.png`
- `ensemble_confusion_matrix.png`
- `model_accuracies.png`
- `sample_prediction.png`

## Model Akışı

- Teknik göstergeler hesaplanır.
- 5 gün sonrası kapanış değişimine göre sınıf etiketi oluşturulur.
- Kural tabanlı model için eşikler genetik algoritma ile optimize edilir.
- Logistic Regression ve Decision Tree ile tahmin yapılır.
- Sonuçlar soft voting tabanlı ensemble yaklaşımı ile birleştirilir.

## Notlar

- Varsayılan örnek senaryo `AAPL` verisi üzerindedir.
- Grafiklerin gösterilmesi için masaüstü ortamı gerekir.
- Mevcut repoda örnek veri dosyaları ve bazı hazır grafik çıktıları bulunmaktadır.

## Geliştirme Fikirleri

- Zaman serisine uygun doğrulama stratejileri eklemek
- Daha fazla hisse ve endeks üzerinde karşılaştırma yapmak
- XGBoost / Random Forest gibi ek modeller denemek
- Tahminleri arayüz veya notebook üzerinden görselleştirmek
