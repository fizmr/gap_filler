# gap_filler 🔧

**[English](#english) | [Türkçe](#türkçe)**

---

<a name="english"></a>
## English

A modular Python toolkit for detecting, simulating, and filling gaps in time series data.

### Features

- **10+ filling methods** — forward fill, linear/spline interpolation, rolling mean, seasonal mean, hourly/weekly profile
- **Realistic gap simulation** — MCAR / MAR / MNAR mechanisms via `gap_creator.py`
- **Smart method selector** — automatically chooses the best methods using ADF, KPSS, ACF, STL tests
- **Backtesting** — inject artificial gaps, fill them, measure MAE / RMSE / MAPE
- **Interactive visualizer** — gallery view with ◀ ▶ navigation across all gaps

### Test Data
**[Numenta NAB](https://github.com/numenta/NAB/tree/master/data/artificialWithAnomaly)**

### Installation

```bash
git clone https://github.com/your-username/gap_filler.git
cd gap_filler
pip install -r requirements.txt
```

### Quick Start

```python
from gap_filler import run

# Auto mode — selector picks best methods
result = run("data.csv", date_col="timestamp", value_col="value", plot=True)

# Manual mode — choose methods yourself
result = run("data.csv", methods=["linear", "seasonal", "ffill"])

# Run backtesting
result = run("data.csv", run_backtest=True)

# Access filled series
result.filled["seasonal"]   # pd.Series
result.scores               # MAE / RMSE DataFrame
```

### Command Line

```bash
# Default run (auto method selection)
python main.py data.csv

# Specify column names
python main.py data.csv --date timestamp --value flow

# Run specific methods
python main.py data.csv --methods linear seasonal rolling_mean

# Disable auto-selector (run all methods)
python main.py data.csv --no-selector

# Run backtesting
python main.py data.csv --backtest

# Save results to folder
python main.py data.csv --save-dir output/ --no-plot

# List available methods
python main.py --list-methods
```

### Gap Creator

```bash
# MCAR — completely random gaps
python gap_creator.py data.csv --mechanism mcar --count 2

# MAR — gaps during night hours (maintenance scenario)
python gap_creator.py data.csv --mechanism mar --mar-condition night --mar-hours 0 6

# MNAR — sensor overflow (high values go missing)
python gap_creator.py data.csv --mechanism mnar --mnar-tail upper

# All mechanisms — short=MCAR, mid=MAR, long=MNAR
python gap_creator.py data.csv --mechanism all --count 2

# Create gaps then run filler immediately
python gap_creator.py data.csv --mechanism all --run-filler
```

### Available Methods

| Method | Description |
|---|---|
| `ffill` | Forward fill — carries last valid value forward |
| `bfill` | Backward fill — pulls next valid value back |
| `mean` | Global mean fill |
| `median` | Global median fill |
| `linear` | Linear interpolation between known points |
| `spline` | Cubic spline — smooth curve (risk of Runge effect on long gaps) |
| `polynomial` | Polynomial interpolation (same Runge risk) |
| `rolling_mean` | Surrounding window average |
| `seasonal` | Historical mean of the same seasonal slot |
| `hourly_profile` | Hour-of-day profile from reference period |
| `weekly_profile` | Day-of-week + hour profile from reference period |

### Project Structure

```
gap_filler/              ← Python package
  __init__.py
  pipeline.py            ← main entry point: run()
  io.py                  ← CSV loading & series analysis
  detector.py            ← gap detection
  evaluator.py           ← MAE / RMSE backtesting
  selector.py            ← statistical method selector
  visualizer.py          ← matplotlib gallery & bar charts
  methods/
    base.py              ← BaseFiller abstract class
    simple.py            ← ffill, bfill, mean, median
    interpolation.py     ← linear, spline, polynomial
    statistical.py       ← rolling_mean, seasonal
    profile.py           ← hourly_profile, weekly_profile
    registry.py          ← method registration system
gap_creator.py           ← realistic gap simulator (MCAR/MAR/MNAR)
main.py                  ← CLI entry point
requirements.txt
```

### Adding a Custom Method

```python
from gap_filler.methods.base import BaseFiller
from gap_filler.methods.registry import register
import pandas as pd

class MyFiller(BaseFiller):
    name = "my_method"
    description = "My custom filling logic."

    def fill(self, series: pd.Series) -> pd.Series:
        return series.fillna(series.median())   # example

register(MyFiller())

# Now use it
result = run("data.csv", methods=["my_method", "linear"])
```

---

<a name="türkçe"></a>
## Türkçe

Zaman serisi verilerindeki boşlukları tespit etmek, simüle etmek ve doldurmak için modüler bir Python araç seti.

### Özellikler

- **10+ doldurma yöntemi** — ffill, lineer/spline interpolasyon, rolling mean, mevsimsel ortalama, saatlik/haftalık profil
- **Gerçekçi boşluk simülasyonu** — `gap_creator.py` ile MCAR / MAR / MNAR mekanizmaları
- **Akıllı yöntem seçici** — ADF, KPSS, ACF, STL testleriyle otomatik yöntem önerir
- **Backtesting** — yapay boşluk aç, doldur, MAE / RMSE / MAPE ölç
- **İnteraktif görselleştirici** — ◀ ▶ butonlarıyla tüm boşluklar arasında galeri gezintisi

### Test Verisi
**[Numenta NAB](https://github.com/numenta/NAB/tree/master/data/artificialWithAnomaly)**

### Kurulum

```bash
git clone https://github.com/kullanici-adi/gap_filler.git
cd gap_filler
pip install -r requirements.txt
```

### Hızlı Başlangıç

```python
from gap_filler import run

# Otomatik mod — selector en iyi yöntemleri seçer
result = run("veri.csv", date_col="timestamp", value_col="value", plot=True)

# Manuel mod — yöntemleri kendin belirle
result = run("veri.csv", methods=["linear", "seasonal", "ffill"])

# Backtesting çalıştır
result = run("veri.csv", run_backtest=True)

# Doldurulmuş seriye erişim
result.filled["seasonal"]   # pd.Series
result.scores               # MAE / RMSE DataFrame
```

### Komut Satırı

```bash
# Varsayılan çalıştırma (otomatik yöntem seçimi)
python main.py veri.csv

# Kolon adlarını belirt
python main.py veri.csv --date timestamp --value akis

# Belirli yöntemleri çalıştır
python main.py veri.csv --methods linear seasonal rolling_mean

# Otomatik seçiciyi kapat (tüm yöntemleri çalıştır)
python main.py veri.csv --no-selector

# Backtesting yap
python main.py veri.csv --backtest

# Sonuçları klasöre kaydet
python main.py veri.csv --save-dir cikti/ --no-plot

# Mevcut yöntemleri listele
python main.py --list-methods
```

### Gap Creator

```bash
# MCAR — tamamen rastgele boşluklar
python gap_creator.py veri.csv --mechanism mcar --count 2

# MAR — gece saatlerinde boşluk (bakım senaryosu)
python gap_creator.py veri.csv --mechanism mar --mar-condition night --mar-hours 0 6

# MNAR — sensör taşması (yüksek değerler kaybolur)
python gap_creator.py veri.csv --mechanism mnar --mnar-tail upper

# Hepsi — short=MCAR, mid=MAR, long=MNAR
python gap_creator.py veri.csv --mechanism all --count 2

# Boşluk aç → hemen doldur
python gap_creator.py veri.csv --mechanism all --run-filler
```

### Mevcut Yöntemler

| Yöntem | Açıklama |
|---|---|
| `ffill` | Son geçerli değeri ileri taşır |
| `bfill` | Sonraki geçerli değeri geri taşır |
| `mean` | Global ortalama ile doldurur |
| `median` | Global medyan ile doldurur |
| `linear` | İki bilinen nokta arasına doğru çizer |
| `spline` | Kübik spline — pürüzsüz eğri (uzun boşluklarda Runge riski) |
| `polynomial` | Polinom interpolasyonu (aynı Runge riski) |
| `rolling_mean` | Çevre pencere ortalaması |
| `seasonal` | Aynı mevsimsel dilimin geçmiş ortalaması |
| `hourly_profile` | Referans dönemin saatlik profili |
| `weekly_profile` | Referans dönemin gün+saat profili |

### Proje Yapısı

```
gap_filler/              ← Python paketi
  __init__.py
  pipeline.py            ← ana giriş noktası: run()
  io.py                  ← CSV yükleme ve seri analizi
  detector.py            ← boşluk tespiti
  evaluator.py           ← MAE / RMSE backtesting
  selector.py            ← istatistiksel yöntem seçici
  visualizer.py          ← matplotlib galeri ve bar grafikleri
  methods/
    base.py              ← BaseFiller soyut sınıfı
    simple.py            ← ffill, bfill, mean, median
    interpolation.py     ← linear, spline, polynomial
    statistical.py       ← rolling_mean, seasonal
    profile.py           ← hourly_profile, weekly_profile
    registry.py          ← yöntem kayıt sistemi
gap_creator.py           ← gerçekçi boşluk simülatörü (MCAR/MAR/MNAR)
main.py                  ← CLI giriş noktası
requirements.txt
```

### Özel Yöntem Ekleme

```python
from gap_filler.methods.base import BaseFiller
from gap_filler.methods.registry import register
import pandas as pd

class BenimYontemim(BaseFiller):
    name = "benim_yontemim"
    description = "Özel doldurma mantığım."

    def fill(self, series: pd.Series) -> pd.Series:
        return series.fillna(series.median())   # örnek

register(BenimYontemim())

# Artık kullanabilirsin
result = run("veri.csv", methods=["benim_yontemim", "linear"])
```
