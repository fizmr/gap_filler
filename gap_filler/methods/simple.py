"""
methods/simple.py — Basit taşıma ve istatistik yöntemleri.
"""

import pandas as pd
from .base import BaseFiller


class ForwardFill(BaseFiller):
    name        = "ffill"
    description = "Son geçerli değeri ileri taşır. Gerçek zamanlı sistemlerde nedenselliği korur."

    def fill(self, series: pd.Series) -> pd.Series:
        return series.ffill()


class BackwardFill(BaseFiller):
    name        = "bfill"
    description = "Sonraki geçerli değeri geri taşır. Yalnızca offline analizlerde kullanın."

    def fill(self, series: pd.Series) -> pd.Series:
        return series.bfill()


class MeanFill(BaseFiller):
    name        = "mean"
    description = "Tüm serinin ortalamasıyla doldurur. Varyansı düşürür; keşif dışında önerilmez."

    def fill(self, series: pd.Series) -> pd.Series:
        return series.fillna(series.mean())


class MedianFill(BaseFiller):
    name        = "median"
    description = "Medyanla doldurur. Aykırı değerlere karşı ortalamadan daha dayanıklı."

    def fill(self, series: pd.Series) -> pd.Series:
        return series.fillna(series.median())