"""
methods/interpolation.py — İnterpolasyon yöntemleri.
"""

import pandas as pd
from .base import BaseFiller


class LinearInterp(BaseFiller):
    name        = "linear"
    description = "İki bilinen nokta arasına doğru çizer. Kısa boşluklar için iyi başlangıç."

    def fill(self, series: pd.Series) -> pd.Series:
        return series.interpolate(method="linear")


class SplineInterp(BaseFiller):
    """
    Uyarı: Uzun veya gürültülü boşluklarda Runge fenomeni nedeniyle
    değerleri gerçek veri aralığının çok dışına çıkarabilir.
    Yalnızca kısa, düz sinyallerde kullanın.
    """
    name        = "spline"
    description = (
        "Pürüzsüz eğri uydurur. Kısa/düz sinyallerde iyi; "
        "uzun/gürültülü boşluklarda Runge riski taşır — dikkatli kullanın."
    )

    def __init__(self, order: int = 3):
        self.order = order

    def fill(self, series: pd.Series) -> pd.Series:
        return series.interpolate(method="spline", order=self.order)


class PolynomialInterp(BaseFiller):
    """Spline ile aynı uyarılar geçerli."""
    name        = "polynomial"
    description = "Polinom uydurur. Uzun boşluklarda Runge riski; yalnızca kısa boşluklar için."

    def __init__(self, order: int = 2):
        self.order = order

    def fill(self, series: pd.Series) -> pd.Series:
        return series.interpolate(method="polynomial", order=self.order)