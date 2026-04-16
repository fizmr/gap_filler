"""
methods/profile.py — Referans dönemden öğrenilen profil ile doldurma.
"""

import pandas as pd
import numpy as np
from .base import BaseFiller


class HourlyProfileFill(BaseFiller):
    """
    Dışarıdan verilen referans serinin saatlik ortalamasını kullanır.

    FIX: Registry'de tek instance paylaşıldığından _profile önbellekte kalıyordu.
    Artık fill() her çağrıda yeniden fit eder — farklı serilerle güvenle çalışır.

    Kullanım
    --------
    filler = HourlyProfileFill(reference=train_series)
    filled = filler.fill(masked_series)
    """
    name        = "hourly_profile"
    description = "Referans dönemin saatlik profilini uygular. Train→test senaryoları için ideal."

    def __init__(self, reference: pd.Series | None = None):
        """
        reference=None → doldurulacak serinin kendisi referans olur
                         (mevsimsel saatlik ortalama ile eşdeğer davranış)
        """
        self._reference = reference

    def _build_profile(self, reference: pd.Series) -> dict[int, float]:
        """Referans seriden saatlik profil çıkar."""
        return reference.dropna().groupby(reference.dropna().index.hour).mean().to_dict()

    def fill(self, series: pd.Series) -> pd.Series:
        # FIX: Her çağrıda taze profil — singleton sorununu önler
        ref = self._reference if self._reference is not None else series
        profile = self._build_profile(ref)
        global_mean = float(series.dropna().mean())

        s = series.copy()
        nan_mask = s.isna()
        for i in s[nan_mask].index:
            s[i] = profile.get(i.hour, global_mean)
        return s


class WeeklyProfileFill(BaseFiller):
    """
    Gün-of-week + saat kombinasyonuna göre profil uygular.
    Daha detaylı ama daha fazla geçmiş veri gerektirir.

    FIX: Singleton sorununa karşı HourlyProfileFill ile aynı yaklaşım.
    """
    name        = "weekly_profile"
    description = "Referans dönemin günlük+saatlik profilini uygular. Haftalık döngüler için."

    def __init__(self, reference: pd.Series | None = None):
        self._reference = reference

    def _build_profile(self, reference: pd.Series) -> dict[tuple[int, int], float]:
        """Referans seriden (dayofweek, hour) profil çıkar."""
        ref_clean = reference.dropna()
        return (
            ref_clean
            .groupby([ref_clean.index.dayofweek, ref_clean.index.hour])
            .mean()
            .to_dict()
        )

    def fill(self, series: pd.Series) -> pd.Series:
        # FIX: Her çağrıda taze profil
        ref = self._reference if self._reference is not None else series
        profile = self._build_profile(ref)
        global_mean = float(series.dropna().mean())

        s = series.copy()
        nan_mask = s.isna()
        for i in s[nan_mask].index:
            s[i] = profile.get((i.dayofweek, i.hour), global_mean)
        return s
