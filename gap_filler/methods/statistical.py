"""
methods/statistical.py — İstatistiksel doldurma yöntemleri.
"""

import pandas as pd
import numpy as np
from .base import BaseFiller


class RollingMeanFill(BaseFiller):
    name        = "rolling_mean"
    description = "Çevre pencerenin ortalamasıyla doldurur. Gürültülü serilerde etkili."

    def __init__(self, window: int | None = None):
        self._window = window

    def fill(self, series: pd.Series) -> pd.Series:
        window = self._resolve_window(series)
        roll = series.rolling(window=window, min_periods=1, center=True).mean()
        filled = series.fillna(roll)
        return filled.ffill().bfill()

    def _resolve_window(self, series: pd.Series) -> int:
        if self._window is not None:
            return self._window
        try:
            freq = pd.infer_freq(series.index)
            if freq:
                offset = pd.tseries.frequencies.to_offset(freq)
                if offset:
                    secs = offset.nanos / 1e9
                    if secs <= 300:    return 12
                    if secs <= 3600:   return 6
                    if secs <= 86400:  return 7
        except Exception:
            pass
        return 7


class SeasonalMeanFill(BaseFiller):
    name        = "seasonal"
    description = "Aynı mevsimsel dilimin geçmiş ortalamasıyla doldurur. Mevsimsel örüntülerde güçlü."

    def __init__(self, period: int | None = None):
        self._period = period

    def fill(self, series: pd.Series) -> pd.Series:
        period = self._resolve_period(series)

        # FIX: Eski döngü her NaN için ayrı get_loc çağrısı yapıyordu → O(n*m).
        # Yeni yaklaşım: groupby ile tüm mevsimsel ortalamaları tek seferde hesapla → O(n).
        s = series.copy()
        positions   = np.arange(len(s))
        season_keys = positions % period
        valid_mask  = s.notna().values

        if valid_mask.sum() == 0:
            return s.fillna(0.0)

        # Mevsimsel ortalama tablosu
        vals = s.values.copy().astype(float)
        vals[~valid_mask] = np.nan
        season_mean = (
            pd.Series(vals, index=season_keys)
            .groupby(level=0)
            .mean()
        )
        global_mean = float(np.nanmean(vals))

        nan_positions = positions[~valid_mask]
        nan_keys      = nan_positions % period
        fill_values   = pd.Series(nan_keys).map(season_mean).fillna(global_mean).values

        result = s.copy()
        result.iloc[~valid_mask] = fill_values
        return result

    def _resolve_period(self, series: pd.Series) -> int:
        if self._period is not None:
            return self._period
        try:
            freq = pd.infer_freq(series.index)
            if freq:
                offset = pd.tseries.frequencies.to_offset(freq)
                if offset:
                    secs = offset.nanos / 1e9
                    if secs <= 300:   return 288
                    if secs <= 3600:  return 24
                    if secs <= 86400: return 7
        except Exception:
            pass
        return 7
