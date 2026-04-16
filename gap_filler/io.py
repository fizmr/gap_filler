"""
io.py — CSV okuma ve serinin otomatik analizi.

Beklenen CSV formatı:
    date,value
    2024-01-01,123.4
    2024-01-02,NaN       ← zaten eksik
    2024-01-03,125.1

Kolon adları farklıysa date_col / value_col parametreleriyle belirtin.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SeriesInfo:
    """Yüklenen serinin otomatik çıkarılan özellikleri."""
    n_total: int
    n_missing: int
    missing_pct: float
    freq: Optional[str]          # pandas frekans kodu: '5min', '1h', 'D' …
    freq_seconds: Optional[float]
    start: pd.Timestamp
    end: pd.Timestamp
    mean: float
    std: float
    min_val: float
    max_val: float
    gap_groups: int              # kaç ayrı boşluk bloğu
    seasonality_hint: str        # 'daily', 'weekly', 'none', 'unknown'

    def __str__(self):
        lines = [
            f"  Toplam nokta   : {self.n_total}",
            f"  Eksik          : {self.n_missing}  ({self.missing_pct:.1f}%)",
            f"  Aralık         : {self.start}  →  {self.end}",
            f"  Frekans        : {self.freq or 'düzensiz'}",
            f"  Boşluk grubu   : {self.gap_groups}",
            f"  Ort / Std      : {self.mean:.3f} / {self.std:.3f}",
            f"  Min / Max      : {self.min_val:.3f} / {self.max_val:.3f}",
            f"  Mevsimsellik   : {self.seasonality_hint}",
        ]
        return "\n".join(lines)


def load(
    path: str | Path,
    date_col: str = "date",
    value_col: str = "value",
    sep: str = ",",
    decimal: str = ".",
) -> tuple[pd.Series, SeriesInfo]:
    """
    CSV'yi okur, seri + özet bilgi döner.

    Returns
    -------
    series : pd.Series
        Zaman damgası indeksli, adı value_col olan seri.
        Mevcut NaN'lar korunur.
    info   : SeriesInfo
        Otomatik çıkarılan meta veriler.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dosya bulunamadı: {path}")

    df = pd.read_csv(path, sep=sep, decimal=decimal, low_memory=False)

    # Kolon adı esnekliği — büyük/küçük harf, boşluk
    col_map = {c.strip().lower(): c for c in df.columns}
    date_col_actual  = col_map.get(date_col.lower(), date_col)
    value_col_actual = col_map.get(value_col.lower(), value_col)

    if date_col_actual not in df.columns:
        raise KeyError(f"'{date_col}' kolonu bulunamadı. Mevcut: {list(df.columns)}")
    if value_col_actual not in df.columns:
        raise KeyError(f"'{value_col}' kolonu bulunamadı. Mevcut: {list(df.columns)}")

    df[date_col_actual] = pd.to_datetime(df[date_col_actual])
    df = df.sort_values(date_col_actual).drop_duplicates(date_col_actual)
    df = df.set_index(date_col_actual)

    # Ondalık virgül düzeltmesi (Avrupa formatı)
    if df[value_col_actual].dtype == object:
        df[value_col_actual] = (
            df[value_col_actual]
            .astype(str)
            .str.replace(",", ".", regex=False)
        )
    df[value_col_actual] = pd.to_numeric(df[value_col_actual], errors="coerce")

    series = df[value_col_actual].rename("value")

    info = _analyze(series)
    return series, info


def _analyze(series: pd.Series) -> SeriesInfo:
    """Seriden otomatik bilgi çıkar."""
    n_total   = len(series)
    n_missing = int(series.isna().sum())
    missing_pct = round(n_missing / n_total * 100, 2) if n_total else 0.0

    # Frekans tespiti
    freq = None
    freq_seconds = None
    try:
        inferred = pd.infer_freq(series.index)
        if inferred:
            freq = inferred
            # saniyeye çevir
            td = pd.tseries.frequencies.to_offset(inferred)
            if td:
                freq_seconds = td.nanos / 1e9
    except Exception:
        pass

    if freq is None:
        # Manuel tahmin: en yaygın zaman farkı
        diffs = series.index.to_series().diff().dropna()
        if len(diffs):
            most_common = diffs.mode()[0]
            freq_seconds = most_common.total_seconds()

    # Boşluk grupları
    is_nan = series.isna()
    gap_groups = int((is_nan & ~is_nan.shift(1, fill_value=False)).sum())

    # Mevsimsellik tahmini — frekansa bakarak
    hint = "unknown"
    if freq_seconds:
        pts_per_day  = 86400 / freq_seconds
        pts_per_week = pts_per_day * 7
        if pts_per_day >= 1:
            hint = "daily" if n_total >= pts_per_day * 3 else "unknown"
        if pts_per_week >= 1 and n_total >= pts_per_week * 2:
            hint = "weekly"
        if pts_per_day <= 1 and n_total >= 14:
            hint = "weekly"

    valid = series.dropna()
    return SeriesInfo(
        n_total=n_total,
        n_missing=n_missing,
        missing_pct=missing_pct,
        freq=freq,
        freq_seconds=freq_seconds,
        start=series.index[0],
        end=series.index[-1],
        mean=float(valid.mean()) if len(valid) else 0.0,
        std=float(valid.std())  if len(valid) else 0.0,
        min_val=float(valid.min()) if len(valid) else 0.0,
        max_val=float(valid.max()) if len(valid) else 0.0,
        gap_groups=gap_groups,
        seasonality_hint=hint,
    )