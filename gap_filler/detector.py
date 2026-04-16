"""
detector.py — Boşlukları tespit et ve grupla.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass


@dataclass
class Gap:
    """Tek bir boşluk bloğu."""
    start: pd.Timestamp
    end: pd.Timestamp
    n_points: int
    duration_seconds: float

    @property
    def size_label(self) -> str:
        s = self.duration_seconds
        if s < 3600:
            return f"{self.n_points} nokta ({s/60:.0f} dk)"
        elif s < 86400:
            return f"{self.n_points} nokta ({s/3600:.1f} saat)"
        else:
            return f"{self.n_points} nokta ({s/86400:.1f} gün)"

    def __repr__(self):
        return f"Gap({self.start}  →  {self.end}  |  {self.size_label})"


def find_gaps(series: pd.Series) -> list[Gap]:
    """
    Serideki tüm NaN bloklarını Gap listesi olarak döner.
    Seri frekansı düzenli varsayılır (asfreq yapılmışsa kesin, yoksa yaklaşık).
    """
    if series.isna().sum() == 0:
        return []

    gaps = []
    is_nan = series.isna()
    starts = series.index[is_nan & ~is_nan.shift(1, fill_value=False)]
    ends   = series.index[is_nan & ~is_nan.shift(-1, fill_value=False)]

    for s, e in zip(starts, ends):
        block = series.loc[s:e]
        n = int(block.isna().sum())
        dur = (e - s).total_seconds()
        gaps.append(Gap(start=s, end=e, n_points=n, duration_seconds=dur))

    return gaps


def inject_gaps(
    series: pd.Series,
    gap_defs: list[tuple[int, int]],
) -> tuple[pd.Series, dict[str, pd.Index]]:
    """
    Test amaçlı yapay boşluk açar.

    Parameters
    ----------
    series   : orijinal tam seri
    gap_defs : [(start_idx, end_idx), …] — iloc tabanlı

    Returns
    -------
    masked   : boşluk açılmış kopya
    indices  : {'gap_0': idx, 'gap_1': idx, …}
    """
    masked  = series.copy()
    indices = {}
    for i, (s, e) in enumerate(gap_defs):
        idx = series.index[s : e + 1]
        masked.loc[idx] = np.nan
        indices[f"gap_{i}"] = idx
    return masked, indices


def summary(gaps: list[Gap]) -> None:
    """Boşluk listesini yazdırır."""
    if not gaps:
        print("  Boşluk bulunamadı.")
        return
    print(f"  Toplam {len(gaps)} boşluk bloğu:")
    for i, g in enumerate(gaps):
        print(f"    [{i}] {g}")