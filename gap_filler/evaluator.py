"""
evaluator.py — Backtesting ve hata metrikleri.

Backtesting mantığı:
    1. Tam (eksik olmayan) seriden rastgele veya belirli boşluklar aç.
    2. Her yöntemi uygula.
    3. Gerçek değerlerle karşılaştır → MAE, RMSE, MAPE.
    4. Sonuçları DataFrame olarak döner.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
import warnings


@dataclass
class EvalResult:
    method: str
    mae: float
    rmse: float
    mape: float       # sıfır gerçek değerlerde NaN olabilir
    n_gaps: int       # değerlendirilen nokta sayısı

    def __str__(self):
        return (
            f"{self.method:<22}  "
            f"MAE={self.mae:>9.4f}  "
            f"RMSE={self.rmse:>9.4f}  "
            f"MAPE={self.mape:>7.2f}%  "
            f"n={self.n_gaps}"
        )


def evaluate(
    original: pd.Series,
    filled: pd.Series,
    gap_indices: pd.Index,
    method_name: str = "",
) -> EvalResult:
    """
    Tek bir yöntemin hatasını hesaplar.

    Parameters
    ----------
    original    : gerçek değerler (boşluk kapatılmış)
    filled      : yöntemin tahmini
    gap_indices : karşılaştırılacak indeksler
    """
    tv = original.loc[gap_indices].values.astype(float)
    pv = filled.loc[gap_indices].values.astype(float)

    mask = ~np.isnan(tv) & ~np.isnan(pv)
    tv, pv = tv[mask], pv[mask]

    if len(tv) == 0:
        return EvalResult(method=method_name, mae=np.nan, rmse=np.nan, mape=np.nan, n_gaps=0)

    mae  = float(np.mean(np.abs(tv - pv)))
    rmse = float(np.sqrt(np.mean((tv - pv) ** 2)))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nonzero = tv != 0
        mape = float(np.mean(np.abs((tv[nonzero] - pv[nonzero]) / tv[nonzero])) * 100) if nonzero.any() else np.nan

    return EvalResult(method=method_name, mae=mae, rmse=rmse, mape=mape, n_gaps=int(mask.sum()))


def backtest(
    series: pd.Series,
    fillers: list,
    gap_defs: list[tuple[int, int]] | None = None,
    n_trials: int = 10,
    gap_size: int = 24,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Backtesting: yapay boşluklar açar, her yöntemi çalıştırır, sonuçları karşılaştırır.

    Parameters
    ----------
    series    : tam seri (NaN içermemeli)
    fillers   : BaseFiller listesi
    gap_defs  : belirli boşluklar [(start_idx, end_idx), …] — None ise rastgele
    n_trials  : rastgele deney sayısı (gap_defs=None ise)
    gap_size  : rastgele boşluk boyutu
    seed      : tekrarlanabilirlik

    Returns
    -------
    pd.DataFrame — her satır bir (yöntem × gap) kombinasyonu
    """
    from .detector import inject_gaps

    rng = np.random.default_rng(seed)

    if gap_defs is None:
        # Rastgele n_trials boşluk
        max_start = len(series) - gap_size - 1
        starts = rng.integers(1, max_start, size=n_trials)
        gap_defs = [(int(s), int(s) + gap_size - 1) for s in starts]

    rows = []
    for trial_i, gd in enumerate(gap_defs):
        masked, indices = inject_gaps(series, [gd])
        gap_idx = indices["gap_0"]

        for filler in fillers:
            try:
                filled = filler.fill(masked)
                res = evaluate(series, filled, gap_idx, method_name=filler.name)
                rows.append({
                    "trial": trial_i,
                    "gap_start": series.index[gd[0]],
                    "gap_size": gd[1] - gd[0] + 1,
                    "method": filler.name,
                    "mae": res.mae,
                    "rmse": res.rmse,
                    "mape": res.mape,
                })
            except Exception as e:
                rows.append({
                    "trial": trial_i,
                    "gap_start": series.index[gd[0]],
                    "gap_size": gd[1] - gd[0] + 1,
                    "method": filler.name,
                    "mae": np.nan, "rmse": np.nan, "mape": np.nan,
                    "error": str(e),
                })

    return pd.DataFrame(rows)


def print_results(results: list[EvalResult]) -> None:
    print(f"\n{'Yöntem':<22}  {'MAE':>10}  {'RMSE':>10}  {'MAPE':>8}  {'n':>5}")
    print("─" * 65)
    for r in sorted(results, key=lambda x: x.mae if not np.isnan(x.mae) else 1e9):
        print(" ", r)