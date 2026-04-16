"""
pipeline.py — Tüm adımları birleştiren tek giriş noktası.

methods=None verilirse selector otomatik olarak devreye girer.
methods="all" verilirse tüm yöntemler çalıştırılır.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path

from .io import load, SeriesInfo
from .detector import find_gaps, inject_gaps, Gap
from . import methods as _methods
from .evaluator import evaluate as _evaluate_fn, EvalResult, backtest
from . import visualizer as _viz


@dataclass
class PipelineResult:
    series_info:      SeriesInfo
    gaps:             list[Gap]
    original:         pd.Series
    masked:           pd.Series
    filled:           dict[str, pd.Series]
    scores:           pd.DataFrame | None = None
    selected_methods: list[str] = field(default_factory=list)


def run(
    csv_path: str | Path,
    methods: list[str] | str | None = None,
    date_col: str = "date",
    value_col: str = "value",
    sep: str = ",",
    run_backtest: bool = False,       # FIX: 'evaluate' → 'run_backtest' (isim çakışması)
    gap_defs: list[tuple[int, int]] | None = None,
    plot: bool = False,
    save_dir: str | Path | None = None,
    verbose: bool = True,
    auto_select: bool = True,
    max_methods: int | None = None,
) -> PipelineResult:
    """
    CSV oku → boşlukları bul → yöntemleri uygula → (opsiyonel) backtesting yap.

    Parameters
    ----------
    csv_path     : giriş CSV dosyası
    methods      : yöntem isimleri listesi | "all" | None (otomatik seçim)
    date_col     : tarih kolonu
    value_col    : değer kolonu
    sep          : CSV ayracı
    run_backtest : True ise backtesting yap (seri tamamen dolu olmalı)
    gap_defs     : backtesting için belirli boşluklar; None → rastgele
    plot         : grafik göster
    save_dir     : grafikleri kaydet
    verbose      : bilgi mesajları
    auto_select  : methods=None ise selector'ı kullan
    max_methods  : selector'ın seçebileceği maksimum yöntem sayısı
    """
    # ── 1. Yükle ──────────────────────────────────────────────────────────
    series, info = load(csv_path, date_col=date_col, value_col=value_col, sep=sep)

    if verbose:
        print(f"\n{'='*50}")
        print(f"  Dosya : {Path(csv_path).name}")
        print(info)
        print(f"{'='*50}")

    # ── 2. Boşlukları tespit et ───────────────────────────────────────────
    gaps = find_gaps(series)

    if verbose:
        if gaps:
            print(f"\n  {len(gaps)} boşluk bloğu tespit edildi:")
            for g in gaps:
                print(f"    {g}")
        else:
            print("\n  Boşluk bulunamadı.")

    # ── 3. Yöntem listesi ─────────────────────────────────────────────────
    selected_methods: list[str] = []

    if methods == "all":
        selected_methods = _methods.list_all()

    elif methods is None and auto_select:
        try:
            from .selector import auto_select as _auto_select
            selected_methods, _ = _auto_select(
                series, max_methods=max_methods, verbose=verbose,
            )
        except Exception as e:
            if verbose:
                print(f"  UYARI: Selector hatası ({e}) → tüm yöntemler çalıştırılıyor.")
            selected_methods = _methods.list_all()

    elif methods is None:
        selected_methods = _methods.list_all()

    else:
        selected_methods = list(methods)

    fillers = []
    for m in selected_methods:
        try:
            fillers.append(_methods.get(m))
        except KeyError as e:
            if verbose:
                print(f"  UYARI: {e} — atlandı.")

    if not fillers:
        raise ValueError("Geçerli yöntem bulunamadı.")

    # ── 4. Doldur ─────────────────────────────────────────────────────────
    filled: dict[str, pd.Series] = {}
    for filler in fillers:
        try:
            result_series = filler.fill(series)
            if result_series.isna().sum() > 0:
                result_series = result_series.ffill().bfill()
            filled[filler.name] = result_series
        except Exception as e:
            if verbose:
                print(f"  HATA [{filler.name}]: {e}")

    if verbose:
        print(f"\n  Uygulanan yöntemler: {list(filled.keys())}")

    # ── 5. Backtesting (opsiyonel) ────────────────────────────────────────
    scores = None
    if run_backtest and info.n_missing == 0:
        if verbose:
            print("\n  Backtesting yapılıyor...")
        scores = backtest(series=series, fillers=fillers, gap_defs=gap_defs, seed=42)
        if verbose:
            summary = (
                scores.groupby("method")[["mae", "rmse"]]
                .mean().sort_values("mae").round(4)
            )
            print(summary.to_string())
    elif run_backtest and info.n_missing > 0:
        if verbose:
            print("\n  UYARI: Orijinal seri eksik değer içeriyor; backtesting atlandı.")

    # ── 6. Grafik ─────────────────────────────────────────────────────────
    if plot and gaps:
        # Backtest varsa en iyi yöntemi her boşluk için öner
        suggested: dict[int, str] | None = None
        if scores is not None:
            best_method = (
                scores.groupby("method")["mae"].mean().idxmin()
                if len(scores) else None
            )
            if best_method:
                suggested = {i: best_method for i in range(len(gaps))}

        _viz.plot_gaps_gallery(
            original=series, masked=series,
            results=filled, gaps=gaps,
            suggested=suggested,
            save_dir=save_dir,
            csv_path=csv_path,       # kayıt için kaynak yolu
        )

    if plot and scores is not None:
        summary_df = scores.groupby("method")["mae"].mean().reset_index()
        save_path = Path(save_dir) / "mae_bars.png" if save_dir else None
        _viz.plot_mae_bars(summary_df, save_path=save_path)

    return PipelineResult(
        series_info=info, gaps=gaps,
        original=series, masked=series,
        filled=filled, scores=scores,
        selected_methods=list(filled.keys()),
    )
