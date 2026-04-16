"""
selector.py — İstatistiksel testlerle akıllı yöntem seçici.

Seri üzerine şu testleri uygular:
    1. ADF (Augmented Dickey-Fuller) → durağanlık
    2. KPSS                          → durağanlık (ADF'yi teyit eder)
    3. ACF/PACF                      → otokorelasyon varlığı
    4. Mevsimsellik (STL + periyodogram) → mevsimsel güç
    5. Gürültü düzeyi (CV)           → sinyal/gürültü oranı
    6. Trend gücü                    → Mann-Kendall eğilimi

Test sonuçlarına göre yöntem gruplarını belirler:

    Düşük gürültü + güçlü otokorelasyon   → interpolasyon öne
    Mevsimsellik güçlüyse                 → seasonal + profil yöntemleri
    Yüksek gürültü                        → rolling_mean öne
    Durağan değil (trend var)             → ffill / lineer önce
    Her şey belirsizse                    → tüm yöntemler

Kullanım
--------
from gap_filler.selector import select_methods, profile_series

profile = profile_series(series)
methods = select_methods(profile)
print(profile)   # test sonuçlarını gösterir
"""

from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass, field

# İsteğe bağlı bağımlılıklar — yoksa graceful degrade
try:
    from statsmodels.tsa.stattools import adfuller, kpss, acf
    from statsmodels.tsa.seasonal import STL
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

try:
    from scipy.signal import periodogram
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


# ── Yöntem grupları ───────────────────────────────────────────────────────────
# Her grubun içindeki sıralama önecelik sırasıdır.

METHOD_GROUPS: dict[str, list[str]] = {
    "interpolation": ["linear", "spline", "polynomial"],
    "seasonal":      ["seasonal", "hourly_profile", "weekly_profile"],
    "smoothing":     ["rolling_mean"],
    "simple":        ["ffill", "bfill", "mean", "median"],
}

# Tüm yöntemler (fallback)
ALL_METHODS: list[str] = [
    "ffill", "bfill", "linear", "spline",
    "rolling_mean", "seasonal", "hourly_profile",
]


@dataclass
class SeriesProfile:
    """Bir serinin istatistiksel profili."""

    # Durağanlık
    is_stationary:    bool | None = None   # ADF + KPSS uyumlu mu
    adf_pvalue:       float | None = None
    kpss_pvalue:      float | None = None
    has_trend:        bool | None = None   # Mann-Kendall

    # Otokorelasyon
    has_autocorr:     bool | None = None
    autocorr_lag1:    float | None = None  # ilk gecikme otokorelasyonu

    # Mevsimsellik
    has_seasonality:  bool | None = None
    seasonal_strength: float | None = None  # 0–1 arası
    dominant_period:  int | None = None     # nokta cinsinden

    # Gürültü
    cv:               float | None = None   # Coefficient of Variation
    noise_level:      str | None = None     # 'low' | 'medium' | 'high'

    # Meta
    n_points:         int = 0
    freq_seconds:     float | None = None
    warnings:         list[str] = field(default_factory=list)

    def __str__(self) -> str:
        def fmt(v):
            if v is None: return "?"
            if isinstance(v, bool): return "Evet" if v else "Hayır"
            if isinstance(v, float): return f"{v:.4f}"
            return str(v)

        lines = [
            "  ── Seri Profili ─────────────────────────────────",
            f"  Durağan (ADF+KPSS)  : {fmt(self.is_stationary)}"
            + (f"  (ADF p={fmt(self.adf_pvalue)}, KPSS p={fmt(self.kpss_pvalue)})"
               if self.adf_pvalue is not None else ""),
            f"  Trend var            : {fmt(self.has_trend)}",
            f"  Otokorelasyon        : {fmt(self.has_autocorr)}"
            + (f"  (lag-1 r={fmt(self.autocorr_lag1)})" if self.autocorr_lag1 else ""),
            f"  Mevsimsellik         : {fmt(self.has_seasonality)}"
            + (f"  (güç={fmt(self.seasonal_strength)}, periyot={fmt(self.dominant_period)} nokta)"
               if self.seasonal_strength else ""),
            f"  Gürültü düzeyi       : {fmt(self.noise_level)}"
            + (f"  (CV={fmt(self.cv)})" if self.cv else ""),
            "  ─────────────────────────────────────────────────",
        ]
        if self.warnings:
            lines += [f"  ! {w}" for w in self.warnings]
        return "\n".join(lines)


def profile_series(
    series: pd.Series,
    significance: float = 0.05,
    acf_lags: int = 40,
    min_points: int = 50,
) -> SeriesProfile:
    """
    Seriyi analiz eder, SeriesProfile döner.

    Parameters
    ----------
    series       : analiz edilecek seri (NaN içerebilir; temizlenerek kullanılır)
    significance : test anlamlılık eşiği
    acf_lags     : ACF için maksimum gecikme sayısı
    min_points   : yeterli veri olmadığında uyarı verilir
    """
    prof = SeriesProfile()
    clean = series.dropna()
    prof.n_points = len(clean)

    if len(clean) < min_points:
        prof.warnings.append(
            f"Çok az nokta ({len(clean)}): bazı testler atlandı."
        )

    # Frekans tahmini
    try:
        freq = pd.infer_freq(series.index)
        if freq:
            offset = pd.tseries.frequencies.to_offset(freq)
            if offset:
                prof.freq_seconds = offset.nanos / 1e9
    except Exception:
        pass

    if not HAS_STATSMODELS:
        prof.warnings.append("statsmodels yüklü değil; ADF/KPSS/ACF testleri atlandı.")
        _fill_noise_level(prof, clean)
        return prof

    # ── 1. ADF testi (H0: birim kök var → durağan değil) ─────────────────
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_result = adfuller(clean.values, autolag="AIC")
        prof.adf_pvalue = float(adf_result[1])
        adf_stationary = prof.adf_pvalue < significance   # H0 reddedildi → durağan
    except Exception as e:
        prof.warnings.append(f"ADF hatası: {e}")
        adf_stationary = None

    # ── 2. KPSS testi (H0: durağan) ──────────────────────────────────────
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_result = kpss(clean.values, regression="c", nlags="auto")
        prof.kpss_pvalue = float(kpss_result[1])
        kpss_stationary = prof.kpss_pvalue >= significance  # H0 reddedilemedi → durağan
    except Exception as e:
        prof.warnings.append(f"KPSS hatası: {e}")
        kpss_stationary = None

    # ADF + KPSS uyumu
    if adf_stationary is not None and kpss_stationary is not None:
        prof.is_stationary = adf_stationary and kpss_stationary
    elif adf_stationary is not None:
        prof.is_stationary = adf_stationary
    else:
        prof.is_stationary = kpss_stationary

    # ── 3. Trend testi (basit: Mann-Kendall yaklaşımı) ───────────────────
    try:
        prof.has_trend = _mann_kendall_trend(clean.values, significance)
    except Exception:
        prof.has_trend = None

    # ── 4. ACF / otokorelasyon ───────────────────────────────────────────
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            n_lags = min(acf_lags, len(clean) // 2 - 1)
            acf_vals = acf(clean.values, nlags=n_lags, fft=True)
        prof.autocorr_lag1 = float(acf_vals[1]) if len(acf_vals) > 1 else None
        # Anlamlılık eşiği: 2/√n
        acf_threshold = 2 / np.sqrt(len(clean))
        # İlk 10 gecikmenin herhangi biri anlamlıysa otokorelasyon var say
        significant_lags = np.sum(np.abs(acf_vals[1:min(11, len(acf_vals))]) > acf_threshold)
        prof.has_autocorr = bool(significant_lags >= 2)
    except Exception as e:
        prof.warnings.append(f"ACF hatası: {e}")
        prof.has_autocorr = None

    # ── 5. Mevsimsellik ───────────────────────────────────────────────────
    _detect_seasonality(prof, clean)

    # ── 6. Gürültü düzeyi ────────────────────────────────────────────────
    _fill_noise_level(prof, clean)

    return prof


def _mann_kendall_trend(values: np.ndarray, alpha: float = 0.05, max_n: int = 500) -> bool:
    """
    Basitleştirilmiş Mann-Kendall trend testi.
    Gerçek trendli serilerde işaret değişiklikleri dengesiz dağılır.

    FIX: O(n²) karmaşıklığı büyük serilerde çok yavaş.
    n > max_n ise rastgele örnekleme yapılır (seed=42, tekrarlanabilir).
    """
    n = len(values)
    if n < 10:
        return False

    # Büyük seri → örnekleme ile hızlandır
    if n > max_n:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(n, size=max_n, replace=False))
        values = values[idx]
        n = max_n

    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            diff = values[j] - values[i]
            if diff > 0:
                s += 1
            elif diff < 0:
                s -= 1
    # Varyans
    var_s = n * (n - 1) * (2 * n + 5) / 18
    if var_s == 0:
        return False
    z = (s - 1) / np.sqrt(var_s) if s > 0 else (s + 1) / np.sqrt(var_s)
    from scipy import stats as sp_stats
    p_value = 2 * (1 - sp_stats.norm.cdf(abs(z)))
    return p_value < alpha


def _detect_seasonality(prof: SeriesProfile, clean: pd.Series) -> None:
    """STL veya periyodogram ile mevsimsellik gücünü tahmin eder."""

    # Aday periyotlar: frekansa göre
    candidate_periods = _candidate_periods(prof.freq_seconds, len(clean))

    if not candidate_periods:
        prof.has_seasonality = False
        return

    best_strength = 0.0
    best_period   = None

    # STL ile mevsimsel güç (Fs = 1 - Var(remainder)/Var(seasonal + remainder))
    if HAS_STATSMODELS:
        for period in candidate_periods:
            if len(clean) < period * 2:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    stl = STL(clean, period=period, robust=True).fit()
                seasonal = stl.seasonal
                remainder = stl.resid
                var_sr = np.var(seasonal + remainder)
                if var_sr > 0:
                    fs = max(0, 1 - np.var(remainder) / var_sr)
                    if fs > best_strength:
                        best_strength = fs
                        best_period   = period
            except Exception:
                continue

    # Periyodogram ile güçlendirme (scipy)
    if HAS_SCIPY and best_strength < 0.3 and len(clean) >= 20:
        try:
            freqs, power = periodogram(clean.values)
            if len(freqs) > 1:
                peak_idx    = np.argmax(power[1:]) + 1
                peak_period = int(round(1 / freqs[peak_idx])) if freqs[peak_idx] > 0 else None
                peak_power  = power[peak_idx] / (np.sum(power[1:]) + 1e-12)
                if peak_power > 0.2 and peak_period:
                    # STL bulamadıysa periyodogram tahminini kullan
                    if best_period is None:
                        best_period  = peak_period
                        best_strength = float(peak_power)
        except Exception:
            pass

    prof.seasonal_strength = round(best_strength, 4)
    prof.dominant_period   = best_period
    prof.has_seasonality   = best_strength >= 0.2  # %20 güç eşiği


def _candidate_periods(freq_seconds: float | None, n: int) -> list[int]:
    """Frekansa göre makul mevsimsel periyot adayları üretir."""
    if freq_seconds is None:
        return [7, 24, 12]

    pts_per_day  = int(round(86400   / freq_seconds))
    pts_per_week = int(round(604800  / freq_seconds))
    pts_per_year = int(round(31536000 / freq_seconds))

    candidates = []
    if pts_per_day >= 2  and n >= pts_per_day * 2:
        candidates.append(pts_per_day)
    if pts_per_week >= 2 and n >= pts_per_week * 2:
        candidates.append(pts_per_week)
    if pts_per_year >= 2 and n >= pts_per_year * 2:
        candidates.append(pts_per_year)
    # Makul bir alt set
    return [p for p in candidates if 2 <= p <= n // 2][:3]


def _fill_noise_level(prof: SeriesProfile, clean: pd.Series) -> None:
    """CV (Coefficient of Variation) ile gürültü düzeyini belirler."""
    mean = clean.mean()
    std  = clean.std()
    if abs(mean) < 1e-9:
        prof.cv = None
        prof.noise_level = "unknown"
        return
    cv = std / abs(mean)
    prof.cv = round(float(cv), 4)
    if cv < 0.05:
        prof.noise_level = "low"
    elif cv < 0.20:
        prof.noise_level = "medium"
    else:
        prof.noise_level = "high"


# ── Yöntem seçim motoru ───────────────────────────────────────────────────────

def select_methods(
    profile: SeriesProfile,
    max_methods: int | None = None,
    include_safe_fallbacks: bool = True,
) -> list[str]:
    """
    SeriesProfile'e göre uygulanacak yöntemleri seçer.

    Karar ağacı:
        1. Yeterli veri yok              → sadece basit yöntemler
        2. Durağan + otokorelasyonlu     → interpolasyon öne
        3. Güçlü mevsimsellik            → seasonal + profil
        4. Yüksek gürültü               → rolling_mean
        5. Trend var / durağan değil     → ffill + lineer
        6. Kombinasyon                  → birden fazla grup
        7. Belirsiz                     → tüm yöntemler

    Returns
    -------
    Öncelik sıralı yöntem listesi.
    """
    selected: list[str] = []
    reasons:  list[str] = []

    n = profile.n_points

    # ── Kural 0: Veri çok az → yalnızca basit ────────────────────────────
    if n < 30:
        reasons.append("az veri → basit yöntemler")
        selected = METHOD_GROUPS["simple"].copy()
        _log_decision(selected, reasons)
        return _trim(selected, max_methods)

    # ── Kural 1: Güçlü mevsimsellik ──────────────────────────────────────
    if profile.has_seasonality:
        reasons.append(f"mevsimsellik güçlü (Fs={profile.seasonal_strength:.2f})")
        selected += METHOD_GROUPS["seasonal"]

    # ── Kural 2: Otokorelasyon yüksek + düşük gürültü → interpolasyon ────
    if profile.has_autocorr and profile.noise_level == "low":
        reasons.append("otokorelasyon var + düşük gürültü → interpolasyon")
        selected += METHOD_GROUPS["interpolation"]

    # ── Kural 3: Yüksek gürültü → rolling_mean ───────────────────────────
    if profile.noise_level == "high":
        reasons.append("yüksek gürültü → rolling_mean")
        selected += METHOD_GROUPS["smoothing"]

    # ── Kural 4: Trend var veya durağan değil → ffill + lineer ───────────
    if profile.has_trend or profile.is_stationary is False:
        reasons.append("trend/durağan değil → ffill + lineer")
        if "ffill" not in selected:
            selected.insert(0, "ffill")
        if "linear" not in selected:
            selected.append("linear")

    # ── Kural 5: Hiç kural tetiklenmedi → tüm yöntemler ──────────────────
    if not selected:
        reasons.append("belirsiz profil → tüm yöntemler")
        selected = ALL_METHODS.copy()

    # ── Güvenli fallback: ffill her zaman dahil ───────────────────────────
    if include_safe_fallbacks and "ffill" not in selected:
        selected.append("ffill")

    # Tekrarsız liste, sıra korunur
    seen = set()
    unique = []
    for m in selected:
        if m not in seen:
            seen.add(m)
            unique.append(m)

    _log_decision(unique, reasons)
    return _trim(unique, max_methods)


def _trim(methods: list[str], max_methods: int | None) -> list[str]:
    if max_methods and len(methods) > max_methods:
        return methods[:max_methods]
    return methods


def _log_decision(methods: list[str], reasons: list[str]) -> None:
    print(f"\n  ── Yöntem Seçici ─────────────────────────────────")
    for r in reasons:
        print(f"    + {r}")
    print(f"  Seçilen yöntemler: {methods}")
    print(f"  ──────────────────────────────────────────────────\n")


# ── Kullanışlı yardımcı ───────────────────────────────────────────────────────

def auto_select(
    series: pd.Series,
    significance: float = 0.05,
    max_methods: int | None = None,
    verbose: bool = True,
) -> tuple[list[str], SeriesProfile]:
    """
    Tek satırda: seriyi analiz et, yöntemleri seç.

    Returns
    -------
    (method_list, profile)
    """
    prof = profile_series(series, significance=significance)
    if verbose:
        print(prof)
    methods = select_methods(prof, max_methods=max_methods)
    return methods, prof
