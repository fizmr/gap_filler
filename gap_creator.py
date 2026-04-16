"""
gap_creator.py — Gerçekçi boşluk üretici.

Üç eksik veri mekanizması:
  MCAR — Tamamen rastgele (Completely At Random)
          Boşluklar verinin değeriyle veya zamanıyla ilgisiz.
          Örnek: ani sensör arızası, iletişim kesintisi.

  MAR  — Gözlemlenebilir değişkene bağlı (At Random / Conditional)
          Boşluklar başka bir gözlemlenebilir özelliğe bağlı:
          belirli saat/gün dilimlerinde, değer eşiğinin altında/üstünde.
          Örnek: gece vardiyasında bakım, düşük trafik döneminde sistem güncelleme.

  MNAR — Değerin kendisine bağlı (Not At Random)
          Kayıp değerlerin büyüklüğü, kaybolma ihtimalini etkiler.
          Örnek: sensör taşması → yüksek değerler kaybolur,
                 ölçüm altı sınırı → düşük değerler raporlanmaz.

Boyut × Mekanizma kombinasyonu:
  python gap_creator.py veri.csv --mechanism mnar --types mid long
  python gap_creator.py veri.csv --mechanism mar --mar-condition high_value --types short mid
  python gap_creator.py veri.csv --mechanism all --count 2
"""

import argparse
import sys
import json
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd
import numpy as np


# ── Varsayılan ayarlar ────────────────────────────────────────────────────────
DEFAULT_CSV       = "art_increase_spike_density.csv"
DEFAULT_DATE_COL  = "timestamp"
DEFAULT_VALUE_COL = "value"
DEFAULT_SEP       = ","
DEFAULT_SEED      = 42

# ── Boyut profilleri (nokta cinsinden) ───────────────────────────────────────
GAP_PROFILES = {
    "short": (2,   6,   "Kısa  — anlık arıza"),
    "mid":   (12,  48,  "Orta  — saatlik/günlük kesinti"),
    "long":  (96,  336, "Uzun  — günler süren kesinti"),
}

Mechanism = Literal["mcar", "mar", "mnar", "all"]
GapType   = Literal["short", "mid", "long", "custom"]


@dataclass
class GapSpec:
    gap_type:    str
    mechanism:   str        # 'mcar' | 'mar' | 'mnar' | 'custom'
    start_iloc:  int
    end_iloc:    int
    n_points:    int
    trigger:     str = ""   # neden açıldığını açıklar (MAR/MNAR için)

    @property
    def as_tuple(self) -> tuple[int, int]:
        return (self.start_iloc, self.end_iloc)

    def __repr__(self):
        trig = f"  trigger={self.trigger!r}" if self.trigger else ""
        return (
            f"GapSpec(type={self.gap_type!r}, mech={self.mechanism!r}, "
            f"iloc=[{self.start_iloc}:{self.end_iloc}], n={self.n_points}{trig})"
        )


@dataclass
class GapCreatorResult:
    original:      pd.Series
    masked:        pd.Series
    gap_specs:     list[GapSpec]
    gap_index_map: dict[str, pd.Index]
    stats:         dict = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"  Toplam boşluk  : {len(self.gap_specs)}",
            f"  Silinen nokta  : {self.masked.isna().sum()}  "
            f"({self.masked.isna().mean()*100:.1f}%)",
        ]
        for i, gs in enumerate(self.gap_specs):
            idx = self.gap_index_map[f"gap_{i}"]
            s_ts = idx[0]  if len(idx) else "?"
            e_ts = idx[-1] if len(idx) else "?"
            trig = f"  [{gs.trigger}]" if gs.trigger else ""
            lines.append(
                f"    gap_{i}  [{gs.gap_type:>6}|{gs.mechanism:>4}]  "
                f"{s_ts}  →  {e_ts}  ({gs.n_points} nokta){trig}"
            )
        return "\n".join(lines)

    def to_json(self) -> str:
        records = []
        for i, gs in enumerate(self.gap_specs):
            idx = self.gap_index_map[f"gap_{i}"]
            records.append({
                "gap_id":     i,
                "gap_type":   gs.gap_type,
                "mechanism":  gs.mechanism,
                "start_iloc": gs.start_iloc,
                "end_iloc":   gs.end_iloc,
                "n_points":   gs.n_points,
                "trigger":    gs.trigger,
                "start_ts":   str(idx[0])  if len(idx) else None,
                "end_ts":     str(idx[-1]) if len(idx) else None,
            })
        return json.dumps(records, ensure_ascii=False, indent=2)


# ── Ana fonksiyon ─────────────────────────────────────────────────────────────

def create_gaps(
    series: pd.Series,
    mechanism: Mechanism = "mcar",
    types: list[str] | None = None,
    count_per_type: int = 1,
    custom_gaps: list[tuple[int, int]] | None = None,
    # Boyut override
    short_size: tuple[int, int] | None = None,
    mid_size:   tuple[int, int] | None = None,
    long_size:  tuple[int, int] | None = None,
    # MAR parametreleri
    mar_condition: str = "high_value",   # 'high_value' | 'low_value' | 'night' | 'weekend'
    mar_threshold_pct: float = 75.0,     # yüzdelik dilim eşiği (high/low için)
    mar_hours: tuple[int, int] = (0, 6), # gece saatleri (night için)
    # MNAR parametreleri
    mnar_tail: str = "upper",            # 'upper' | 'lower' — hangi uç kaybolur
    mnar_threshold_pct: float = 80.0,    # kaybolma eşiği (yüzdelik)
    mnar_noise: float = 0.05,            # eşik etrafında ±%5 gürültü
    # Genel
    seed: int = DEFAULT_SEED,
    min_gap_between: int = 10,
    verbose: bool = True,
) -> GapCreatorResult:
    """
    Verilen seriye gerçekçi boşluklar açar.

    Parameters
    ----------
    series          : tam (NaN içermeyen) seri
    mechanism       : 'mcar' | 'mar' | 'mnar' | 'all'
                      'all' → her tip için ayrı mekanizma atar:
                              short=mcar, mid=mar, long=mnar
    types           : ['short', 'mid', 'long'] — None → hepsi
    count_per_type  : her türden kaç boşluk
    mar_condition   : MAR tetikleyicisi
                      'high_value'  → üst yüzdelik dilimde değerler kaybolur
                      'low_value'   → alt yüzdelik dilimde değerler kaybolur
                      'night'       → gece saatlerinde boşluk açılır
                      'weekend'     → hafta sonu boşluk açılır
    mar_threshold_pct: high/low_value için eşik yüzdeliği
    mar_hours       : night koşulu için (başlangıç_saati, bitiş_saati)
    mnar_tail       : 'upper' → yüksek değerler kaybolur (sensör taşması)
                      'lower' → düşük değerler kaybolur (ölçüm altı)
    mnar_threshold_pct: MNAR eşik yüzdeliği
    mnar_noise      : eşik etrafında ±gürültü oranı (deterministik değil)
    """
    rng = np.random.default_rng(seed)
    n   = len(series)

    if types is None:
        types = list(GAP_PROFILES.keys())

    # Boyut aralıklarını belirle
    size_map = {"short": short_size, "mid": mid_size, "long": long_size}
    profiles = {}
    for t, (lo, hi, desc) in GAP_PROFILES.items():
        ov = size_map.get(t)
        profiles[t] = (ov[0], ov[1], desc) if ov else (lo, hi, desc)

    # 'all' mekanizması → her boşluk tipine farklı mekanizma ata
    mech_map: dict[str, str] = {}
    if mechanism == "all":
        mech_map = {"short": "mcar", "mid": "mar", "long": "mnar", "custom": "custom"}
    else:
        mech_map = {t: mechanism for t in types}
        mech_map["custom"] = "custom"

    # Koşullu indeks setleri (MAR/MNAR için)
    mar_eligible  = _get_mar_eligible(series, mar_condition, mar_threshold_pct, mar_hours)
    mnar_eligible = _get_mnar_eligible(series, mnar_tail, mnar_threshold_pct, mnar_noise, rng)

    gap_specs: list[GapSpec] = []
    occupied:  set[int]      = set()

    # ── Tip bazlı boşluklar ───────────────────────────────────────────────
    for gap_type in types:
        lo, hi, _ = profiles[gap_type]
        mech      = mech_map.get(gap_type, mechanism)

        for _ in range(count_per_type):
            size = int(rng.integers(lo, hi + 1))

            if mech == "mcar":
                start, trigger = _pick_mcar(rng, n, size, occupied, min_gap_between)

            elif mech == "mar":
                start, trigger = _pick_mar(
                    rng, n, size, occupied, min_gap_between,
                    mar_eligible, mar_condition,
                )

            elif mech == "mnar":
                start, trigger = _pick_mnar(
                    rng, n, size, occupied, min_gap_between,
                    mnar_eligible, mnar_tail,
                )
            else:
                start, trigger = _pick_mcar(rng, n, size, occupied, min_gap_between)

            if start is None:
                if verbose:
                    print(f"  UYARI: '{gap_type}/{mech}' için yer bulunamadı — atlandı.")
                continue

            end = start + size - 1
            _mark_occupied(occupied, start, end, min_gap_between)
            gap_specs.append(GapSpec(
                gap_type=gap_type, mechanism=mech,
                start_iloc=start, end_iloc=end,
                n_points=size, trigger=trigger,
            ))

    # ── Özel boşluklar ───────────────────────────────────────────────────
    if custom_gaps:
        for start_iloc, length in custom_gaps:
            end_iloc = start_iloc + length - 1
            if end_iloc >= n:
                if verbose:
                    print(f"  UYARI: Özel boşluk [{start_iloc}:{end_iloc}] seri dışına taşıyor.")
                continue
            gap_specs.append(GapSpec(
                gap_type="custom", mechanism="custom",
                start_iloc=start_iloc, end_iloc=end_iloc,
                n_points=length, trigger="manuel",
            ))

    if not gap_specs:
        raise ValueError("Hiç boşluk oluşturulamadı.")

    gap_specs.sort(key=lambda g: g.start_iloc)

    # ── Seriyi maskele ───────────────────────────────────────────────────
    masked        = series.copy()
    gap_index_map: dict[str, pd.Index] = {}

    for i, gs in enumerate(gap_specs):
        idx = series.index[gs.start_iloc : gs.end_iloc + 1]
        masked.loc[idx] = np.nan
        gap_index_map[f"gap_{i}"] = idx

    result = GapCreatorResult(
        original=series, masked=masked,
        gap_specs=gap_specs, gap_index_map=gap_index_map,
        stats={
            "n_total":     n,
            "n_gaps":      len(gap_specs),
            "n_missing":   int(masked.isna().sum()),
            "missing_pct": round(masked.isna().mean() * 100, 2),
            "mechanism":   mechanism,
        },
    )

    if verbose:
        print(f"\n{'='*58}")
        print("  Gap Creator — boşluk raporu")
        print(f"  Mekanizma: {mechanism.upper()}")
        print(result.summary())
        print(f"{'='*58}\n")

    return result


# ── Mekanizma yardımcıları ────────────────────────────────────────────────────

def _get_mar_eligible(
    series: pd.Series,
    condition: str,
    threshold_pct: float,
    hours: tuple[int, int],
) -> set[int]:
    """MAR koşulunu sağlayan iloc pozisyonlarını döner."""
    eligible = set()

    if condition == "high_value":
        thresh = series.quantile(threshold_pct / 100)
        for i, v in enumerate(series):
            if pd.notna(v) and v >= thresh:
                eligible.add(i)

    elif condition == "low_value":
        thresh = series.quantile(1 - threshold_pct / 100)
        for i, v in enumerate(series):
            if pd.notna(v) and v <= thresh:
                eligible.add(i)

    elif condition == "night":
        h_start, h_end = hours
        for i, ts in enumerate(series.index):
            h = ts.hour
            if h_start <= h_end:
                if h_start <= h < h_end:
                    eligible.add(i)
            else:  # gece yarısını geçen aralık, örn: 22-06
                if h >= h_start or h < h_end:
                    eligible.add(i)

    elif condition == "weekend":
        for i, ts in enumerate(series.index):
            if ts.dayofweek >= 5:  # 5=Cmt, 6=Paz
                eligible.add(i)

    return eligible


def _get_mnar_eligible(
    series: pd.Series,
    tail: str,
    threshold_pct: float,
    noise: float,
    rng: np.random.Generator,
) -> set[int]:
    """
    MNAR — değerin kendisi kaybolma ihtimalini belirler.
    Eşiğin ötesindeki noktalar stokastik olarak seçilir:
    ne kadar ötedeyse kaybolma ihtimali o kadar yüksek.
    """
    eligible = set()
    vals = series.dropna()

    if tail == "upper":
        thresh = vals.quantile(threshold_pct / 100)
        for i, v in enumerate(series):
            if pd.notna(v) and v >= thresh:
                # Eşikten uzaklık → olasılık artışı
                prob = min(1.0, (v - thresh) / (vals.max() - thresh + 1e-9))
                prob = prob * (1 + noise * rng.standard_normal())
                if rng.random() < max(0.3, prob):   # minimum %30 temel olasılık
                    eligible.add(i)

    elif tail == "lower":
        thresh = vals.quantile(1 - threshold_pct / 100)
        for i, v in enumerate(series):
            if pd.notna(v) and v <= thresh:
                prob = min(1.0, (thresh - v) / (thresh - vals.min() + 1e-9))
                prob = prob * (1 + noise * rng.standard_normal())
                if rng.random() < max(0.3, prob):
                    eligible.add(i)

    return eligible


def _pick_mcar(
    rng, n, size, occupied, margin, max_tries=500
) -> tuple[int | None, str]:
    """MCAR: tamamen rastgele pozisyon."""
    for _ in range(max_tries):
        start = int(rng.integers(margin, n - size - margin))
        if _is_free(start, start + size - 1, occupied, margin):
            return start, ""
    return None, ""


def _pick_mar(
    rng, n, size, occupied, margin,
    eligible: set[int], condition: str,
    max_tries: int = 500,
) -> tuple[int | None, str]:
    """
    MAR: boşluğun başlangıcı 'eligible' kümesinden seçilir.
    Eligible yeterliyse önce oradan dener, değilse MCAR'a döner.
    """
    eligible_list = sorted(eligible)
    rng.shuffle(eligible_list)  # type: ignore

    for start in eligible_list[:max_tries]:
        end = start + size - 1
        if end >= n - margin:
            continue
        if _is_free(start, end, occupied, margin):
            return start, condition

    # Fallback: MCAR
    start, _ = _pick_mcar(rng, n, size, occupied, margin)
    return start, f"mcar_fallback (eligible={len(eligible)})"


def _pick_mnar(
    rng, n, size, occupied, margin,
    eligible: set[int], tail: str,
    max_tries: int = 500,
) -> tuple[int | None, str]:
    """
    MNAR: boşluk değerin yüksek/düşük olduğu bir bölgede açılır.
    Eligible bulunamazsa MCAR'a döner.
    """
    eligible_list = sorted(eligible)
    rng.shuffle(eligible_list)  # type: ignore

    for start in eligible_list[:max_tries]:
        end = start + size - 1
        if end >= n - margin:
            continue
        if _is_free(start, end, occupied, margin):
            return start, f"{tail}_tail"

    start, _ = _pick_mcar(rng, n, size, occupied, margin)
    return start, f"mcar_fallback (mnar eligible={len(eligible)})"


def _is_free(start: int, end: int, occupied: set[int], margin: int) -> bool:
    return not any(abs(start - o) < margin or abs(end - o) < margin for o in occupied)


def _mark_occupied(occupied: set[int], start: int, end: int, margin: int) -> None:
    for i in range(max(0, start - margin), end + margin + 1):
        occupied.add(i)


# ── CSV okuma ─────────────────────────────────────────────────────────────────

def _load_series(path: Path, date_col: str, value_col: str, sep: str) -> pd.Series:
    df = pd.read_csv(path, sep=sep, low_memory=False)
    col_map = {c.strip().lower(): c for c in df.columns}
    dc = col_map.get(date_col.lower(), date_col)
    vc = col_map.get(value_col.lower(), value_col)
    if dc not in df.columns:
        raise KeyError(f"'{date_col}' kolonu bulunamadı. Mevcut: {list(df.columns)}")
    if vc not in df.columns:
        raise KeyError(f"'{value_col}' kolonu bulunamadı. Mevcut: {list(df.columns)}")
    df[dc] = pd.to_datetime(df[dc])
    df = df.sort_values(dc).drop_duplicates(dc).set_index(dc)
    if df[vc].dtype == object:
        df[vc] = df[vc].astype(str).str.replace(",", ".", regex=False)
    df[vc] = pd.to_numeric(df[vc], errors="coerce")
    return df[vc].rename("value")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Gap Creator — Gerçekçi boşluk üretici (MCAR/MAR/MNAR)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Örnekler:
  # Temel kullanım — MCAR, tüm boyutlar
  python gap_creator.py veri.csv

  # MNAR — yüksek değerlerde boşluk (sensör taşması)
  python gap_creator.py veri.csv --mechanism mnar --mnar-tail upper

  # MAR — gece saatlerinde boşluk (bakım)
  python gap_creator.py veri.csv --mechanism mar --mar-condition night --mar-hours 0 6

  # MAR — hafta sonu boşluğu
  python gap_creator.py veri.csv --mechanism mar --mar-condition weekend

  # Kombinasyon — short=mcar, mid=mar, long=mnar
  python gap_creator.py veri.csv --mechanism all --count 2

  # Sadece orta+uzun, MNAR, 3'er tane
  python gap_creator.py veri.csv --mechanism mnar --types mid long --count 3

  # gap_filler ile entegre test
  python gap_creator.py veri.csv --mechanism all --run-filler --verbose
        """,
    )
    p.add_argument("csv", nargs="?", default=DEFAULT_CSV)
    p.add_argument("--date",      default=DEFAULT_DATE_COL)
    p.add_argument("--value",     default=DEFAULT_VALUE_COL)
    p.add_argument("--sep",       default=DEFAULT_SEP)
    p.add_argument(
        "--mechanism", default="mcar",
        choices=["mcar", "mar", "mnar", "all"],
        help="Eksik veri mekanizması (varsayılan: mcar)",
    )
    p.add_argument(
        "--types", nargs="+", default=None,
        choices=["short", "mid", "long"],
    )
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--custom", nargs="+", default=None, metavar="BAŞLANGIÇ,UZUNLUK")
    p.add_argument("--short-size", nargs=2, type=int, default=None, metavar=("MIN", "MAX"))
    p.add_argument("--mid-size",   nargs=2, type=int, default=None, metavar=("MIN", "MAX"))
    p.add_argument("--long-size",  nargs=2, type=int, default=None, metavar=("MIN", "MAX"))
    # MAR
    p.add_argument(
        "--mar-condition", default="high_value",
        choices=["high_value", "low_value", "night", "weekend"],
        help="MAR tetikleyici koşul (varsayılan: high_value)",
    )
    p.add_argument(
        "--mar-threshold", type=float, default=75.0,
        help="MAR eşik yüzdeliği, high/low_value için (varsayılan: 75)",
    )
    p.add_argument(
        "--mar-hours", nargs=2, type=int, default=[0, 6],
        metavar=("BAŞLANGIÇ", "BİTİŞ"),
        help="MAR night koşulu için saat aralığı (varsayılan: 0 6)",
    )
    # MNAR
    p.add_argument(
        "--mnar-tail", default="upper",
        choices=["upper", "lower"],
        help="MNAR hangi uç kaybolur: upper=yüksek, lower=düşük (varsayılan: upper)",
    )
    p.add_argument(
        "--mnar-threshold", type=float, default=80.0,
        help="MNAR eşik yüzdeliği (varsayılan: 80)",
    )
    # Genel
    p.add_argument("--seed",    type=int, default=DEFAULT_SEED)
    p.add_argument("--margin",  type=int, default=10)
    p.add_argument("--output",  default=None)
    p.add_argument("--save-json", default=None, metavar="DOSYA")
    p.add_argument("--run-filler",  action="store_true")
    p.add_argument("--verbose",     action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    csv_path = Path(args.csv)

    if not csv_path.exists():
        print(f"HATA: '{csv_path}' bulunamadı.")
        sys.exit(1)

    try:
        series = _load_series(csv_path, args.date, args.value, args.sep)
    except KeyError as e:
        print(f"HATA: {e}")
        sys.exit(1)

    if series.isna().sum() > 0:
        print(f"  UYARI: Girdi serisinde {series.isna().sum()} eksik değer var.")

    custom_gaps = None
    if args.custom:
        custom_gaps = []
        for tok in args.custom:
            parts = tok.split(",")
            if len(parts) != 2:
                print(f"HATA: '{tok}' formatı hatalı. Beklenen: BAŞLANGIÇ,UZUNLUK")
                sys.exit(1)
            custom_gaps.append((int(parts[0]), int(parts[1])))

    result = create_gaps(
        series=series,
        mechanism=args.mechanism,
        types=args.types,
        count_per_type=args.count,
        custom_gaps=custom_gaps,
        short_size=tuple(args.short_size) if args.short_size else None,
        mid_size=tuple(args.mid_size)     if args.mid_size   else None,
        long_size=tuple(args.long_size)   if args.long_size  else None,
        mar_condition=args.mar_condition,
        mar_threshold_pct=args.mar_threshold,
        mar_hours=tuple(args.mar_hours),
        mnar_tail=args.mnar_tail,
        mnar_threshold_pct=args.mnar_threshold,
        seed=args.seed,
        min_gap_between=args.margin,
        verbose=True,
    )

    out_path = Path(args.output) if args.output else csv_path.with_stem(csv_path.stem + "_gapped")
    result.masked.to_csv(out_path, header=True)
    print(f"  Çıktı kaydedildi : {out_path}")

    if args.save_json:
        Path(args.save_json).write_text(result.to_json(), encoding="utf-8")
        print(f"  Boşluk JSON      : {args.save_json}")

    if args.run_filler:
        try:
            from gap_filler import run as filler_run
            print("\n  gap_filler pipeline çalıştırılıyor...\n")
            filler_run(
                csv_path=out_path,
                date_col=args.date,
                value_col=args.value,
                sep=args.sep,
                plot=True,
                verbose=args.verbose,
            )
        except ImportError:
            print("  UYARI: gap_filler bulunamadı; --run-filler atlandı.")

    return result


if __name__ == "__main__":
    main()