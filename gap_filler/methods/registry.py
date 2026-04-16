"""
methods/registry.py — Yöntem kayıt sistemi.
"""

from .base import BaseFiller

_REGISTRY: dict[str, BaseFiller] = {}


def register(filler: BaseFiller) -> None:
    """Bir doldurucu örneğini kaydet."""
    _REGISTRY[filler.name] = filler


def get(name: str) -> BaseFiller:
    """İsme göre doldurucu döner; bulunamazsa KeyError."""
    if name not in _REGISTRY:
        raise KeyError(f"'{name}' yöntemi bulunamadı. Mevcut: {list(_REGISTRY.keys())}")
    return _REGISTRY[name]


def list_all() -> list[str]:
    """Kayıtlı tüm yöntem isimlerini döner."""
    return list(_REGISTRY.keys())


def describe() -> None:
    """Tüm yöntemleri açıklamalarıyla yazdırır."""
    print(f"\n{'İsim':<20}  Açıklama")
    print("─" * 70)
    for name, filler in _REGISTRY.items():
        print(f"  {name:<18}  {filler.description}")


# ── Varsayılan yöntemleri kaydet ──────────────────────────────────────────
from .simple import ForwardFill, BackwardFill, MeanFill, MedianFill
from .interpolation import LinearInterp, SplineInterp, PolynomialInterp
from .statistical import RollingMeanFill, SeasonalMeanFill
from .profile import HourlyProfileFill, WeeklyProfileFill

for _f in [
    ForwardFill(), BackwardFill(), MeanFill(), MedianFill(),
    LinearInterp(), SplineInterp(), PolynomialInterp(),
    RollingMeanFill(), SeasonalMeanFill(),
    HourlyProfileFill(), WeeklyProfileFill(),
]:
    register(_f)
