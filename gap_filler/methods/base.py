"""
methods/base.py — Tüm yöntemlerin miras aldığı temel sınıf.

Yeni yöntem eklemek için:
    1. BaseFiller'dan miras al.
    2. fill() metodunu uygula.
    3. registry.py'de register() ile kaydet.
"""

from abc import ABC, abstractmethod
import pandas as pd


class BaseFiller(ABC):
    """Soyut doldurucu arayüzü."""

    #: Kayıt sisteminde kullanılacak kısa isim
    name: str = ""
    #: Kullanıcıya gösterilecek açıklama
    description: str = ""

    @abstractmethod
    def fill(self, series: pd.Series) -> pd.Series:
        """
        Boşluklu seriyi alır, doldurulmuş kopyasını döner.
        Orijinal seri değiştirilmez.
        Doldurulamayan noktalar NaN kalır — pipeline bunu işaretler.
        """

    def __repr__(self):
        return f"{self.__class__.__name__}(name='{self.name}')"