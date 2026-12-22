"""Coğrafi koordinat (enlem/boylam) ile yerel piksel ızgarası arasında dönüşüm.

Bütün haritalar (bina yüksekliği, ağaç yüksekliği, gölge) aynı ızgarada tutulur: kuzey yukarı, x doğuya,
y güneye doğru artar. Web Mercator kullanılır ve küçük bir alanda gerçek metreye çevirmek için cos(enlem) ile ölçeklenir.
"""
import math
from dataclasses import dataclass

import numpy as np

R = 6378137.0  # Web Mercator dünya yarıçapı (m)


def merc_x(lon):
    return np.radians(lon) * R


def merc_y(lat):
    return R * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


@dataclass(frozen=True)
class Izgara:
    """Bir sınırlayıcı kutu (bbox) ve piksel boyutu (metre/piksel) ile tanımlı ızgara."""
    lat0: float  # güney sınırı
    lon0: float  # batı sınırı
    lat1: float  # kuzey sınırı
    lon1: float  # doğu sınırı
    mp: float = 0.6  # metre / piksel

    @property
    def k0(self):
        # Mercator'da 1 "Mercator metresi" gerçekte cos(enlem) metredir.
        return math.cos(math.radians((self.lat0 + self.lat1) / 2))

    @property
    def genislik(self):
        return int((merc_x(self.lon1) - merc_x(self.lon0)) * self.k0 / self.mp)

    @property
    def yukseklik(self):
        return int((merc_y(self.lat1) - merc_y(self.lat0)) * self.k0 / self.mp)

    @property
    def sekil(self):
        return (self.yukseklik, self.genislik)  # numpy sırası: (satır, sütun)

    def piksel(self, lon, lat):
        """Boylam/enlem -> (x, y) piksel (ondalıklı)."""
        x = (merc_x(lon) - merc_x(self.lon0)) * self.k0 / self.mp
        y = (merc_y(self.lat1) - merc_y(lat)) * self.k0 / self.mp
        return x, y

    def lonlat(self, x, y):
        """(x, y) piksel -> boylam/enlem."""
        mx = merc_x(self.lon0) + np.asarray(x) * self.mp / self.k0
        my = merc_y(self.lat1) - np.asarray(y) * self.mp / self.k0
        lon = np.degrees(mx / R)
        lat = np.degrees(2 * np.arctan(np.exp(my / R)) - np.pi / 2)
        return lon, lat

    def merc_eksenleri(self):
        """Her sütunun Mercator x'i ve her satırın Mercator y'si (raster örnekleme için)."""
        xs = merc_x(self.lon0) + (np.arange(self.genislik) + 0.5) * self.mp / self.k0
        ys = merc_y(self.lat1) - (np.arange(self.yukseklik) + 0.5) * self.mp / self.k0
        return xs, ys
