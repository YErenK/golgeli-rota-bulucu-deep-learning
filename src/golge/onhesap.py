"""Ön-hesap: bir gün için 07:00–20:00 arası her 30 dakikada her yol parçasının güneşte kalan oranı.

Canlı demo gölgeyi anlık hesaplamaz; bu tabloyu okur. Böylece saat çubuğu kaydırıldığında yanıt anında gelir ve
internet gerekmez.
"""
from datetime import date, datetime, timedelta

import numpy as np

from .golge import golge_maskesi
from .graf import YolAgi
from .gunes import gunes_konumu
from .izgara import Izgara


def zamanlar(gun: date, bas=7.0, bit=20.0, adim_dk=30):
    t = datetime(gun.year, gun.month, gun.day) + timedelta(hours=bas)
    son = datetime(gun.year, gun.month, gun.day) + timedelta(hours=bit)
    out = []
    while t <= son:
        out.append(t)
        t += timedelta(minutes=adim_dk)
    return out


def gunes_tablosu(iz: Izgara, ag: YolAgi, bina: np.ndarray, agac: np.ndarray, gun: date, **kw):
    """Döner: zaman listesi, güneş açıları (T×2, derece), güneş oranı tablosu (T×E, uint8: 0–255 ↔ 0–1),
    yalnız binaların gölgesiyle aynı tablo (karşılaştırma için)."""
    lat, lon = (iz.lat0 + iz.lat1) / 2, (iz.lon0 + iz.lon1) / 2
    ts = zamanlar(gun, **kw)
    acilar, tablo, tablo_bina = [], [], []
    for t in ts:
        el, az = gunes_konumu(t, lat, lon)
        gb = golge_maskesi(bina, el, az, iz.mp)
        ga = gb | golge_maskesi(agac, el, az, iz.mp)
        acilar.append((np.degrees(el), np.degrees(az)))
        tablo.append(np.round(ag.gunes_orani(ga) * 255).astype(np.uint8))
        tablo_bina.append(np.round(ag.gunes_orani(gb) * 255).astype(np.uint8))
    return ts, np.array(acilar, np.float32), np.stack(tablo), np.stack(tablo_bina)
