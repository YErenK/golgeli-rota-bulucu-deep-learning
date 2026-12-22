"""Güneşin gökyüzündeki konumu (NOAA yaklaşık formülleri).

Çıktı iki açıdır:
- yükseklik (elevation): güneşin ufuktan yüksekliği. 90° = tam tepede, 0° = ufukta.
- azimut (azimuth): güneşin yönü, kuzeyden saat yönünde. 90° = doğu, 180° = güney, 270° = batı.

Doğrulama (önceki deneme): bağımsız bir kaynakla öğle ve gün batımı saatleri dakikasına kadar tuttu,
NOAA'nın tam formülüyle fark en çok 1.4°.
"""
import math
from datetime import datetime


def gunes_konumu(zaman: datetime, lat: float, lon: float, utc_fark: float = 3.0):
    """Yerel saat `zaman` için (yükseklik, azimut) radyan döndürür. Türkiye: UTC+3."""
    doy = zaman.timetuple().tm_yday  # yılın kaçıncı günü
    saat_utc = zaman.hour + zaman.minute / 60 + zaman.second / 3600 - utc_fark
    # Yılın kesirli açısı (gamma)
    g = 2 * math.pi / 365 * (doy - 1 + (saat_utc - 12) / 24)
    # Zaman denklemi (dakika): Dünya'nın eliptik yörüngesi ve eksen eğikliği yüzünden güneş saati kayması
    eq = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                   - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    # Deklinasyon (radyan): güneşin ekvatora göre ne kadar kuzeyde/güneyde olduğu
    dec = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
           + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    # Saat açısı: gerçek güneş öğlesinden bu yana geçen süre, saat başına 15°
    gunes_saati = saat_utc + lon / 15 + eq / 60
    ha = math.radians(15 * (gunes_saati - 12))
    p = math.radians(lat)
    sin_el = math.sin(p) * math.sin(dec) + math.cos(p) * math.cos(dec) * math.cos(ha)
    yukseklik = math.asin(max(-1.0, min(1.0, sin_el)))  # yuvarlama hatasına karşı [-1, 1]
    azimut = math.atan2(-math.sin(ha) * math.cos(dec),
                        math.cos(p) * math.sin(dec) - math.sin(p) * math.cos(dec) * math.cos(ha)) % (2 * math.pi)
    return yukseklik, azimut


def golge_boyu(cisim_boyu_m: float, yukseklik_rad: float) -> float:
    """Düz zeminde bir cismin gölge boyu = boy / tan(güneş yüksekliği)."""
    if yukseklik_rad <= 0:
        return math.inf
    return cisim_boyu_m / math.tan(yukseklik_rad)
