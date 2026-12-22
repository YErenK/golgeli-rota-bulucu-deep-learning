"""Yükseklik haritasından gölge maskesi (ışın kaydırma / ray marching).

Fikir: Bir zemin noktası P'den güneşe doğru adım adım ilerle. k metre ilerideki engelin boyu,
k·tan(güneş yüksekliği)'nden büyükse güneş ışığı o engele takılır, yani P gölgededir.

Bunu her piksel için tek tek yapmak yerine bütün haritayı birden kaydırırız: k. adımda "güneş yönünde k piksel
ötedeki yükseklik" haritasını oluşturup eşikle karşılaştırırız. Adım sayısı en uzun gölge boyuyla sınırlıdır.
"""
import math

import numpy as np

EN_DUSUK_YUKSEKLIK = math.radians(3)  # Güneş bundan alçaksa doğrudan güneş yok sayılır (her yer gölge)
EN_UZUN_GOLGE_M = 150.0  # Bir engelin gölgesi en çok bu kadar uzağa hesaplanır (hız sınırı)


def golge_maskesi(yukseklik_m: np.ndarray, gunes_yuksekligi: float, azimut: float, mp: float,
                  en_uzun_m: float = EN_UZUN_GOLGE_M) -> np.ndarray:
    """True = gölgede. `yukseklik_m`: her pikselde engel boyu (0 = zemin), `mp`: metre/piksel.

    Engelin kendi pikselleri (bina çatısı, ağaç tacı) de True döner; yol örnekleme bu pikselleri zaten kullanmaz.
    """
    H, W = yukseklik_m.shape
    if gunes_yuksekligi < EN_DUSUK_YUKSEKLIK:
        return np.ones((H, W), bool)  # güneş ufka çok yakın / batmış: doğrudan ışık yok
    tan_el = math.tan(gunes_yuksekligi)
    gol = yukseklik_m > 0
    hmax = float(yukseklik_m.max())
    if hmax <= 0:
        return gol
    menzil_m = min(hmax / tan_el, en_uzun_m)  # en uzun gölge
    # Görüntüde güneş yönü: x doğu (+), y güney (+). Azimut kuzeyden saat yönünde.
    sx, sy = math.sin(azimut), -math.cos(azimut)
    onceki = None
    k = 1
    while k * mp <= menzil_m:
        dx, dy = int(round(sx * k)), int(round(sy * k))
        if abs(dx) >= W or abs(dy) >= H:
            break  # kayma haritadan büyük: daha ötesinde engel yok
        if (dx, dy) != onceki:  # aynı piksel kaymasını iki kez yapma
            onceki = (dx, dy)
            esik = math.hypot(dx, dy) * mp * tan_el
            # hedef[y, x] |= yukseklik[y + dy, x + dx] > eşik  (güneş yönündeki komşu ışığı kesiyor mu?)
            gol[max(-dy, 0):H - max(dy, 0), max(-dx, 0):W - max(dx, 0)] |= \
                yukseklik_m[max(dy, 0):H - max(-dy, 0), max(dx, 0):W - max(-dx, 0)] > esik
        k += 1
    return gol
