"""Ortofoto (hava/drone görüntüsü) indirme ve ağaç modeliyle (ONNX) tahmin.

Görüntü OpenAerialMap'in TiTiler sunucusundan Web Mercator tile'ları olarak indirilir ve tek bir mozaikte birleştirilir.
Mozaik, veri.raster_izgaraya'nın anladığı biçimde saklanır: a (dizi), x0/y0 (sol üst köşenin Mercator koordinatı),
s (piksel başına Mercator metresi).
"""
import io
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .izgara import R, Izgara

UA = {"User-Agent": "golge-rota-ogrenci-projesi"}
TITILER = "https://titiler.hotosm.org/cog/tiles/WebMercatorQuad/{z}/{x}/{y}@2x?url={cog}"
DUNYA = 2 * math.pi * R  # Web Mercator dünya genişliği (m)


def _tile_xy(lon, lat, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def _getir(url, deneme=4):
    for i in range(deneme):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (204, 404):  # görüntü bu tile'ı kapsamıyor
                return None
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"tile indirilemedi: {url}")


def ortho_indir(iz: Izgara, cog_url: str, hedef: Path, z: int = 19, is_parcacigi: int = 6) -> dict:
    """Izgara kutusunu kapsayan z seviyesindeki 512 px tile'ları indirip birleştirir (z19@2x ≈ 0.12 m/px, 37°K'de)."""
    if hedef.exists():
        d = np.load(hedef)
        return {k: d[k] for k in d.files}
    tx0, ty0 = _tile_xy(iz.lon0, iz.lat1, z)  # sol üst
    tx1, ty1 = _tile_xy(iz.lon1, iz.lat0, z)  # sağ alt
    xs = range(int(tx0), int(tx1) + 1)
    ys = range(int(ty0), int(ty1) + 1)
    T = 512
    a = np.zeros((len(ys) * T, len(xs) * T, 3), np.uint8)
    isler = [(i, j, x, y) for i, y in enumerate(ys) for j, x in enumerate(xs)]
    print(f"{len(isler)} tile indiriliyor (z{z}, {len(xs)}x{len(ys)})...")

    def bir(is_):
        i, j, x, y = is_
        veri = _getir(TITILER.format(z=z, x=x, y=y, cog=cog_url))
        if veri:
            a[i * T:(i + 1) * T, j * T:(j + 1) * T] = np.asarray(Image.open(io.BytesIO(veri)).convert("RGB"))

    with ThreadPoolExecutor(is_parcacigi) as ex:
        for k, _ in enumerate(ex.map(bir, isler)):
            if k % 100 == 0:
                print(f"  {k}/{len(isler)}")
    s = DUNYA / (2 ** z * T)  # Mercator m / piksel
    r = {"a": a, "x0": xs[0] * T * s - DUNYA / 2, "y0": DUNYA / 2 - ys[0] * T * s, "s": s}
    hedef.parent.mkdir(parents=True, exist_ok=True)
    np.savez(hedef, **r)
    return r


def _blok_ortalama(o: np.ndarray, k: int) -> np.ndarray:
    h, w = o.shape[0] // k * k, o.shape[1] // k * k
    return o[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3))


def pencereli_tahmin(oturum, a: np.ndarray, pencere: int = 1024, ortusme: int = 128, kucult: int = 4) -> np.ndarray:
    """Büyük bir görüntüde kayan pencereyle (sliding window) ağaç olasılığı.

    Pencereler örtüşür; kenarda model bağlamı az gördüğü için her pencerenin çıktısı ortada 1, kenara doğru azalan bir
    ağırlıkla (üçgen pencere) toplanır ve ağırlık toplamına bölünür: pencere sınırlarında dikiş izi kalmaz.
    Bellek için her pencerenin çıktısı hemen kucult×kucult blok ortalamasıyla küçültülür (0.12 m → 0.48 m).
    Dönüş: float32 olasılık, boyutu (H // kucult, W // kucult).
    """
    H, W = a.shape[:2]
    p = min(pencere, H, W) // kucult * kucult
    adim = max(kucult, (p - ortusme) // kucult * kucult)
    ys = list(range(0, max(H - p, 0) + 1, adim))
    xs = list(range(0, max(W - p, 0) + 1, adim))
    son_y, son_x = (H - p) // kucult * kucult, (W - p) // kucult * kucult  # pencere başı kucult'un katı olmalı
    if ys[-1] != son_y:
        ys.append(son_y)
    if xs[-1] != son_x:
        xs.append(son_x)
    q = p // kucult
    rampa = np.minimum(np.arange(q) + 1, np.arange(q)[::-1] + 1).astype(np.float32)
    agirlik = np.clip(np.minimum(rampa[:, None], rampa[None, :]) / (q / 2), 1e-3, 1)
    Hk, Wk = H // kucult, W // kucult
    top = np.zeros((Hk, Wk), np.float32)
    say = np.zeros((Hk, Wk), np.float32)
    ad = oturum.get_inputs()[0].name
    t0, n = time.time(), len(ys) * len(xs)
    for k, (y, x) in enumerate((y, x) for y in ys for x in xs):
        parca = a[y:y + p, x:x + p]
        if parca.max() == 0:  # görüntü dışı (siyah) bölge
            continue
        g = np.ascontiguousarray(parca.astype(np.float32).transpose(2, 0, 1)[None])
        o = _blok_ortalama(oturum.run(None, {ad: g})[0][0, 0], kucult)
        yk, xk = y // kucult, x // kucult
        h, w = min(q, Hk - yk), min(q, Wk - xk)
        top[yk:yk + h, xk:xk + w] += o[:h, :w] * agirlik[:h, :w]
        say[yk:yk + h, xk:xk + w] += agirlik[:h, :w]
        if k % 20 == 0:
            print(f"  pencere {k + 1}/{n}  ({time.time() - t0:.0f} sn)", flush=True)
    return np.where(say > 0, top / np.maximum(say, 1e-6), 0).astype(np.float32)


def _sat_oku(ig: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Integral görüntüyü (summed-area table) kesirli (satır u, sütun v) noktalarında bilineer okur.

    Parça parça sabit bir görüntünün integrali her piksel içinde bilineerdir; bu yüzden bilineer okuma, kesirli bir
    dikdörtgenin toplamını (kısmen örtülen pikselleri örtüşme oranıyla ağırlıklandırarak) TAM verir.
    """
    u = np.clip(u, 0, ig.shape[0] - 1)
    v = np.clip(v, 0, ig.shape[1] - 1)
    i = np.minimum(np.floor(u).astype(int), ig.shape[0] - 2)
    j = np.minimum(np.floor(v).astype(int), ig.shape[1] - 2)
    a, b = (u - i)[:, None], (v - j)[None, :]
    return ((1 - a) * (1 - b) * ig[i[:, None], j] + (1 - a) * b * ig[i[:, None], j + 1]
            + a * (1 - b) * ig[i[:, None] + 1, j] + a * b * ig[i[:, None] + 1, j + 1])


def izgaraya_ortala(olasilik: np.ndarray, r: dict, iz: Izgara) -> np.ndarray:
    """İnce çözünürlüklü olasılık haritasını ızgaraya alan ortalamasıyla (area average) indirger.

    Her ızgara pikselinin kapladığı dikdörtgen ince raster üzerinde kesirli koordinatlarla bulunur; kısmen örtülen
    ince pikseller örtüşen alanları oranında sayılır (kesin alan ağırlıklı ortalama). Böylece ne fazladan bulanıklık
    ne de konum kayması olur. Görüntü dışına taşan kısım sınırda kırpılır.
    """
    xs, ys = iz.merc_eksenleri()
    yar = iz.mp / iz.k0 / 2  # ızgara pikselinin yarı genişliği (Mercator m)
    s, x0, y0 = float(r["s"]), float(r["x0"]), float(r["y0"])
    H, W = olasilik.shape
    v0, v1 = (xs - yar - x0) / s, (xs + yar - x0) / s  # sütun (kesirli, piksel kenarı koordinatı)
    u0, u1 = (y0 - ys - yar) / s, (y0 - ys + yar) / s  # satır
    ig = np.zeros((H + 1, W + 1), np.float64)
    ig[1:, 1:] = olasilik.astype(np.float64).cumsum(0).cumsum(1)
    toplam = _sat_oku(ig, u1, v1) - _sat_oku(ig, u0, v1) - _sat_oku(ig, u1, v0) + _sat_oku(ig, u0, v0)
    alan = (np.clip(u1, 0, H) - np.clip(u0, 0, H))[:, None] * (np.clip(v1, 0, W) - np.clip(v0, 0, W))[None, :]
    ort = np.where(alan > 0, toplam / np.maximum(alan, 1e-9), 0)
    return np.clip(ort, olasilik.min(), olasilik.max()).astype(np.float32)  # integral farkındaki yuvarlama (~1e-12)


def bilgi_yaz(hedef: Path, **kv):
    hedef.write_text(json.dumps(kv, ensure_ascii=False, indent=1), encoding="utf-8")
