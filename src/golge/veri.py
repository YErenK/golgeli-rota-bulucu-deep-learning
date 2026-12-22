"""Veri kaynakları: OpenStreetMap (yollar, binalar) ve Meta+WRI ağaç yüksekliği haritası (CHM v2).

- OSM: Overpass API'den JSON. Lisans: ODbL (© OpenStreetMap katkıcıları).
- Meta+WRI CHM v2 (DINOv3 tabanlı, ~1.2 m): AWS Open Data, CC-BY-4.0. Bu projede **karşılaştırma ölçütü (baseline)**
  ve Eskişehir ölçekleme modunda ağaç kaynağıdır. Dosyalar bulut-uyumlu GeoTIFF'tir; yalnızca gereken parçalar
  HTTP Range isteğiyle indirilir (GDAL/rasterio gerekmez).
"""
import io
import json
import math
import re
import struct
import urllib.parse
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .izgara import Izgara, merc_x, merc_y

UA = {"User-Agent": "golge-rota-ogrenci-projesi"}
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter", "https://overpass.private.coffee/api/interpreter"]
CHM_V2 = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm/{}.tif"
KAT_YUKSEKLIGI_M = 3.2
EN_AZ_BINA_M = 3.0  # tek katlı bina


# ----------------------------------------------------------------------------- OSM
def osm_indir(iz: Izgara, hedef: Path) -> dict:
    """Kutudaki yolları ve binaları indirir (önbellek: `hedef`)."""
    if hedef.exists():
        return json.loads(hedef.read_text(encoding="utf-8"))
    bbox = f"{iz.lat0},{iz.lon0},{iz.lat1},{iz.lon1}"
    q = f"[out:json][timeout:90][bbox:{bbox}];(way[highway];way[building];);out body;>;out skel qt;"
    son_hata = None
    for url in OVERPASS:
        try:
            req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": q}).encode(), headers=UA)
            d = json.loads(urllib.request.urlopen(req, timeout=180).read())
            hedef.parent.mkdir(parents=True, exist_ok=True)
            hedef.write_text(json.dumps(d), encoding="utf-8")
            return d
        except Exception as e:  # bir sunucu düşerse diğerini dene
            son_hata = e
    raise RuntimeError(f"Overpass indirilemedi: {son_hata}")


def osm_ayristir(d: dict):
    """(düğüm koordinatları {id: (lon, lat)}, etiketli yollar listesi)."""
    dugum = {e["id"]: (e["lon"], e["lat"]) for e in d["elements"] if e["type"] == "node"}
    yollar = [e for e in d["elements"] if e["type"] == "way" and "tags" in e]
    return dugum, yollar


def etiket_boyu(etiket: dict) -> float | None:
    """OSM etiketinden (height ya da building:levels) bina yüksekliği (m); yoksa None."""
    for anahtar, carpan in (("height", 1.0), ("building:levels", KAT_YUKSEKLIGI_M)):
        m = re.match(r"\s*([0-9]+(?:[.,][0-9]+)?)", str(etiket.get(anahtar, "")))  # "12", "12 m", "12m", "3,5"
        if m:
            h = float(m.group(1).replace(",", ".")) * carpan
            if math.isfinite(h) and 0 < h < 500:
                return h
    return None


def bina_boyu(etiket: dict, varsayilan_kat: float, dis_boy: float | None = None) -> float:
    """Bina yüksekliği (m). Öncelik: OSM etiketi (elle girilmiş, en güvenilir) > dış kaynak (ör. GBA) > varsayılan kat.

    Dış kaynak en az EN_AZ_BINA_M alınır: GBA küçük binalarda boyu düşük tahmin edebiliyor (3 m'lik uydu rasteri).
    """
    h = etiket_boyu(etiket)
    if h is not None:
        return h
    if dis_boy is not None and math.isfinite(dis_boy) and 0 < dis_boy < 500:
        return max(float(dis_boy), EN_AZ_BINA_M)
    return varsayilan_kat * KAT_YUKSEKLIGI_M


def bina_rasteri(iz: Izgara, dugum: dict, yollar: list, varsayilan_kat: float = 5,
                 boy_kaynagi: dict | None = None) -> np.ndarray:
    """Her pikselde bina yüksekliği (m), bina dışı 0. `boy_kaynagi`: {osm_way_id: boy_m} (ör. GBA'dan)."""
    L = Image.new("F", (iz.genislik, iz.yukseklik), 0)
    ciz = ImageDraw.Draw(L)
    for e in yollar:
        if "building" not in e["tags"]:
            continue
        q = [iz.piksel(*dugum[i]) for i in e["nodes"] if i in dugum]
        if len(q) < 3:
            continue
        dis = boy_kaynagi.get(e["id"]) if boy_kaynagi else None
        ciz.polygon(q, fill=float(bina_boyu(e["tags"], varsayilan_kat, dis)))
    return np.array(L, dtype=np.float32)


# ----------------------------------------------------------------------------- Meta CHM v2
def _quadkey(lat, lon, z=10):
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return "".join(str(((x >> i) & 1) + 2 * ((y >> i) & 1)) for i in range(z - 1, -1, -1))


def _tiff_parca_oku(url, X0, X1, Y0, Y1):
    """Bulut-uyumlu GeoTIFF'ten Mercator kutusu [X0,X1]×[Y0,Y1] kesitini okur. (dizi, x0, y0, ölçek) döner."""
    def rd(o, n):
        son = None
        for _ in range(3):
            try:
                req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={o}-{o + n - 1}"})
                return urllib.request.urlopen(req, timeout=90).read()
            except Exception as e:
                son = e
        raise son

    h = rd(0, 65536)
    E = "<" if h[:2] == b"II" else ">"
    big = struct.unpack(E + "H", h[2:4])[0] == 43  # BigTIFF
    off = struct.unpack(E + ("Q" if big else "I"), h[8:16] if big else h[4:8])[0]
    b = rd(off, 8192)
    n = struct.unpack(E + ("Q" if big else "H"), b[:8 if big else 2])[0]
    p, sz = (8, 20) if big else (2, 12)
    T = {}
    for i in range(n):
        e = b[p + i * sz:p + (i + 1) * sz]
        tag, t = struct.unpack(E + "HH", e[:4])
        T[tag] = (t, struct.unpack(E + ("Q" if big else "I"), e[4:12] if big else e[4:8])[0], e[12:] if big else e[8:])

    def val(tag, d=None):
        if tag not in T:
            return d
        t, c, r = T[tag]
        f = {1: "B", 3: "H", 4: "I", 12: "d", 16: "Q"}[t]
        N = struct.calcsize(E + f) * c
        if N > len(r):
            r = rd(struct.unpack(E + ("Q" if big else "I"), r)[0], N)
        return struct.unpack(E + f * c, r[:N])

    w, H = val(256)[0], val(257)[0]
    comp, pred = val(259)[0], val(317, (1,))[0]
    bits, fmt = val(258)[0], val(339, (1,))[0]
    s, tp = val(33550), val(33922)  # piksel ölçeği ve bağlama noktası (Mercator)
    tw, th = val(322)[0], val(323)[0]
    of, bc = val(324), val(325)
    c0, c1 = max(0, int((X0 - tp[3]) / s[0])), min(w, int(math.ceil((X1 - tp[3]) / s[0])))
    r0, r1 = max(0, int((tp[4] - Y1) / s[1])), min(H, int(math.ceil((tp[4] - Y0) / s[1])))
    if c1 <= c0 or r1 <= r0:
        return None
    nx = math.ceil(w / tw)
    dt = {(8, 1): "u1", (16, 1): E + "u2", (32, 3): E + "f4", (16, 3): E + "f2"}[(bits, fmt)]

    def coz(d):
        if comp in (8, 32946):  # deflate
            a = np.frombuffer(zlib.decompress(d), dt)
            a = a[:len(a) // tw * tw].reshape(-1, tw)
            return np.cumsum(a, 1, dtype=a.dtype) if pred == 2 else a
        if comp == 1:
            return np.frombuffer(d, dt).reshape(-1, tw)
        # diğer sıkıştırmalar (ör. LZW): tek karolu mini TIFF kurup PIL'e çözdür
        tg = [(256, 4, tw), (257, 4, th), (258, 3, bits), (259, 3, comp), (262, 3, 1), (273, 4, 0), (277, 3, 1),
              (278, 4, th), (279, 4, len(d)), (317, 3, pred), (339, 3, fmt)]
        o = 8 + 2 + 12 * len(tg) + 4
        q = b"II*\0" + struct.pack("<IH", 8, len(tg)) + b"".join(
            struct.pack("<HHII", a, t, 1, o if a == 273 else v) for a, t, v in tg) + b"\0" * 4 + d
        return np.array(Image.open(io.BytesIO(q)))

    J = [(j, i) for j in range(r0 // th, (r1 - 1) // th + 1) for i in range(c0 // tw, (c1 - 1) // tw + 1)
         if bc[j * nx + i]]
    A = np.zeros((r1 - r0, c1 - c0), np.float32)

    def getir(ji):
        k = ji[0] * nx + ji[1]
        return ji, coz(rd(of[k], bc[k]))

    with ThreadPoolExecutor(6) as ex:
        for (j, i), a in ex.map(getir, J):
            y, x = j * th, i * tw
            a0, a1, b0, b1 = max(y, r0), min(y + a.shape[0], r1), max(x, c0), min(x + tw, c1)
            A[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = a[a0 - y:a1 - y, b0 - x:b1 - x]
    return A, tp[3] + c0 * s[0], tp[4] - r0 * s[1], s[0]


def chm_indir(iz: Izgara, hedef: Path) -> dict:
    """Kutuyu kapsayan CHM v2 kesitini indirir ve `hedef` (.npz) olarak saklar."""
    if hedef.exists():
        return dict(np.load(hedef))
    X0, X1, Y0, Y1 = merc_x(iz.lon0), merc_x(iz.lon1), merc_y(iz.lat0), merc_y(iz.lat1)
    anahtarlar = sorted({_quadkey(a, o) for a in (iz.lat0, iz.lat1) for o in (iz.lon0, iz.lon1)})
    parcalar = [p for p in (_tiff_parca_oku(CHM_V2.format(k), X0, X1, Y0, Y1) for k in anahtarlar) if p]
    if not parcalar:
        raise RuntimeError("CHM v2 bu kutuyu kapsamıyor.")
    s = parcalar[0][3]
    x0, y0 = min(p[1] for p in parcalar), max(p[2] for p in parcalar)
    M = np.zeros((int((y0 - Y0) / s) + 3, int((X1 - x0) / s) + 3), np.float32)
    for a, x, y, _ in parcalar:
        r, c = round((y0 - y) / s), round((x - x0) / s)
        v = a[:M.shape[0] - r, :M.shape[1] - c]
        M[r:r + v.shape[0], c:c + v.shape[1]] = v
    M[~np.isfinite(M) | (M > 200) | (M < 0)] = 0
    out = dict(a=M, x0=np.float64(x0), y0=np.float64(y0), s=np.float64(s))
    hedef.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(hedef, **out)
    return out


def raster_izgaraya(r: dict, iz: Izgara) -> np.ndarray:
    """Mercator rasterini (a, x0, y0, s) ızgaraya en yakın komşu ile örnekler."""
    xs, ys = iz.merc_eksenleri()
    a = r["a"]
    i = np.clip(((float(r["y0"]) - ys) / float(r["s"])).astype(int), 0, a.shape[0] - 1)
    j = np.clip(((xs - float(r["x0"])) / float(r["s"])).astype(int), 0, a.shape[1] - 1)
    return a[np.ix_(i, j)].astype(np.float32)


def agac_yukseklik_haritasi(chm_izgara: np.ndarray, bina: np.ndarray, esik_m: float = 3.0) -> np.ndarray:
    """CHM'den ağaç yükseklik haritası: eşik altı (çim/çalı) ve bina pikselleri 0."""
    return np.where((chm_izgara >= esik_m) & (bina == 0), chm_izgara, 0).astype(np.float32)
