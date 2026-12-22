"""Osmaniye için elle etiketlenecek test karelerini seçer ve tek dosyalık etiketleme sayfası üretir.

Kullanım:  python scripts/etiket_hazirla.py osmaniye [--n 10] [--boyut 512]

Kare seçimi (modelden bağımsız, tohum sabit): yarısı tamamen rastgele, yarısı Meta CHM'nin ağaç gördüğü (≥%15)
yerlerden (yoksa test kümesinde ağaç pikseli çok az olur). Hangi kümeden geldiği kaydedilir; raporda yazılır.
Çıktı: veri/<bolge>/etiket/etiket.html (görüntüler içine gömülü, çevrimdışı açılır) ve kareler.json.
Sayfada etiketleyip "Kaydet"e basınca etiketler.json iner → veri/<bolge>/etiket/ içine koy.
"""
import argparse
import base64
import io
import json
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows konsolu (cp1254) ≥, ² gibi karakterlerde çökmesin
from pathlib import Path

import numpy as np
from PIL import Image

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "scripts"))

from sehir_hazirla import BOLGELER  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bolge", choices=BOLGELER)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--boyut", type=int, default=512)
    a = ap.parse_args()
    iz, d = BOLGELER[a.bolge], KOK / "veri" / a.bolge
    r = np.load(d / "ortho.npz")
    img, s, x0, y0 = r["a"], float(r["s"]), float(r["x0"]), float(r["y0"])
    meta = np.load(d / "agac_yukseklik_meta.npy").astype(np.float32)  # ızgarada Meta ağaç boyu (bina üstü 0)
    H, W = img.shape[:2]
    B = a.boyut
    gx, gy = iz.merc_eksenleri()

    def meta_orani(y, x):  # karenin ızgaradaki karşılığında Meta ağaç oranı
        mx0, mx1 = x0 + x * s, x0 + (x + B) * s
        my0, my1 = y0 - (y + B) * s, y0 - y * s
        j = (gx >= mx0) & (gx < mx1)
        i = (gy >= my0) & (gy < my1)
        return float((meta[np.ix_(i, j)] > 0).mean()) if i.any() and j.any() else 0.0

    rng = np.random.default_rng(24)
    kareler, n_meta = [], a.n // 2
    pay = 200  # kenardan uzak dur (görüntü kenarı, ızgara dışı)
    deneme = 0
    while len(kareler) < a.n and deneme < 20000:
        deneme += 1
        y, x = int(rng.integers(pay, H - B - pay)), int(rng.integers(pay, W - B - pay))
        if any(abs(y - k["y"]) < B and abs(x - k["x"]) < B for k in kareler):
            continue  # örtüşmesin
        parca = img[y:y + B, x:x + B]
        if (parca.max(2) == 0).mean() > 0.01:
            continue
        oran = meta_orani(y, x)
        kume = "meta_agacli" if sum(k["kume"] == "meta_agacli" for k in kareler) < n_meta else "rastgele"
        if kume == "meta_agacli" and oran < 0.15:
            continue
        kareler.append({"ad": f"k{len(kareler) + 1:02d}", "y": y, "x": x, "kume": kume, "meta_orani": round(oran, 3)})

    et = d / "etiket"
    et.mkdir(parents=True, exist_ok=True)
    gomulu = []
    for k in kareler:
        buf = io.BytesIO()
        Image.fromarray(img[k["y"]:k["y"] + B, k["x"]:k["x"] + B]).save(buf, "PNG")
        gomulu.append({**k, "png": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()})
    (et / "kareler.json").write_text(json.dumps({"boyut": B, "s": s, "x0": x0, "y0": y0, "kareler": kareler},
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    sablon = (KOK / "scripts" / "etiket_sablon.html").read_text(encoding="utf-8")
    html = sablon.replace("/*KARELER*/[]", json.dumps(gomulu)).replace("/*BOYUT*/512", str(B))
    (et / "etiket.html").write_text(html, encoding="utf-8")
    print(f"{len(kareler)} kare → {et / 'etiket.html'}")
    for k in kareler:
        print(f"  {k['ad']}: ({k['x']}, {k['y']}) {k['kume']}, Meta ağaç %{100 * k['meta_orani']:.0f}")


if __name__ == "__main__":
    main()
