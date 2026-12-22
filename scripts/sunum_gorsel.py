"""Sunumun "aynı sokakta beş adım" görselleri: aynı ~140 m'lik kare için
ortofoto → ağaç maskesi (U-Net) → yükseklik haritası → gölge (15 Temmuz 17:00) → yol parçalarının güneş payı.

Kullanım:  python scripts/sunum_gorsel.py osmaniye
Çıktı: notlar/gorseller/adim_1_ortofoto.jpg … adim_5_rota.jpg (her biri 640×640)
"""
import argparse
import json
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "scripts"))
from golge import veri as gveri  # noqa: E402
from golge.golge import golge_maskesi  # noqa: E402
from golge.graf import yol_agi_kur  # noqa: E402
from golge.gunes import gunes_konumu  # noqa: E402
from golge.izgara import merc_x, merc_y  # noqa: E402
from sehir_hazirla import BOLGELER  # noqa: E402

BOYUT = 640


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bolge")
    ap.add_argument("--kaynak", default="unet_r34")
    ap.add_argument("--hucre", type=int, default=230, help="kare kenarı (0.6 m'lik hücre)")
    ap.add_argument("--merkez", type=int, nargs=2, default=None, help="kare merkezi (satır sütun); yoksa otomatik seçilir")
    a = ap.parse_args()
    iz, d = BOLGELER[a.bolge], KOK / "veri" / a.bolge
    cikti = KOK / "notlar" / "gorseller"

    dugum, yollar = gveri.osm_ayristir(gveri.osm_indir(iz, d / "osm.json"))
    gba = {int(k): v[0] for k, v in json.loads((d / "gba_boy.json").read_text(encoding="utf-8")).items()}
    bina = gveri.bina_rasteri(iz, dugum, yollar, varsayilan_kat=5, boy_kaynagi=gba)
    agac = np.load(d / f"agac_yukseklik_{a.kaynak}.npy").astype(np.float32)
    H, W = bina.shape
    n = a.hucre
    if a.merkez:
        r0, c0 = a.merkez[0] - n // 2, a.merkez[1] - n // 2
    else:  # ağaç %15–30, bina %25–50 olan ve merkeze en yakın kare
        aday = []
        for r in range(0, H - n, 40):
            for c in range(0, W - n, 40):
                fa, fb = (agac[r:r + n, c:c + n] > 0).mean(), (bina[r:r + n, c:c + n] > 0).mean()
                if 0.15 < fa < 0.30 and 0.25 < fb < 0.5:
                    aday.append(((r + n / 2 - H / 2) ** 2 + (c + n / 2 - W / 2) ** 2, r, c))
        _, r0, c0 = min(aday)
    print(f"kare: satır {r0}, sütun {c0}, {n} hücre = {n * iz.mp:.0f} m")
    sl = np.s_[r0:r0 + n, c0:c0 + n]

    # 1) ortofoto: ızgara kutusunun ortofoto pikselleri
    o = np.load(d / "ortho.npz")
    s, x0, y0 = float(o["s"]), float(o["x0"]), float(o["y0"])
    olc = iz.mp / iz.k0 / s
    ox = (merc_x(iz.lon0) - x0) / s + c0 * olc
    oy = (y0 - merc_y(iz.lat1)) / s + r0 * olc
    orto = Image.fromarray(o["a"][int(oy):int(oy + n * olc), int(ox):int(ox + n * olc)]).resize((BOYUT, BOYUT), Image.LANCZOS)
    orto.save(cikti / "adim_1_ortofoto.jpg", quality=88)
    zemin = np.asarray(orto).astype(np.float32) / 255
    buyut = lambda m: np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((BOYUT, BOYUT), Image.NEAREST)) > 127

    def bindir(maske, renk, alfa, karart=0.0):
        z = zemin * (1 - karart)
        z[maske] = (1 - alfa) * z[maske] + alfa * np.array(renk) / 255
        return Image.fromarray((z * 255).clip(0, 255).astype(np.uint8))

    # 2) ağaç maskesi
    bindir(buyut(agac[sl] > 0), (34, 197, 94), 0.72, 0.15).save(cikti / "adim_2_maske.jpg", quality=88)

    # 3) yükseklik haritası: bina gri tonları, ağaç yeşil; zemin koyu
    yuk = np.zeros((n, n, 3), np.float32) + np.array([15, 23, 42]) / 255
    b, t = bina[sl], agac[sl]
    gb = np.clip(b / 20, 0, 1)[..., None]
    yuk = np.where((b > 0)[..., None], (0.35 + 0.65 * gb) * np.array([1.0, 0.75, 0.45]), yuk)
    yuk = np.where((t > 0)[..., None], np.array([34, 197, 94]) / 255 * (0.6 + 0.4 * np.clip(t / 12, 0, 1))[..., None], yuk)
    Image.fromarray((yuk * 255).astype(np.uint8)).resize((BOYUT, BOYUT), Image.NEAREST).save(cikti / "adim_3_yukseklik.png")

    # 4) gölge (15 Temmuz 17:00), bütün ızgarada hesaplanıp kesilir (kare dışından gelen gölgeler de girsin)
    lat, lon = (iz.lat0 + iz.lat1) / 2, (iz.lon0 + iz.lon1) / 2
    el, az = gunes_konumu(datetime(2026, 7, 15, 17, 0), lat, lon)
    g = golge_maskesi(bina, el, az, iz.mp) | golge_maskesi(agac, el, az, iz.mp)
    zem = (bina[sl] <= 0) & (agac[sl] <= 0)
    bindir(buyut(g[sl] & zem), (37, 99, 235), 0.55, 0.1).save(cikti / "adim_4_golge.jpg", quality=88)

    # 5) yol parçaları güneş payına göre (mavi gölge → turuncu güneş), karartılmış zemin üstünde
    ag = yol_agi_kur(iz, dugum, yollar, bina)
    f = ag.gunes_orani(g)
    im = bindir(buyut(g[sl] & zem), (37, 99, 235), 0.3, 0.4)
    dr = ImageDraw.Draw(im)
    ol = BOYUT / n
    A, Bm, Ma = np.array([37, 99, 235]), np.array([245, 158, 11]), np.array([148, 163, 184])
    for u, v, fe in zip(ag.u.tolist(), ag.v.tolist(), f.tolist()):
        (xa, ya), (xb, yb) = ag.dugum_xy[u], ag.dugum_xy[v]
        p = [((xa - c0) * ol, (ya - r0) * ol), ((xb - c0) * ol, (yb - r0) * ol)]
        if all(x < -50 or x > BOYUT + 50 for x, _ in p) or all(y < -50 or y > BOYUT + 50 for _, y in p):
            continue
        renk = A + (Ma - A) * fe * 2 if fe < 0.5 else Ma + (Bm - Ma) * (fe - 0.5) * 2
        dr.line(p, fill=(15, 23, 42), width=15)   # koyu hale
        dr.line(p, fill=tuple(int(x) for x in renk), width=10)
    im.save(cikti / "adim_5_rota.jpg", quality=88)
    print("yazıldı:", ", ".join(f"adim_{i}" for i in range(1, 6)))


if __name__ == "__main__":
    main()
