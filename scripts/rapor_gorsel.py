"""Rapor ve sunum görselleri: Osmaniye el etiketi karelerinde kaynak karşılaştırması ve doğrulama IoU eğrisi.
Kullanım:  python scripts/rapor_gorsel.py osmaniye [--kareler k05 k08]
Çıktılar (notlar/gorseller/):
  rapor_karsilastirma.png : her kare için ortofoto · el etiketi · U-Net · SegFormer · Meta CHM v2 (tahmin yeşil)
  rapor_dogrulama.png     : OAM-TCD doğrulama IoU'su (iterasyona göre). Eğitim kaybı paneli tek batch'in kaybı olduğu
                            için (zikzak) bilerek çizilmez.
"""
import argparse
import json
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "scripts"))
from etiket_degerlendir import rle_ac  # noqa: E402

YESIL = np.array([34, 197, 94]) / 255
MOR = np.array([217, 70, 239]) / 255
GRI = np.array([148, 163, 184]) / 255


def bindir(rgb, maske, renk, alfa=0.6):
    o = rgb.astype(np.float32) / 255
    o[maske] = (1 - alfa) * o[maske] + alfa * renk
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bolge")
    ap.add_argument("--kareler", nargs="+", default=["k05", "k08"])
    a = ap.parse_args()
    d = KOK / "veri" / a.bolge
    cikti = KOK / "notlar" / "gorseller"
    et = json.loads((d / "etiket" / "etiketler.json").read_text(encoding="utf-8"))
    B = et["boyut"]
    r = np.load(d / "ortho.npz")
    img, s, X0, Y0 = r["a"], float(r["s"]), float(r["x0"]), float(r["y0"])
    chm = np.load(d / "chm_v2.npz")
    ca, cs, cx0, cy0 = chm["a"], float(chm["s"]), float(chm["x0"]), float(chm["y0"])

    def model(ad):
        z = np.load(d / f"olasilik_{ad}.npz")
        k, p = int(round(float(z["s"]) / s)), z["a"]
        return lambda R, C: p[np.minimum(R // k, p.shape[0] - 1), np.minimum(C // k, p.shape[1] - 1)] >= 128

    def meta(R, C):  # etiket_degerlendir ile aynı: ham CHM ≥ 3 m
        mx, my = X0 + (C + 0.5) * s, Y0 - (R + 0.5) * s
        i = np.clip(((cy0 - my) / cs).astype(int), 0, ca.shape[0] - 1)
        j = np.clip(((mx - cx0) / cs).astype(int), 0, ca.shape[1] - 1)
        return ca[i, j] >= 3.0

    kaynaklar = [("U-Net (bizim)", model("unet_r34")), ("SegFormer (bizim)", model("segformer_b2")),
                 ("Meta CHM v2", meta)]
    kareler = {k["ad"]: k for k in et["kareler"]}
    fig, eks = plt.subplots(len(a.kareler), 5, figsize=(15, 3.15 * len(a.kareler)))
    eks = np.atleast_2d(eks)
    for satir, ad in enumerate(a.kareler):
        k = kareler[ad]
        y, x = k["y"], k["x"]
        rgb = img[y:y + B, x:x + B, :3]
        m = rle_ac(k["rle"], B)
        R, C = np.mgrid[y:y + B, x:x + B]
        et_img = bindir(rgb, m == 1, YESIL)
        et_img = bindir((et_img * 255).astype(np.uint8), m == 2, MOR)
        et_img = bindir((et_img * 255).astype(np.uint8), m == 3, GRI, 0.5)
        paneller = [("ortofoto", rgb / 255), ("el etiketi", et_img)]
        agac, gecerli = (m == 1) | (m == 2), m != 3
        for isim, f in kaynaklar:
            t = f(R, C)
            tp, fp, fn = (t & agac & gecerli).sum(), (t & ~agac & gecerli).sum(), (~t & agac & gecerli).sum()
            paneller.append((f"{isim} · IoU {tp / max(tp + fp + fn, 1):.2f}", bindir(rgb, t, YESIL)))
        for sutun, (baslik, p) in enumerate(paneller):
            e = eks[satir, sutun]
            e.imshow(p)
            e.set_title(baslik if sutun else f"{ad} ({'rastgele' if k['kume'] == 'rastgele' else 'Meta-ağaçlı'}) · ortofoto",
                        fontsize=11)
            e.axis("off")
    fig.text(0.5, 0.005, "El etiketi: yeşil = yapraklı ağaç, mor = yapraksız ağaç, gri = belirsiz (değerlendirme dışı). "
             "Tahminler yeşil. Kare 512 px ≈ 61 m.", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(cikti / "rapor_karsilastirma.png", dpi=130)
    print("kaydedildi:", cikti / "rapor_karsilastirma.png")

    j = json.loads((KOK / "modeller" / "sonuclar.json").read_text(encoding="utf-8"))
    fig, e = plt.subplots(figsize=(5.2, 3.1))
    for ad, etiket, renk in (("unet_r34", "U-Net-R34", "#2563eb"), ("segformer_b2", "SegFormer-B2", "#ea580c")):
        g = j["gecmis"][ad]
        e.plot([x["it"] for x in g], [x["IoU"] for x in g], "o-", ms=4, color=renk, label=etiket)
    e.set_xlabel("iterasyon")
    e.set_ylabel("doğrulama IoU")
    e.set_ylim(0.45, 0.8)
    e.grid(alpha=0.3)
    e.legend(loc="lower right", fontsize=9)
    e.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(cikti / "rapor_dogrulama.png", dpi=160)
    print("kaydedildi:", cikti / "rapor_dogrulama.png")


if __name__ == "__main__":
    main()
