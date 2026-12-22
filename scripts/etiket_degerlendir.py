"""Ağaç kaynaklarını Osmaniye el etiketleriyle karşılaştırır (alan uyarlaması kontrolü).

Kullanım:  python scripts/etiket_degerlendir.py osmaniye

Kaynaklar (dosyası olan her biri):
  meta        : Meta+WRI CHM v2, ızgarada boy ≥ 3 m (veri/<bolge>/agac_yukseklik_meta.npy)
  <model>     : kendi/hazır modellerimiz, veri/<bolge>/olasilik_<model>.npz (0.48 m) ve agac_<model>.npy (0.6 m)
  exg         : "yeşilse ağaç" kuralı (2g − r − b > eşik); eşik Colab'da TCD doğrulamasında seçilen (modeller/sonuclar.json)

İki ölçek:
  ince  (etiket çözünürlüğü 0.12 m): her etiket pikselinde kaynağın değeri (en yakın komşu). Saf model başarısı.
  ızgara (0.6 m, gölge hesabının kullandığı): etiketler hücreye alan ortalamasıyla indirgenir; hücre ağaç = etiketli
         alanın ≥ %50'si ağaç. Kaynaklarda bina maskesi uygulanır (hattın gerçekte kullandığı hâl).
Belirsiz (sınıf 3) pikseller ve geçerli alanı < %50 olan hücreler değerlendirme dışıdır.
Güven aralığı: 10 kare üzerinden bootstrap (karelerle yeniden örnekleme, 2000 tekrar), %95.

Ek tablolar:
  yalnız rastgele kareler: karelerin yarısı Meta'nın ağaç gördüğü yerlerden seçildi (Meta lehine seçim yanlılığı);
         rastgele 5 kare ayrıca raporlanır.
  belirsiz duyarlılığı (ince ölçek): sınıf 3 pikseller hep ağaç / hep arka plan sayılınca IoU (iki sabit varsayım) ve
         gerçek alt-üst sınır: en kötü (tahmin ağaç → arka plan, tahmin arka plan → ağaç) ve en iyi (tahmine uyan) etiket.
"""
import argparse
import json
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows konsolu (cp1254) ≥, ² gibi karakterlerde çökmesin
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "scripts"))

from golge.ortho import _sat_oku  # noqa: E402
from sehir_hazirla import BOLGELER  # noqa: E402


def rle_ac(r, B):
    return np.repeat(np.array(r[0::2], np.uint8), np.array(r[1::2])).reshape(B, B)


def exg(rgb):
    x = rgb.astype(np.float32)
    s = x.sum(2) + 1e-3
    return (2 * x[..., 1] - x[..., 0] - x[..., 2]) / s


def alan_ortalamasi(ince, x0, y0, s, xs, ys, yar):
    """ince raster (sol üst köşe x0, y0; Mercator s m/px) → verilen hücre merkezlerinde (xs, ys) alan ortalaması."""
    H, W = ince.shape
    ig = np.zeros((H + 1, W + 1), np.float64)
    ig[1:, 1:] = ince.astype(np.float64).cumsum(0).cumsum(1)
    v0, v1 = (xs - yar - x0) / s, (xs + yar - x0) / s
    u0, u1 = (y0 - ys - yar) / s, (y0 - ys + yar) / s
    t = _sat_oku(ig, u1, v1) - _sat_oku(ig, u0, v1) - _sat_oku(ig, u1, v0) + _sat_oku(ig, u0, v0)
    return t / ((u1 - u0)[:, None] * (v1 - v0)[None, :])


def olcutler(c):
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"IoU": tp / (tp + fp + fn), "F1": 2 * tp / (2 * tp + fp + fn), "kesinlik": tp / (tp + fp),
                "duyarlilik": tp / (tp + fn)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bolge", choices=BOLGELER)
    a = ap.parse_args()
    iz, d = BOLGELER[a.bolge], KOK / "veri" / a.bolge
    et = json.loads((d / "etiket" / "etiketler.json").read_text(encoding="utf-8"))
    B = et["boyut"]
    r = np.load(d / "ortho.npz")
    img, s, X0, Y0 = r["a"], float(r["s"]), float(r["x0"]), float(r["y0"])
    bina = np.load(d / "bina.npy").astype(np.float32) > 0
    gx, gy = iz.merc_eksenleri()
    gs = iz.mp / iz.k0  # ızgara hücresi (Mercator m)

    # --- kaynaklar: ince örnekleyici (ortofoto satır/sütun → değer) ve ızgara maskesi
    kaynak = {}
    meta = np.load(d / "agac_yukseklik_meta.npy").astype(np.float32) > 0

    def izgaradan(maske):
        def f(R, C):  # ortofoto piksel indisleri → ızgara hücresi
            mx, my = X0 + (C + 0.5) * s, Y0 - (R + 0.5) * s
            j = np.clip(np.round((mx - gx[0]) / gs).astype(int), 0, len(gx) - 1)
            i = np.clip(np.round((gy[0] - my) / gs).astype(int), 0, len(gy) - 1)
            return maske[i, j]
        return f

    # ince ölçek: ham CHM (≥3 m, bina maskesiz; diğer kaynaklar gibi saf); ızgara ölçek: hattın kullandığı bina maskeli hâl
    chm = np.load(d / "chm_v2.npz")
    ca, cs, cx0, cy0 = chm["a"], float(chm["s"]), float(chm["x0"]), float(chm["y0"])

    def meta_ince(R, C):
        mx, my = X0 + (C + 0.5) * s, Y0 - (R + 0.5) * s
        i = np.clip(((cy0 - my) / cs).astype(int), 0, ca.shape[0] - 1)
        j = np.clip(((mx - cx0) / cs).astype(int), 0, ca.shape[1] - 1)
        return ca[i, j] >= 3.0

    kaynak["Meta CHM v2"] = (meta_ince, meta)
    sonuc_json = KOK / "modeller" / "sonuclar.json"
    exg_esik = json.loads(sonuc_json.read_text(encoding="utf-8")).get("exg_esik") if sonuc_json.exists() else None
    for o in sorted(d.glob("olasilik_*.npz")):
        ad = o.stem.removeprefix("olasilik_")
        z = np.load(o)
        k = int(round(float(z["s"]) / s))
        p = z["a"]
        izg = np.load(d / f"agac_{ad}.npy") >= 0.5
        kaynak[ad] = ((lambda R, C, p=p, k=k: p[np.minimum(R // k, p.shape[0] - 1), np.minimum(C // k, p.shape[1] - 1)]
                       >= 128), izg & ~bina)

    # --- etiketleri ve tahminleri karelerde topla
    kareler = et["kareler"]
    ince_say = {ad: np.zeros((len(kareler), 3, 3)) for ad in kaynak}  # [kare, sınıf(tümü/yeşil/yapraksız), tp/fp/fn]
    izg_say = {ad: np.zeros((len(kareler), 3, 3)) for ad in kaynak}
    if exg_esik is not None:
        ince_say["ExG kuralı"] = np.zeros((len(kareler), 3, 3))
        izg_say["ExG kuralı"] = np.zeros((len(kareler), 3, 3))
    belirsiz = {ad: np.zeros((len(kareler), 2)) for ad in ince_say}  # [kare, (tahmin ağaç, tahmin arka plan)]
    hucre_sayisi = 0
    for n, k in enumerate(kareler):
        m = rle_ac(k["rle"], B)
        y, x = k["y"], k["x"]
        R, C = np.mgrid[y:y + B, x:x + B]
        gecerli = m != 3
        agac = (m == 1) | (m == 2)
        tahminler = {ad: f(R, C) for ad, (f, _) in kaynak.items()}
        if exg_esik is not None:
            tahminler["ExG kuralı"] = exg(img[y:y + B, x:x + B]) > exg_esik
        for ad, t in tahminler.items():
            for c, sinif in enumerate((agac, m == 1, m == 2)):
                g = gecerli
                fp = (t & ~agac & g).sum() if c == 0 else np.nan  # sınıf satırlarında yalnız duyarlılık anlamlı
                ince_say[ad][n, c] = [(t & sinif & g).sum(), fp, (~t & sinif & g).sum()]
            belirsiz[ad][n] = [(t & ~gecerli).sum(), (~t & ~gecerli).sum()]

        # ızgara: hücreleri tamamen kare içinde olanlar
        x0p, y0p = X0 + x * s, Y0 - y * s
        jj = np.where((gx - gs / 2 >= x0p) & (gx + gs / 2 <= x0p + B * s))[0]
        ii = np.where((gy + gs / 2 <= y0p) & (gy - gs / 2 >= y0p - B * s))[0]
        oran = {ad_: alan_ortalamasi(v.astype(np.float32), x0p, y0p, s, gx[jj], gy[ii], gs / 2)
                for ad_, v in (("gec", gecerli), ("agac", agac & gecerli), ("yes", (m == 1)), ("yap", (m == 2)))}
        h_gec = oran["gec"] >= 0.5
        h_agac = (oran["agac"] >= 0.5 * oran["gec"]) & h_gec
        h_yes = h_agac & (oran["yes"] >= oran["yap"])
        h_yap = h_agac & (oran["yap"] > oran["yes"])
        hucre_sayisi += h_gec.sum()
        izg_tahmin = {ad: v[np.ix_(ii, jj)] for ad, (_, v) in kaynak.items()}
        if exg_esik is not None:
            e = (exg(img[y:y + B, x:x + B]) > exg_esik).astype(np.float32)
            izg_tahmin["ExG kuralı"] = (alan_ortalamasi(e, x0p, y0p, s, gx[jj], gy[ii], gs / 2) >= 0.5) \
                & ~bina[np.ix_(ii, jj)]
        for ad, t in izg_tahmin.items():
            for c, sinif in enumerate((h_agac, h_yes, h_yap)):
                fp = (t & ~h_agac & h_gec).sum() if c == 0 else np.nan
                izg_say[ad][n, c] = [(t & sinif & h_gec).sum(), fp, (~t & sinif & h_gec).sum()]

    # --- tablo + bootstrap
    rng = np.random.default_rng(0)
    satirlar, ozet = [], {}
    rastgele = np.array([k.get("kume") == "rastgele" for k in kareler])
    gruplar = [("ince (0.12 m)", ince_say, np.ones(len(kareler), bool)),
               ("ızgara (0.6 m, bina maskeli)", izg_say, np.ones(len(kareler), bool))]
    if 0 < rastgele.sum() < len(kareler):
        gruplar += [(f"yalnız rastgele {rastgele.sum()} kare — ince (0.12 m)", ince_say, rastgele),
                    (f"yalnız rastgele {rastgele.sum()} kare — ızgara (0.6 m, bina maskeli)", izg_say, rastgele)]
    for olcek, say, sec in gruplar:
        orn = rng.integers(0, sec.sum(), (2000, sec.sum()))
        satirlar += [f"\n**{olcek}**\n", "| Kaynak | IoU [%95 GA] | F1 | Kesinlik | Duyarlılık | Yeşil duyarlılık | Yapraksız duyarlılık |",
                     "|---|---|---|---|---|---|---|"]
        for ad, c in say.items():
            c = c[sec]
            top = olcutler(c.sum(0))
            boot = olcutler(c[orn].sum(1))["IoU"][:, 0]
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            satirlar.append(f"| {ad} | {top['IoU'][0]:.3f} [{lo:.2f}–{hi:.2f}] | {top['F1'][0]:.3f} | "
                            f"{top['kesinlik'][0]:.3f} | {top['duyarlilik'][0]:.3f} | {top['duyarlilik'][1]:.3f} | "
                            f"{top['duyarlilik'][2]:.3f} |")
            ozet.setdefault(olcek, {})[ad] = {"IoU": float(top["IoU"][0]), "IoU_GA": [float(lo), float(hi)],
                                              "F1": float(top["F1"][0]), "kesinlik": float(top["kesinlik"][0]),
                                              "duyarlilik": float(top["duyarlilik"][0]),
                                              "yesil_duyarlilik": float(top["duyarlilik"][1]),
                                              "yapraksiz_duyarlilik": float(top["duyarlilik"][2])}

    # belirsiz pikseller (sınıf 3): hep ağaç / hep arka plan sayılırsa ince IoU
    satirlar += [f"\n**belirsiz piksel duyarlılığı — ince (0.12 m), {len(kareler)} kare**\n",
                 "| Kaynak | IoU (belirsiz hariç) | belirsiz = ağaç | belirsiz = arka plan | alt sınır | üst sınır |",
                 "|---|---|---|---|---|---|"]
    for ad, c in ince_say.items():
        tp, fp, fn = c[:, 0].sum(0)
        bt, ba = belirsiz[ad].sum(0)
        i0, i_agac, i_arka = tp / (tp + fp + fn), (tp + bt) / (tp + fp + fn + bt + ba), tp / (tp + fp + fn + bt)
        alt, ust = tp / (tp + fp + fn + bt + ba), (tp + bt) / (tp + fp + fn + bt)  # her belirsiz piksel en kötü / en iyi
        satirlar.append(f"| {ad} | {i0:.3f} | {i_agac:.3f} | {i_arka:.3f} | {alt:.3f} | {ust:.3f} |")
        ozet.setdefault("belirsiz_duyarlilik", {})[ad] = {"belirsiz_agac": float(i_agac), "belirsiz_arka": float(i_arka),
                                                          "alt": float(alt), "ust": float(ust)}
    bas = (f"{a.bolge.capitalize()} el etiketi: {len(kareler)} kare × {B}² px (0.12 m), değerlendirilen ızgara hücresi {hucre_sayisi}. "
           f"ExG eşiği: {exg_esik if exg_esik is not None else 'yok (modeller/sonuclar.json gelmedi)'}.")
    metin = bas + "\n" + "\n".join(satirlar)
    print(metin)
    (KOK / "notlar" / f"{a.bolge}_degerlendirme.md").write_text(
        f"# {a.bolge.capitalize()} el etiketi değerlendirmesi\n\n" + metin + "\n", encoding="utf-8")
    (d / "degerlendirme.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
