"""Web uygulaması için veriyi hazırlar: demo/veri/<bolge>.js (+ zemin, ağaç katmanı görselleri ve boy rasterları).

Kullanım:  python scripts/demo_hazirla.py osmaniye

Sayfa çift tıklanarak (file://) da açılabilsin diye veri JSON değil, `window.VERI = {...}` atayan .js dosyalarıdır
(tarayıcılar file:// altında fetch ile JSON okumayı engeller).

Canlı gölge: gölge artık önceden hesaplanmaz; tarayıcı (demo/motor.js) seçilen tarih ve saatte güneş konumunu bulur,
yol örnek noktalarında (graf.py YolAgi.ornek) bina ve ağaç boy rasterları üzerinde ışın kaydırma yapar. Bunun için:
- <bolge>.js: yol ağı, örnek nokta indeksleri, ızgara bilgisi, kaynak listesi
- <bolge>_r_bina.js ve <bolge>_r_<kaynak>.js: boy rasterları, kayıpsız (benzersiz float32 değer paleti + indeks, zlib)
Rasterlar ön-hesapta kullanılanlarla aynıdır (bilgi_<kaynak>.json ayarıyla yeniden üretilen binalar,
agac_yukseklik_<kaynak>.npy); tests/test_golge.py tarayıcı motorunu Python ön-hesabıyla karşılaştırır.
"""
import argparse
import base64
import json
import sys
import zlib
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows konsolu (cp1254) ≥, ² gibi karakterlerde çökmesin
from pathlib import Path

import networkx as nx
import numpy as np
from PIL import Image

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "scripts"))

from datetime import date  # noqa: E402

from golge import veri as gveri  # noqa: E402
from golge.izgara import merc_x, merc_y  # noqa: E402
from golge.graf import yol_agi_kur  # noqa: E402
from sehir_hazirla import BOLGELER  # noqa: E402

ADLAR = {  # kaynak → sayfada görünen ad (sıra = menü sırası)
    "unet_r34": "U-Net (bizim modelimiz)",
    "segformer_b2": "SegFormer (bizim modelimiz)",
    "unet_r34_hibrit": "U-Net + Meta boyu (hibrit)",
    "segformer_b2_hibrit": "SegFormer + Meta boyu (hibrit)",
    "restor_b2": "restor SegFormer (hazır model)",
    "meta": "Meta CHM v2 (hazır harita)",
    "meta_kat5": "Meta + 5 katlı binalar (duyarlılık)",
}
DEMO = ["unet_r34", "segformer_b2", "segformer_b2_hibrit", "restor_b2", "meta"]  # panele sığan varsayılan seçim
KIS_ORNEK = {"osmaniye": [1520, 986]}
ZEMIN_KUCULT = 6  # ortofoto 0.12 m → ~0.71 m/px zemin görseli


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def raster_js(yol: Path, ad: str, a: np.ndarray):
    """Boy rasterını kayıpsız yazar: benzersiz float32 değerler (palet) + her hücrenin palet indeksi (zlib)."""
    pal, idx = np.unique(a.astype(np.float32), return_inverse=True)
    tip = "u8" if len(pal) <= 256 else "u16"
    idx = idx.reshape(a.shape).astype(np.uint8 if tip == "u8" else np.uint16)
    kayit = {"pal": b64(pal.astype(np.float32)), "tip": tip, "veri": base64.b64encode(zlib.compress(idx.tobytes(), 9)).decode()}
    yol.write_text(f"(window.VERI_R = window.VERI_R || {{}})[{json.dumps(ad)}] = {json.dumps(kayit)};\n", encoding="utf-8")
    return yol.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bolge", choices=BOLGELER)
    ap.add_argument("--kaynaklar", nargs="+", default=DEMO, help="demoya girecek ön-hesaplar (sıra ADLAR'dan)")
    a = ap.parse_args()
    iz, d = BOLGELER[a.bolge], KOK / "veri" / a.bolge
    cikti = KOK / "demo" / "veri"
    cikti.mkdir(parents=True, exist_ok=True)

    dosyalar = {p.stem.removeprefix("onhesap_"): p for p in d.glob("onhesap_*.npz")
                if p.stem.removeprefix("onhesap_") in a.kaynaklar}
    sira = [k for k in ADLAR if k in dosyalar] + sorted(k for k in dosyalar if k not in ADLAR)
    assert sira, "önce scripts/sehir_hazirla.py çalıştırılmalı"
    z0 = np.load(dosyalar[sira[0]])
    u, v, L = z0["u"], z0["v"], z0["uzunluk"]
    for k in sira[1:]:  # bütün kaynaklar aynı yol ağını kullanmalı (aynı OSM, aynı bina maskesi)
        z = np.load(dosyalar[k])
        assert np.array_equal(z["u"], u) and np.array_equal(z["v"], v), f"{k}: yol ağı farklı"
        assert str(z["gun"]) == str(z0["gun"]) and z["zaman"].tolist() == z0["zaman"].tolist(), f"{k}: gün/zaman farklı"

    # zemin: ortofoto, Mercator konumu
    r = np.load(d / "ortho.npz")
    s, x0, y0 = float(r["s"]) * ZEMIN_KUCULT, float(r["x0"]), float(r["y0"])
    zemin = Image.fromarray(np.ascontiguousarray(r["a"][::ZEMIN_KUCULT, ::ZEMIN_KUCULT]))
    zemin.save(cikti / f"{a.bolge}_zemin.jpg", quality=82)
    Wz, Hz = zemin.size

    # düğümler: zemin görseli piksel koordinatı; yalnız en büyük bağlı bileşen (graf_kur ile aynı)
    ids = z0["dugum_id"]
    ll = z0["dugum_lonlat"]
    px = (merc_x(ll[:, 0]) - x0) / s
    py = (y0 - merc_y(ll[:, 1])) / s
    # JS Dijkstra çoklu graf kurar, Python graf_kur paralel kenarlardan kısa olanı tutar: paralel kenar varsa rotalar ayrışabilir
    cift = {tuple(sorted(p)) for p in zip(u.tolist(), v.tolist())}
    assert len(cift) == len(u), f"{len(u) - len(cift)} paralel kenar: JS ↔ Python rota eşliği bozulur"
    g = nx.Graph()
    g.add_edges_from(zip(u.tolist(), v.tolist()))
    ana = max(nx.connected_components(g), key=len)
    indeks = {int(n): i for i, n in enumerate(ids)}
    ui = np.array([indeks[int(n)] for n in u], np.uint32)
    vi = np.array([indeks[int(n)] for n in v], np.uint32)
    ana_mi = np.array([int(n) in ana for n in ids], np.uint8)

    gx0, gy0 = (merc_x(iz.lon0) - x0) / s, (y0 - merc_y(iz.lat1)) / s
    ol = iz.mp / iz.k0 / s  # ızgara hücresi → zemin pikseli
    kaynaklar = []
    for k in sira:
        z = np.load(dosyalar[k])
        kaynaklar.append({"ad": k, "etiket": ADLAR.get(k, k)})
        # ağaç katmanı: ızgaradaki ağaç boyu > 0 → yarı saydam yeşil PNG (zemin boyutunda)
        ay = d / f"agac_yukseklik_{k}.npy"
        if not ay.exists():  # duyarlılık varyantları (ör. meta_kat5) aynı ağaçları kullanır
            ay = d / f"agac_yukseklik_{k.removesuffix('_kat5')}.npy"
        if ay.exists():
            m = np.load(ay) > 0
            rgba = np.zeros(m.shape + (4,), np.uint8)
            rgba[m] = (60, 255, 90, 150)
            im = Image.fromarray(rgba)
            # ızgara → zemin piksel konumu (ikisi de Mercator'da eksen hizalı)
            gx0 = (merc_x(iz.lon0) - x0) / s
            gy0 = (y0 - merc_y(iz.lat1)) / s
            ol = iz.mp / iz.k0 / s
            kaynaklar[-1]["agac_png"] = f"veri/{a.bolge}_agac_{k}.png"
            kaynaklar[-1]["agac_kutu"] = [gx0, gy0, m.shape[1] * ol, m.shape[0] * ol]
            im.resize((max(1, round(m.shape[1] * ol)), max(1, round(m.shape[0] * ol))), Image.NEAREST) \
                .save(cikti / f"{a.bolge}_agac_{k}.png", optimize=True)
    kaynaklar.append({"ad": "bina", "etiket": "Yalnız binalar (ağaç yok)"})

    # canlı gölge verisi: binalar (bilgi_<kaynak>.json ayarıyla), ağaç boyları, yol örnek noktaları
    for eski in list(cikti.glob(f"{a.bolge}_r_*.js")) + list((cikti / "golge").glob(f"{a.bolge}_*.png")):
        eski.unlink()  # eski gölge PNG'leri (önceden hesaplanmış katman) artık kullanılmıyor
    dugum, yollar = gveri.osm_ayristir(gveri.osm_indir(iz, d / "osm.json"))
    gba = {int(i): v[0] for i, v in json.loads((d / "gba_boy.json").read_text(encoding="utf-8")).items()}
    ayar = {k: json.loads((d / f"bilgi_{k}.json").read_text(encoding="utf-8")) for k in sira}
    anahtar = {(b.get("kat", 5), bool(b.get("gba"))) for b in ayar.values()}
    assert len(anahtar) == 1, f"kaynaklar farklı bina ayarı kullanıyor: {anahtar} (canlı motor tek bina rasterı bekler)"
    kat, gba_mi = anahtar.pop()
    bina = gveri.bina_rasteri(iz, dugum, yollar, varsayilan_kat=kat, boy_kaynagi=gba if gba_mi else None)
    ag = yol_agi_kur(iz, dugum, yollar, bina)
    assert np.array_equal(ag.u, u) and np.array_equal(ag.v, v), "yol ağı ön-hesaptakinden farklı"
    boyut = raster_js(cikti / f"{a.bolge}_r_bina.js", "bina", bina)
    for kd in kaynaklar:
        k = kd["ad"]
        if k == "bina":
            kd["raster"] = None
            continue
        ay = d / f"agac_yukseklik_{k}.npy"
        if not ay.exists():
            ay = d / f"agac_yukseklik_{k.removesuffix('_kat5')}.npy"
        boyut += raster_js(cikti / f"{a.bolge}_r_{k}.js", k, np.load(ay))
        kd["raster"] = f"veri/{a.bolge}_r_{k}.js"
    print(f"boy rasterları: {boyut >> 10} KB, örnek nokta {len(ag.ornek)}")
    lat, lon = (iz.lat0 + iz.lat1) / 2, (iz.lon0 + iz.lon1) / 2  # onhesap.gunes_tablosu ile aynı nokta
    izgara = {"W": iz.sekil[1], "H": iz.sekil[0], "mp": iz.mp, "lat": lat, "lon": lon,
              "kutu": [gx0, gy0, iz.sekil[1] * ol, iz.sekil[0] * ol],  # ızgaranın zemin görselindeki yeri
              "ornek": base64.b64encode(zlib.compress(ag.ornek.astype(np.uint32).tobytes(), 9)).decode(),
              "baslangic": base64.b64encode(zlib.compress(ag.baslangic.astype(np.uint32).tobytes(), 9)).decode(),
              "n_ornek": len(ag.ornek), "bina": f"veri/{a.bolge}_r_bina.js"}

    # örnek rotalar (canlı demoda tek tıkla): 13:00'te ilk kaynakla güneşte en çok azalan, makul uzunlukta çiftler
    t13 = z0["zaman"].tolist().index("13:00")
    f = z0["tablo"][t13].astype(np.float64) / 255
    G = nx.Graph()
    for e, (a_, b_) in enumerate(zip(ui.tolist(), vi.tolist())):
        if G.has_edge(a_, b_) and G[a_][b_]["l"] <= L[e]:
            continue  # paralel kenarlardan kısa olanı tut (graf_kur ile aynı)
        G.add_edge(a_, b_, l=float(L[e]), c=float(L[e]) * (1 + 3 * f[e]), s=float(L[e]) * f[e])
    ana_i = [i for i in range(len(ids)) if ana_mi[i]]
    rng = np.random.default_rng(5)
    adaylar = []
    for _ in range(400):
        a_, b_ = (int(ana_i[j]) for j in rng.integers(0, len(ana_i), 2))
        if not 1000 < np.hypot(px[a_] - px[b_], py[a_] - py[b_]) * s * iz.k0 < 1800:
            continue
        r1 = nx.shortest_path(G, a_, b_, weight="l")
        r2 = nx.shortest_path(G, a_, b_, weight="c")
        top = lambda r, k: sum(G.edges[u_, v_][k] for u_, v_ in zip(r, r[1:]))
        l1, l2, g1, g2 = top(r1, "l"), top(r2, "l"), top(r1, "s"), top(r2, "s")
        if l2 <= 1.25 * l1:
            adaylar.append((g1 - g2, a_, b_))
    adaylar.sort(reverse=True)
    ornekler, secilen = [], []
    # ilk örnek: modelin gölgeli rotası Meta'nınkinden belirgin farklı olsun (sunumda "model rotayı değiştiriyor")
    if "meta" in dosyalar and sira[0] != "meta":
        fm = np.load(dosyalar["meta"])["tablo"][t13].astype(np.float64) / 255
        Gm = nx.Graph()
        for e, (a_, b_) in enumerate(zip(ui.tolist(), vi.tolist())):
            if Gm.has_edge(a_, b_) and Gm[a_][b_]["l"] <= L[e]:
                continue
            Gm.add_edge(a_, b_, l=float(L[e]), c=float(L[e]) * (1 + 3 * fm[e]))
        for _, a_, b_ in adaylar[:60]:
            r2 = nx.shortest_path(G, a_, b_, weight="c")
            rm = nx.shortest_path(Gm, a_, b_, weight="c")
            k2, km = {frozenset(e) for e in zip(r2, r2[1:])}, {frozenset(e) for e in zip(rm, rm[1:])}
            lk = lambda ks: sum(G.edges[tuple(e)]["l"] for e in ks)
            if lk(k2 & km) / lk(k2 | km) < 0.5:
                secilen.append((a_, b_)); ornekler.append([a_, b_])
                print(f"örnek 1 (model ≠ Meta): {a_}→{b_}, örtüşme %{100 * lk(k2 & km) / lk(k2 | km):.0f}")
                break
    for _, a_, b_ in adaylar:  # birbirinden uzak 3 örnek
        if all(np.hypot(px[a_] - px[x], py[a_] - py[x]) > 400 for x, _ in secilen):
            secilen.append((a_, b_))
            ornekler.append([a_, b_])
        if len(ornekler) == 3:
            break

    # kış örneği: tarayıcı motoruyla 21–24 Aralık 11:00'de, güneş modunda en kısa rotadan en çok ayrışan çift arandı
    # (U-Net, β = 3; en kısa 1538 m → güneşli 1843 m, güneşte 753 → 1550 m). Düğüm sırası ağ değişirse geçersiz kalır.
    kis_ornek = KIS_ORNEK.get(a.bolge)
    if kis_ornek and not all(0 <= i < len(ids) and ana_mi[i] for i in kis_ornek):
        print("uyarı: kış örneği bu ağda geçersiz, atlandı"); kis_ornek = None

    veri = {
        "bolge": a.bolge, "gun": str(z0["gun"]), "zemin": f"veri/{a.bolge}_zemin.jpg", "zemin_boyut": [Wz, Hz],
        "metre_px": s * iz.k0, "izgara": izgara,
        "n_dugum": len(ids), "n_kenar": len(u),
        "dugum_xy": b64(np.stack([px, py], 1).astype(np.float32)), "ana": b64(ana_mi),
        "u": b64(ui), "v": b64(vi), "uzunluk": b64(L.astype(np.float32)),
        "kaynaklar": kaynaklar, "ornekler": ornekler, "kis_ornek": kis_ornek,
    }
    (cikti / f"{a.bolge}.js").write_text("window.VERI = " + json.dumps(veri, ensure_ascii=False) + ";\n",
                                         encoding="utf-8")
    print(f"demo verisi: {cikti / (a.bolge + '.js')} ({(cikti / (a.bolge + '.js')).stat().st_size >> 10} KB), "
          f"kaynaklar: {[k['ad'] for k in kaynaklar]}, zemin {Wz}x{Hz}")


if __name__ == "__main__":
    main()
