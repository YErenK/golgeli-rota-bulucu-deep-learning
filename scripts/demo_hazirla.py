"""Statik demo sayfası için veriyi hazırlar: demo/veri/<bolge>.js (+ zemin ve ağaç katmanı görselleri).

Kullanım:  python scripts/demo_hazirla.py osmaniye

Sayfa çift tıklanarak (file://) açılabilsin diye veri JSON değil, `window.VERI = {...}` atayan bir .js dosyasıdır
(tarayıcılar file:// altında fetch ile JSON okumayı engeller). Bulunan her onhesap_<kaynak>.npz bir "ağaç kaynağı"
olarak eklenir; ayrıca yalnız bina gölgesi (tablo_bina) "yalnız binalar" olarak eklenir.

Gölge katmanı: her kaynak ve her zaman adımı için zemindeki gölge (bina + ağaç, çatı/taç hariç) 1.2 m çözünürlükte
iki renkli PNG olarak demo/veri/golge/ altına yazılır (kaynak başına ~3 MB); sayfa bunları yalnız katman açılınca yükler.
Binalar kaynağın bilgi_<kaynak>.json ayarıyla (GBA / sabit kat) yeniden rasterlenir, böylece duyarlılık varyantı kendi
binalarıyla gölgelenir. `--golgesiz` bu adımı atlar.
"""
import argparse
import base64
import json
import sys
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
from golge.golge import golge_maskesi  # noqa: E402
from golge.gunes import gunes_konumu  # noqa: E402
from golge.izgara import merc_x, merc_y  # noqa: E402
from golge.onhesap import zamanlar  # noqa: E402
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
ZEMIN_KUCULT = 6  # ortofoto 0.12 m → ~0.71 m/px zemin görseli


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def golge_kareleri(iz, bina, agac, gun, zaman, hedef, onek):
    """Her zaman adımında zemin gölgesi → onek_<i>.png (2×2 blok çoğunluğu, 1 bit palet, 0 = saydam).
    Ön-hesapla aynı güneş konumu ve gölge fonksiyonu kullanılır. Döner: PNG'nin ızgara hücresi cinsinden boyutu."""
    lat, lon = (iz.lat0 + iz.lat1) / 2, (iz.lon0 + iz.lon1) / 2
    ts = zamanlar(gun)
    assert [t.strftime("%H:%M") for t in ts] == zaman, "ön-hesap zamanları farklı"
    zemin = (bina <= 0) & (agac <= 0)
    H, W = (bina.shape[0] // 2) * 2, (bina.shape[1] // 2) * 2
    for i, t in enumerate(ts):
        el, az = gunes_konumu(t, lat, lon)
        g = golge_maskesi(bina, el, az, iz.mp)
        if agac.max() > 0:
            g |= golge_maskesi(agac, el, az, iz.mp)
        g = (g & zemin)[:H, :W].reshape(H // 2, 2, W // 2, 2).mean((1, 3)) >= 0.5
        im = Image.fromarray(g.astype(np.uint8), "P")
        im.putpalette([0, 0, 0, 37, 99, 235])
        im.save(hedef / f"{onek}_{i}.png", optimize=True, transparency=0, bits=1)
    return W, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bolge", choices=BOLGELER)
    ap.add_argument("--golgesiz", action="store_true", help="gölge katmanı PNG'lerini üretme")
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

    kaynaklar = []
    for k in sira:
        z = np.load(dosyalar[k])
        kaynaklar.append({"ad": k, "etiket": ADLAR.get(k, k), "tablo": b64(z["tablo"])})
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
    kaynaklar.append({"ad": "bina", "etiket": "Yalnız binalar (ağaç yok)", "tablo": b64(z0["tablo_bina"])})

    # gölge katmanı (kaynak × zaman PNG)
    gdir = cikti / "golge"
    gx0, gy0 = (merc_x(iz.lon0) - x0) / s, (y0 - merc_y(iz.lat1)) / s
    ol = iz.mp / iz.k0 / s
    W2, H2 = (iz.sekil[1] // 2) * 2, (iz.sekil[0] // 2) * 2   # golge_kareleri'nin kırptığı boyut
    T = len(z0["zaman"])
    if a.golgesiz:  # yeniden üretme; daha önce üretilmiş tam takım varsa onu kullan
        for kd in kaynaklar:
            if all((gdir / f"{a.bolge}_{kd['ad']}_{i}.png").exists() for i in range(T)):
                kd["golge_png"] = f"veri/golge/{a.bolge}_{kd['ad']}_{{i}}.png"
                kd["golge_kutu"] = [gx0, gy0, W2 * ol, H2 * ol]
            else:
                print(f"uyarı: {kd['ad']} için gölge PNG'leri yok (--golgesiz olmadan çalıştır)")
    else:
        gdir.mkdir(exist_ok=True)
        for eski in gdir.glob(f"{a.bolge}_*.png"):
            eski.unlink()
        dugum, yollar = gveri.osm_ayristir(gveri.osm_indir(iz, d / "osm.json"))
        gba = None
        bina_onbellek = {}

        def bina_of(k):
            b = json.loads((d / f"bilgi_{k}.json").read_text(encoding="utf-8"))
            anahtar = (b.get("kat", 5), bool(b.get("gba")))
            if anahtar not in bina_onbellek:
                nonlocal gba
                if anahtar[1] and gba is None:
                    gba = {int(i): v[0] for i, v in json.loads((d / "gba_boy.json").read_text(encoding="utf-8")).items()}
                bina_onbellek[anahtar] = gveri.bina_rasteri(iz, dugum, yollar, varsayilan_kat=anahtar[0],
                                                            boy_kaynagi=gba if anahtar[1] else None)
            return bina_onbellek[anahtar]

        gun = date.fromisoformat(str(z0["gun"]))
        zaman = z0["zaman"].tolist()
        for kd in kaynaklar:
            k = kd["ad"]
            if k == "bina":
                bn, ag_ = bina_of(sira[0]), np.zeros(iz.sekil, np.float32)
            else:
                bn = bina_of(k)
                ay = d / f"agac_yukseklik_{k}.npy"
                if not ay.exists():
                    ay = d / f"agac_yukseklik_{k.removesuffix('_kat5')}.npy"
                ag_ = np.load(ay).astype(np.float32)
            assert golge_kareleri(iz, bn, ag_, gun, zaman, gdir, f"{a.bolge}_{k}") == (W2, H2)
            kd["golge_png"] = f"veri/golge/{a.bolge}_{k}_{{i}}.png"
            kd["golge_kutu"] = [gx0, gy0, W2 * ol, H2 * ol]
            print(f"gölge katmanı: {k} ({sum(p.stat().st_size for p in gdir.glob(f'{a.bolge}_{k}_*.png')) >> 10} KB)")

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

    veri = {
        "bolge": a.bolge, "gun": str(z0["gun"]), "zemin": f"veri/{a.bolge}_zemin.jpg", "zemin_boyut": [Wz, Hz],
        "metre_px": s * iz.k0, "zaman": z0["zaman"].tolist(),
        "gunes": z0["acilar"].round(1).tolist(),  # [yükseklik°, azimut°] (onhesap derece tutar)
        "n_dugum": len(ids), "n_kenar": len(u),
        "dugum_xy": b64(np.stack([px, py], 1).astype(np.float32)), "ana": b64(ana_mi),
        "u": b64(ui), "v": b64(vi), "uzunluk": b64(L.astype(np.float32)),
        "kaynaklar": kaynaklar, "ornekler": ornekler,
    }
    (cikti / f"{a.bolge}.js").write_text("window.VERI = " + json.dumps(veri, ensure_ascii=False) + ";\n",
                                         encoding="utf-8")
    print(f"demo verisi: {cikti / (a.bolge + '.js')} ({(cikti / (a.bolge + '.js')).stat().st_size >> 10} KB), "
          f"kaynaklar: {[k['ad'] for k in kaynaklar]}, zemin {Wz}x{Hz}")


if __name__ == "__main__":
    main()
