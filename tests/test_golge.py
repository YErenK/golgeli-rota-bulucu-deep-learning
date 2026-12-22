"""Güneş, gölge ve graf modülleri için temel testler.  Çalıştırma:  python -m pytest tests  (ya da python tests/test_golge.py)"""
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from golge.golge import golge_maskesi  # noqa: E402
from golge.graf import graf_kur, rota, YolAgi  # noqa: E402
from golge.gunes import golge_boyu, gunes_konumu  # noqa: E402

ESK = (39.772, 30.5175)


def test_gunes_ogle_eskisehir():
    # Bağımsız kaynak: 15 Temmuz 2026 Eskişehir güneş öğlesi 13:03 (TSİ). Öğlede azimut ~180° (güney), yükseklik en büyük.
    el, az = gunes_konumu(datetime(2026, 7, 15, 13, 3), *ESK)
    assert abs(math.degrees(az) - 180) < 2
    # Öğle yüksekliği = 90 − enlem + deklinasyon(≈21.5°) ≈ 71.7°
    assert abs(math.degrees(el) - 71.7) < 1.0


def test_gunes_batis_eskisehir():
    # Gün batımı 20:25 (TSİ): yükseklik ~0 (kırılma yüzünden geometrik merkez biraz altta), yön batı-kuzeybatı
    el, az = gunes_konumu(datetime(2026, 7, 15, 20, 25), *ESK)
    assert -1.5 < math.degrees(el) < 0.5
    assert 290 < math.degrees(az) < 310


def test_golge_boyu():
    assert abs(golge_boyu(10, math.radians(45)) - 10) < 1e-9
    assert golge_boyu(10, -0.1) == math.inf


def test_golge_yonu_ve_boyu():
    # 10 m'lik tek bir kule, güneş tam güneyde (azimut 180°) ve 45°: gölge kuzeye 10 m düşmeli
    mp = 1.0
    h = np.zeros((60, 60), np.float32)
    h[40, 30] = 10
    g = golge_maskesi(h, math.radians(45), math.radians(180), mp)
    assert g[35, 30] and g[31, 30]          # kuzeyde (y küçük) gölge var
    assert not g[45, 30]                     # güneyde yok
    assert not g[25, 30]                     # 15 m kuzeyde yok (gölge 10 m)


def test_golge_dort_yon_ve_capraz():
    # Gölge güneşin TERS yönüne düşer. (azimut, gölgenin düştüğü komşu (dy, dx))
    h = np.zeros((41, 41), np.float32)
    h[20, 20] = 10
    for az, (dy, dx) in ((0, (5, 0)), (90, (0, -5)), (180, (-5, 0)), (270, (0, 5)), (135, (-4, -4))):
        g = golge_maskesi(h, math.radians(45), math.radians(az), 1.0)
        assert g[20 + dy, 20 + dx], az            # ters yönde gölge
        assert not g[20 - dy, 20 - dx], az        # güneş tarafında yok


def test_golge_izgaradan_tasan_uzun_golge_cokmez():
    h = np.zeros((8, 8), np.float32)
    h[4, 4] = 100  # gölge ~100/tan(5°) m, ızgara 8 m
    g = golge_maskesi(h, math.radians(5), math.radians(200), 1.0)
    assert g.shape == (8, 8) and g[0, 5]  # güneş güney-güneybatıda, gölge kuzey-kuzeydoğuya (yukarı, biraz sağa)


def test_yol_agi_bina_disina_ceker_ve_gunes_orani():
    from golge.graf import yol_agi_kur
    from golge.izgara import Izgara
    iz = Izgara(39.0, 30.0, 39.0005, 30.0006, mp=1.0)    # ~52 × 55 piksel
    H, W = iz.sekil
    y = H // 2
    lon_a, lat = iz.lonlat(5, y)
    lon_b, _ = iz.lonlat(W - 6, y)
    dugum = {1: (float(lon_a), float(lat)), 2: (float(lon_b), float(lat))}
    yollar = [{"id": 10, "nodes": [1, 2], "tags": {"highway": "residential"}}]
    bina = np.zeros((H, W), np.float32)
    bina[: y - 2, :] = 9           # kuzey tarafı yola 2 m'ye kadar bina: 3.5 m ofset bina içine düşer
    ag = yol_agi_kur(iz, dugum, yollar, bina)
    kuzey = ag.ornek[ag.baslangic[0]:ag.baslangic[1]]
    assert (bina.ravel()[kuzey] == 0).all()   # hiçbir örnek bina içinde değil
    golge = np.zeros((H, W), bool)
    golge[: y, :] = True           # kuzey yarı gölgede: gölgeli taraf seçilir -> oran 0
    assert ag.gunes_orani(golge)[0] == 0
    assert ag.gunes_orani(np.zeros((H, W), bool))[0] == 1


def test_bina_boyu_ayristirma():
    from golge.veri import bina_boyu
    assert bina_boyu({"height": "12m"}, 5) == 12
    assert bina_boyu({"height": "3,5"}, 5) == 3.5
    assert abs(bina_boyu({"building:levels": "4"}, 5) - 12.8) < 1e-9
    assert bina_boyu({"height": "-3"}, 5) == 16 and bina_boyu({}, 5) == 16
    # öncelik: OSM etiketi > dış kaynak (GBA, en az 3 m) > varsayılan kat
    assert bina_boyu({"height": "12"}, 5, dis_boy=20) == 12
    assert bina_boyu({}, 5, dis_boy=20) == 20 and bina_boyu({}, 5, dis_boy=1.2) == 3.0
    assert bina_boyu({}, 5, dis_boy=float("nan")) == 16


def test_alcak_gunes_her_yer_golge():
    h = np.zeros((10, 10), np.float32)
    assert golge_maskesi(h, math.radians(1), 0, 1.0).all()


def test_rota_golgeli_yolu_secer():
    # Kare: 1-2-4 kısa ama güneşte, 1-3-4 biraz uzun ama gölgede
    ag = YolAgi(np.array([1, 2, 1, 3]), np.array([2, 4, 3, 4]), np.array([100, 100, 110, 110], np.float32),
                None, None, {}, {})
    f = np.array([1.0, 1.0, 0.0, 0.0])
    g = graf_kur(ag, f, beta=3)
    assert rota(g, 1, 4, "l")[0] == [1, 2, 4]
    r, l, s = rota(g, 1, 4, "c")
    assert r == [1, 3, 4] and s == 0
    # beta = 0 (kapalı hava): en kısa yol
    assert rota(graf_kur(ag, f, beta=0), 1, 4, "c")[0] == [1, 2, 4]


class _SahteOturum:
    """onnxruntime oturumu yerine: 'ağaç = yeşil kanal > kırmızı kanal' diyen sahte model (girdi RGB 0–255, NCHW)."""
    class _G:
        name = "rgb"

    def get_inputs(self):
        return [self._G()]

    def run(self, _, girdi):
        x = girdi["rgb"]
        return [(x[:, 1:2] > x[:, 0:1]).astype(np.float32)]


def test_pencereli_tahmin_dikis_yok():
    from golge.ortho import pencereli_tahmin
    # 2000x1700 görüntü: sol yarı yeşil (ağaç), sağ yarı gri. Pencere boyutuna bölünmeyen boyut + örtüşme.
    a = np.full((2000, 1700, 3), 120, np.uint8)
    a[:, :850] = (40, 160, 40)
    o = pencereli_tahmin(_SahteOturum(), a, pencere=512, ortusme=128, kucult=4)
    assert o.shape == (500, 425)
    assert np.allclose(o[:, :210], 1) and np.allclose(o[:, 215:], 0)  # pencere sınırlarında 0/1 dışı değer yok
    # kucult'a bölünmeyen boyut: son pencere iki kez çalışmamalı, kenarda boşluk kalmamalı
    oturum = _SahteOturum()
    cagri = []
    calis = oturum.run
    oturum.run = lambda c, g: (cagri.append(1), calis(c, g))[1]
    b = np.full((898, 898, 3), 120, np.uint8)
    b[:, :449] = (40, 160, 40)
    o = pencereli_tahmin(oturum, b, pencere=512, ortusme=128, kucult=4)
    assert len(cagri) == 4 and o.shape == (224, 224)
    assert np.allclose(o[:, :110], 1) and np.allclose(o[:, 114:], 0)


def test_izgaraya_ortala():
    from golge.izgara import Izgara
    from golge.ortho import izgaraya_ortala
    iz = Izgara(37.0, 36.0, 37.001, 36.001, mp=0.6)
    xs, ys = iz.merc_eksenleri()
    s = 0.15  # ince raster: Mercator 0.15 m/px, ızgarayı taşacak kadar büyük
    x0, y0 = xs[0] - 5, ys[0] + 5
    H, W = int((y0 - ys[-1]) / s) + 40, int((xs[-1] - x0) / s) + 40
    ince = np.zeros((H, W), np.float32)
    orta = int((xs[len(xs) // 2] - x0) / s)
    ince[:, :orta] = 1  # batı yarısı ağaç
    g = izgaraya_ortala(ince, {"x0": x0, "y0": y0, "s": s}, iz)
    assert g.shape == iz.sekil
    assert np.allclose(g[:, : len(xs) // 2 - 1], 1) and np.allclose(g[:, len(xs) // 2 + 1:], 0)
    assert 0 <= g.min() and g.max() <= 1
    # ince piksel ızgaradan biraz küçük (oran ~1.26, kucult=4 durumu): kesin alan ortalaması → keskin sınır
    s = iz.mp / iz.k0 / 1.26
    H, W = int((y0 - ys[-1]) / s) + 40, int((xs[-1] - x0) / s) + 40
    ince = np.zeros((H, W), np.float32)
    ince[:, :int((xs[len(xs) // 2] - x0) / s)] = 1
    g = izgaraya_ortala(ince, {"x0": x0, "y0": y0, "s": s}, iz)
    n_ara = ((g > 0.01) & (g < 0.99)).sum(1)
    assert n_ara.max() <= 1  # sınırda en fazla 1 ara değerli ızgara pikseli (fazladan bulanıklık yok)
    # sabit görüntünün ortalaması kendisi olmalı (kısmi pikseller doğru ağırlıklanıyor mu)
    assert np.allclose(izgaraya_ortala(np.full((H, W), 0.3, np.float32), {"x0": x0, "y0": y0, "s": s}, iz), 0.3)



def test_etiket_olcutleri():
    """El etiketi değerlendirmesi: RLE açma, bilinen maskede IoU = 1, elle hesaplanan IoU, alan ortalaması."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from etiket_degerlendir import rle_ac, olcutler, alan_ortalamasi
    m = rle_ac([0, 6, 1, 4, 3, 2, 2, 4], 4)  # 6 arka plan, 4 yeşil ağaç, 2 belirsiz, 4 yapraksız ağaç
    assert m.shape == (4, 4) and (m == 1).sum() == 4 and (m == 3).sum() == 2 and (m == 2).sum() == 4
    gecerli, agac = m != 3, (m == 1) | (m == 2)
    say = lambda t: np.array([(t & agac & gecerli).sum(), (t & ~agac & gecerli).sum(), (~t & agac & gecerli).sum()])
    assert olcutler(say(agac))["IoU"] == 1.0  # etiketin kendisi
    t = agac.copy(); t[0, 0] = True; t[3, 3] = False  # 1 FP + 1 FN (m[3,3] yapraksız ağaç)
    o = olcutler(say(t))
    assert abs(o["IoU"] - 7 / 9) < 1e-9 and abs(o["kesinlik"] - 7 / 8) < 1e-9 and abs(o["duyarlilik"] - 7 / 8) < 1e-9
    t[2, 2] = True  # belirsiz piksel (m[2,2] = 3): sonucu değiştirmemeli
    assert m[2, 2] == 3 and olcutler(say(t))["IoU"] == o["IoU"]
    # alan ortalaması: sol yarısı 1 olan 8×8 raster, merkezleri sol/sağ yarıda 2×2'lik hücreler
    ince = np.zeros((8, 8)); ince[:, :4] = 1
    v = alan_ortalamasi(ince, 0.0, 8.0, 1.0, np.array([1.0, 3.0, 4.0, 7.0]), np.array([7.0, 1.0]), 1.0)
    assert np.allclose(v, [[1, 1, 0.5, 0], [1, 1, 0.5, 0]])


class Atlandi(Exception):
    """pytest olmadan çalışırken atlanan test (ana döngü "atlandı" yazar, "geçti" değil)."""


def _node_veya_atla(*dosyalar):
    import shutil
    node = shutil.which("node")
    eksik = [str(d) for d in dosyalar if not Path(d).exists()]
    if not node or eksik:
        neden = "node yok" if not node else f"veri yok: {', '.join(Path(e).name for e in eksik)}"
        if "pytest" in sys.modules:
            import pytest
            pytest.skip(neden)
        raise Atlandi(neden)
    return node


def _demo_veri():
    """demo/veri/osmaniye.js ve boy rasterlarını Python'da çözer (sayfanın gördüğü verinin aynısı)."""
    import base64, json as js, zlib
    kok = Path(__file__).resolve().parents[1]
    oku = lambda d, bas: js.loads((lambda m: m[m.index(bas) + len(bas):].rstrip().rstrip(";"))(d.read_text(encoding="utf-8")))
    V = oku(kok / "demo" / "veri" / "osmaniye.js", "window.VERI = ")
    iz = V["izgara"]
    ac = lambda s, tip: np.frombuffer(zlib.decompress(base64.b64decode(s)), tip)

    def raster(dosya, ad):
        k = oku(kok / "demo" / dosya, f"[{js.dumps(ad)}] = ")
        pal = np.frombuffer(base64.b64decode(k["pal"]), np.float32)
        return pal[ac(k["veri"], np.uint8 if k["tip"] == "u8" else np.uint16)].reshape(iz["H"], iz["W"])
    return kok, V, iz, ac(iz["ornek"], np.uint32), ac(iz["baslangic"], np.uint32), raster


def _motor_kos(node, kok, istekler):
    import json as js, subprocess
    girdi = js.dumps({"veri": str(kok / "demo" / "veri"), "bolge": "osmaniye", "istekler": istekler})
    r = subprocess.run([node, str(kok / "tests" / "motor_kosu.js")], input=girdi, capture_output=True, text=True,
                       encoding="utf-8", check=True)
    return js.loads(r.stdout)


def test_motor_python_esligi():
    """Tarayıcı gölge motoru (demo/motor.js) ile Python (golge_maskesi + YolAgi.gunes_orani) aynı kenar güneş
    oranlarını vermeli: yaz, kış, sabah/akşam; ağaçlı ve ağaçsız kaynak; gölge ve güneş modu."""
    kok = Path(__file__).resolve().parents[1]
    node = _node_veya_atla(kok / "demo" / "veri" / "osmaniye.js")
    if not node:
        return
    kok, V, iz, ornek, baslangic, raster = _demo_veri()
    bina = raster(V["izgara"]["bina"], "bina")
    istekler = [("segformer_b2_hibrit", "2026-07-15", "13:00"), ("unet_r34", "2026-12-24", "12:30"),
                ("meta", "2026-12-24", "09:10"), ("bina", "2026-03-21", "17:45"), ("unet_r34", "2026-12-24", "16:50"),
                ("meta", "2026-12-24", "22:00"), ("unet_r34", "2026-12-24", "07:55")]  # gece ve el < 3°
    js_ = _motor_kos(node, kok, [{"kaynak": k, "tarih": d, "saat": s} for k, d, s in istekler])
    ag = YolAgi(None, None, None, ornek.astype(np.int64), baslangic.astype(np.int64), {}, {})
    for (k, d, s), j in zip(istekler, js_):
        el, az = gunes_konumu(datetime.fromisoformat(f"{d}T{s}"), iz["lat"], iz["lon"])
        assert abs(el - j["el"]) < 1e-12 and abs(az - j["az"]) < 1e-12, (k, d, s)
        g = golge_maskesi(bina, el, az, iz["mp"])
        kd = next(x for x in V["kaynaklar"] if x["ad"] == k)
        if kd["raster"]:
            g = g | golge_maskesi(raster(kd["raster"], k), el, az, iz["mp"])
        gunes = (~g.ravel()[ag.ornek]).astype(np.float32)
        adet = np.diff(np.append(ag.baslangic, len(ag.ornek)))
        taraf = (np.add.reduceat(gunes, ag.baslangic) / adet).reshape(-1, 2)
        assert np.array_equal(taraf.min(1), np.array(j["f"])), (k, d, s, np.abs(taraf.min(1) - j["f"]).max())
        assert np.array_equal(taraf.max(1), np.array(j["fg"])), (k, d, s)


def test_motor_onhesap_esligi():
    """Canlı motor, rapordaki sayıların geldiği ön-hesap tablolarını (15 Temmuz, 27 an) yeniden üretmeli.
    Ön-hesap dosyaları (veri/osmaniye/onhesap_*.npz) repoda yok; yoksa atlanır."""
    kok = Path(__file__).resolve().parents[1]
    npz = {k: kok / "veri" / "osmaniye" / f"onhesap_{k}.npz" for k in ("unet_r34", "segformer_b2_hibrit", "meta")}
    node = _node_veya_atla(kok / "demo" / "veri" / "osmaniye.js", *npz.values())
    if not node:
        return
    istekler, beklenen = [], []
    for k, yol in npz.items():
        z = np.load(yol)
        for i, s in enumerate(z["zaman"].tolist()):
            istekler.append({"kaynak": k, "tarih": str(z["gun"]), "saat": s}); beklenen.append(z["tablo"][i])
            if k == "meta":  # yalnız binalar tablosu
                istekler.append({"kaynak": "bina", "tarih": str(z["gun"]), "saat": s}); beklenen.append(z["tablo_bina"][i])
    for r, b, j in zip(istekler, beklenen, _motor_kos(node, kok, istekler)):
        assert np.array_equal(np.round(np.array(j["f"]) * 255).astype(np.uint8), b), r


def test_motor_katman_ve_dijkstra():
    """Harita gölge katmanı (kaba ızgara) Python golge_maskesi'nin blok-en-yüksek boylu ızgaradaki sonucuyla aynı olmalı;
    ulaşılamayan hedefte Dijkstra null döndürmeli."""
    import json as js, subprocess
    kok = Path(__file__).resolve().parents[1]
    node = _node_veya_atla(kok / "demo" / "motor.js")
    rng = np.random.default_rng(3)
    H, W, f = 60, 48, 3
    bina = np.where(rng.random((H, W)) < 0.04, rng.integers(5, 25, (H, W)), 0).astype(np.float32)
    agac = np.where((rng.random((H, W)) < 0.05) & (bina == 0), 8, 0).astype(np.float32)
    el, az = math.radians(25), math.radians(200)
    surucu = ("const M = require(process.argv[2]); const g = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
              "const R = a => { const pal = [...new Set(a)].sort((x, y) => x - y), idx = Uint8Array.from(a, v => pal.indexOf(v));"
              " return M.raster(idx, Float32Array.from(pal)); };\n"
              "const K = M.kabaBoy(R(g.bina), R(g.agac), g.W, g.H, g.f);\n"
              "const G = M.grafKur(4, Uint32Array.from([0, 2]), Uint32Array.from([1, 3]));\n"
              "process.stdout.write(JSON.stringify({ k: Array.from(M.katmanGolgesi(K, 0.6, g.el, g.az)), w: K.w, h: K.h,"
              " d: M.dijkstra(G, 0, 3, () => 1), d2: M.dijkstra(G, 0, 1, () => 1) }));\n")
    gecici = kok / "tests" / "_katman.cjs"
    gecici.write_text(surucu, encoding="utf-8")
    try:
        girdi = js.dumps({"bina": bina.ravel().tolist(), "agac": agac.ravel().tolist(), "W": W, "H": H, "f": f, "el": el, "az": az})
        r = js.loads(subprocess.run([node, str(gecici), str(kok / "demo" / "motor.js")], input=girdi, capture_output=True,
                                    text=True, encoding="utf-8", check=True).stdout)
    finally:
        gecici.unlink()
    kaba = np.maximum(bina, agac)[:H // f * f, :W // f * f].reshape(H // f, f, W // f, f).max((1, 3))
    beklenen = golge_maskesi(kaba, el, az, 0.6 * f) & (kaba <= 0)
    assert (r["w"], r["h"]) == (W // f, H // f)
    assert np.array_equal(np.array(r["k"], bool).reshape(r["h"], r["w"]), beklenen)
    assert r["d"] is None and r["d2"] == [0]


def test_js_python_rota_esligi():
    """Sayfanın Dijkstra'sı (demo/motor.js, Node ile) ve Python graf_kur/rota aynı güneş oranlarında aynı rotayı bulmalı."""
    import json as js, subprocess
    kok = Path(__file__).resolve().parents[1]
    node = _node_veya_atla(kok / "demo" / "veri" / "osmaniye.js")
    if not node:
        return
    kok, V, iz, ornek, baslangic, raster = _demo_veri()
    import base64
    coz = lambda k, t: np.frombuffer(base64.b64decode(V[k]), t)
    U, Vv, L, ana = coz("u", np.uint32), coz("v", np.uint32), coz("uzunluk", np.float32), coz("ana", np.uint8)
    rng = np.random.default_rng(5)
    dugumler = np.flatnonzero(ana)
    ciftler = [[int(x) for x in rng.choice(dugumler, 2, replace=False)] for _ in range(30)]
    anlar = [("unet_r34", "2026-07-15", "13:00"), ("meta", "2026-12-24", "12:00")]
    oranlar = _motor_kos(node, kok, [{"kaynak": k, "tarih": d, "saat": s} for k, d, s in anlar])
    surucu = ("const M = require(process.argv[2]); const g = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
              "const G = M.grafKur(g.N, g.U, g.V), out = [];\n"
              "for (const o of g.oranlar) for (const [a, b] of g.ciftler) {\n"
              "  out.push([M.dijkstra(G, a, b, e => g.L[e]), M.dijkstra(G, a, b, e => g.L[e] * (1 + 3 * o.f[e])),\n"
              "            M.dijkstra(G, a, b, e => g.L[e] * (1 + 3 * (1 - o.fg[e])))]); }\n"
              "process.stdout.write(JSON.stringify(out));\n")
    gecici = kok / "tests" / "_js_esligi.cjs"
    gecici.write_text(surucu, encoding="utf-8")
    try:
        girdi = js.dumps({"N": V["n_dugum"], "U": U.tolist(), "V": Vv.tolist(), "L": L.tolist(), "ciftler": ciftler, "oranlar": oranlar})
        r = subprocess.run([node, str(gecici), str(kok / "demo" / "motor.js")], input=girdi, capture_output=True,
                           text=True, encoding="utf-8", check=True)
    finally:
        gecici.unlink()
    js_rotalar = js.loads(r.stdout)
    i = 0
    for o in oranlar:
        f, fg = np.array(o["f"]), np.array(o["fg"])
        g = graf_kur(YolAgi(U.astype(np.int64), Vv.astype(np.int64), L, None, None, {}, {}), f, beta=3)
        gs = graf_kur(YolAgi(U.astype(np.int64), Vv.astype(np.int64), L, None, None, {}, {}), 1 - fg, beta=3)
        for a, b in ciftler:
            js1, js2, js3 = js_rotalar[i]; i += 1
            _, l1, _ = rota(g, a, b, "l")
            _, l2, s2 = rota(g, a, b, "c")
            _, l3, s3 = rota(gs, a, b, "c")   # güneş modu: maliyet l·(1 + β·(1 − f)), gölgede kalan pay cezalı
            assert abs(sum(float(L[e]) for e in js1) - l1) < 1e-3, (a, b)
            assert abs(sum(float(L[e]) * (1 + 3 * f[e]) for e in js2) - (l2 + 3 * s2)) < 1e-3, (a, b)
            assert abs(sum(float(L[e]) * (1 + 3 * (1 - fg[e])) for e in js3) - (l3 + 3 * s3)) < 1e-3, (a, b)


if __name__ == "__main__":
    for ad, fn in list(globals().items()):
        if ad.startswith("test_"):
            try:
                fn()
                print("geçti:", ad)
            except Atlandi as e:
                print(f"atlandı: {ad} ({e})")
