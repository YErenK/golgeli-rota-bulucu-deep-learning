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


def test_js_python_rota_esligi():
    """Demo sayfasının Dijkstra'sı (JS, Node ile) ve Python graf_kur/rota aynı demo verisinde aynı rotayı bulmalı."""
    import base64, json as js, shutil, subprocess
    kok = Path(__file__).resolve().parents[1]
    veri_js, html = kok / "demo" / "veri" / "osmaniye.js", kok / "demo" / "index.html"
    node = shutil.which("node")
    if not node or not veri_js.exists():
        if "pytest" in sys.modules:
            import pytest
            pytest.skip("node ya da demo verisi yok")
        print("  (atlandı: node ya da demo verisi yok)"); return
    h = html.read_text(encoding="utf-8")
    kes = lambda bas, son: h[h.index(bas):h.index(son)]
    kod = kes("function cozB64", "// ---------- durum") + kes("// ---------- Dijkstra", "function betaEtkin")
    metin = veri_js.read_text(encoding="utf-8")
    V = js.loads(metin[metin.index("{"):metin.rindex("}") + 1])
    coz = lambda k, t: np.frombuffer(base64.b64decode(V[k]), t)
    U, Vv, L, ana = coz("u", np.uint32), coz("v", np.uint32), coz("uzunluk", np.float32), coz("ana", np.uint8)
    E = V["n_kenar"]
    tablo = np.frombuffer(base64.b64decode(V["kaynaklar"][0]["tablo"]), np.uint8).reshape(-1, E)
    rng = np.random.default_rng(5)
    dugumler = np.flatnonzero(ana)
    ciftler = [tuple(int(x) for x in rng.choice(dugumler, 2, replace=False)) for _ in range(30)]
    zamanlar = [V["zaman"].index(z) for z in ("09:00", "13:00", "17:00")]
    surucu = ("const window = {VERI: JSON.parse(require('fs').readFileSync(0, 'utf8'))};\nconst V = window.VERI;\n" + kod +
              "\nconst S = {kaynak: 0, t: 0}; const cikti = [];\n"
              f"for (const t of {zamanlar}) {{ S.t = t; for (const [a, b] of {[list(c) for c in ciftler]}) {{\n"
              "  cikti.push([dijkstra(a, b, e => L[e]), dijkstra(a, b, e => L[e] * (1 + 3 * gunesOrani(e)))]); } }\n"
              "console.log(JSON.stringify(cikti));\n")
    gecici = kok / "tests" / "_js_esligi.cjs"
    gecici.write_text(surucu, encoding="utf-8")
    try:
        r = subprocess.run([node, str(gecici)], input=js.dumps(V), capture_output=True, text=True, encoding="utf-8", check=True)
    finally:
        gecici.unlink()
    js_rotalar = js.loads(r.stdout)
    i = 0
    for t in zamanlar:
        f = tablo[t].astype(np.float64) / 255
        g = graf_kur(YolAgi(U.astype(np.int64), Vv.astype(np.int64), L, None, None, {}, {}), f, beta=3)
        for a, b in ciftler:
            js1, js2 = js_rotalar[i]; i += 1
            _, l1, _ = rota(g, a, b, "l")
            _, l2, s2 = rota(g, a, b, "c")
            assert abs(sum(float(L[e]) for e in js1) - l1) < 1e-3, (t, a, b)  # en kısa: aynı uzunluk
            jc = sum(float(L[e]) * (1 + 3 * f[e]) for e in js2)
            assert abs(jc - (l2 + 3 * s2)) < 1e-3, (t, a, b)  # gölgeli: aynı en düşük maliyet


if __name__ == "__main__":
    for ad, fn in list(globals().items()):
        if ad.startswith("test_"):
            fn()
            print("geçti:", ad)
