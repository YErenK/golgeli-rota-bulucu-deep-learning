"""Bir şehir/bölge için veriyi hazırlar ve gölge tablosunu ön-hesaplar.

Kullanım:  python scripts/sehir_hazirla.py eskisehir [--agac meta|dosya.npy] [--gun 2026-07-15]

Çıktı: veri/<bolge>/ altında osm.json, chm_v2.npz (önbellek) ve onhesap_<ad>.npz (demo bunu okur).
Ağaç kaynakları: --agac meta | --agac agac_<model>.npy --agac-boyu 8 [--hibrit]
"""
import argparse
import json
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows konsolu (cp1254) ≥, ² gibi karakterlerde çökmesin
import time
from datetime import date
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))

from golge import veri  # noqa: E402
from golge.graf import yol_agi_kur  # noqa: E402
from golge.izgara import Izgara  # noqa: E402
from golge.onhesap import gunes_tablosu  # noqa: E402

BOLGELER = {
    # Osmaniye merkez: ana sahne. OpenAerialMap drone ortofotosu (0.11 m, 14.02.2023, CC BY-NC 4.0),
    # ağaçlar bizim modelimizden (scripts/agac_tahmin.py), karşılaştırma için Meta CHM v2
    "osmaniye": Izgara(37.0660, 36.2380, 37.0820, 36.2570, mp=0.6),
    # Eskişehir merkez (Odunpazarı/Tepebaşı): ölçekleme modu, ağaçlar Meta CHM v2'den
    "eskisehir": Izgara(39.7640, 30.5050, 39.7800, 30.5300, mp=0.6),
    # Tekirova (Antalya): OpenAerialMap drone ortofotosu var, ağaçlar bizim modelimizden
    "tekirova": Izgara(36.5003, 30.5315, 36.5138, 30.5464, mp=0.48),
}

# Ortofoto kaynakları (Cloud Optimized GeoTIFF adresi; scripts/ortho_indir.py kullanır)
ORTOFOTO = {
    "osmaniye": "https://oin-hotosm-temp.s3.us-east-1.amazonaws.com/640e3574c2655600066c2a4e/0/"
                "640e3574c2655600066c2a4f.tif",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bolge", choices=BOLGELER)
    ap.add_argument("--agac", default="meta", help="'meta' ya da ızgaraya hizalı ağaç yükseklik/maske .npy")
    ap.add_argument("--agac-boyu", type=float, default=None, help="maske verildiyse sabit ağaç boyu (m)")
    ap.add_argument("--hibrit", action="store_true",
                    help="konum model maskesinden; boy Meta CHM (≥3 m) varsa ondan, yoksa --agac-boyu")
    ap.add_argument("--ad", default=None, help="çıktı adı: onhesap_<ad>.npz (varsayılan: ağaç kaynağının adı)")
    ap.add_argument("--kat", type=float, default=5, help="kat bilgisi olmayan binalar için varsayılan kat")
    ap.add_argument("--gba", action="store_true", help="bina boyları GBA LoD1'den (veri/<bolge>/gba_boy.json)")
    ap.add_argument("--gun", default="2026-07-15")
    a = ap.parse_args()
    if a.agac_boyu is not None and a.agac_boyu <= 0:
        ap.error("--agac-boyu pozitif olmalı")
    if a.hibrit and (a.agac == "meta" or a.agac_boyu is None):
        ap.error("--hibrit bir model dosyası (--agac agac_<model>.npy) ve --agac-boyu ister")

    iz = BOLGELER[a.bolge]
    d = KOK / "veri" / a.bolge
    t0 = time.time()
    dugum, yollar = veri.osm_ayristir(veri.osm_indir(iz, d / "osm.json"))
    boy = None
    if a.gba:
        boy = {int(k): v[0] for k, v in json.loads((d / "gba_boy.json").read_text(encoding="utf-8")).items()}
    bina = veri.bina_rasteri(iz, dugum, yollar, varsayilan_kat=a.kat, boy_kaynagi=boy)
    if a.agac == "meta":
        agac = veri.agac_yukseklik_haritasi(veri.raster_izgaraya(veri.chm_indir(iz, d / "chm_v2.npz"), iz), bina)
    else:
        m = np.load(a.agac).astype(np.float32)
        assert m.shape == iz.sekil, f"ağaç haritası {m.shape}, ızgara {iz.sekil}"
        if a.hibrit:     # konum modelden, boy Meta'dan (Meta o hücrede boy vermiyorsa sabit boy)
            # Not: eski tanım model ∪ Meta idi; el etiketinde Meta'nın yanlış pozitifleri IoU'yu ~0.31'e düşürdü.
            meta = veri.agac_yukseklik_haritasi(veri.raster_izgaraya(veri.chm_indir(iz, d / "chm_v2.npz"), iz), bina)
            agac = np.where((m >= 0.5) & (bina == 0), np.where(meta > 0, meta, a.agac_boyu), 0).astype(np.float32)
        elif a.agac_boyu is not None:  # dosya maske/olasılık (0–1): ağaç = olasılık ≥ 0.5, boy sabit (Meta'sız ablasyon)
            agac = np.where((m >= 0.5) & (bina == 0), a.agac_boyu, 0).astype(np.float32)
        else:            # dosya yükseklik haritası (m)
            agac = veri.agac_yukseklik_haritasi(m, bina)
    print(f"ızgara {iz.sekil}, bina alanı %{100 * (bina > 0).mean():.1f}, ağaç alanı %{100 * (agac > 0).mean():.1f}"
          f" ({time.time() - t0:.0f} sn)")

    ag = yol_agi_kur(iz, dugum, yollar, bina)
    print(f"yol parçası {len(ag.u)}, toplam {ag.uzunluk.sum() / 1000:.1f} km, örnek nokta {len(ag.ornek)}")
    ts, acilar, tablo, tablo_bina = gunes_tablosu(iz, ag, bina, agac, date.fromisoformat(a.gun))
    print(f"ön-hesap {len(ts)} zaman ({time.time() - t0:.0f} sn)")

    ad = a.ad or ("meta" if a.agac == "meta" else Path(a.agac).stem.removeprefix("agac_") + ("_hibrit" if a.hibrit else ""))
    cikti = d / f"onhesap_{ad}.npz"
    np.savez_compressed(
        cikti, u=ag.u, v=ag.v, uzunluk=ag.uzunluk, tablo=tablo, tablo_bina=tablo_bina, acilar=acilar,
        zaman=np.array([t.strftime("%H:%M") for t in ts]), gun=a.gun,
        dugum_id=np.array(list(ag.dugum_lonlat)), dugum_lonlat=np.array(list(ag.dugum_lonlat.values())),
        bbox=np.array([iz.lat0, iz.lon0, iz.lat1, iz.lon1]), agac_kaynagi=a.agac)
    np.save(d / "bina.npy", bina.astype(np.float16))
    np.save(d / f"agac_yukseklik_{ad}.npy", agac.astype(np.float16))
    (d / f"bilgi_{ad}.json").write_text(json.dumps({"bolge": a.bolge, "gun": a.gun, "agac": a.agac, "hibrit": a.hibrit, "agac_boyu": a.agac_boyu, "kat": a.kat, "gba": a.gba,
                                              "mp": iz.mp, "sekil": iz.sekil}, ensure_ascii=False), encoding="utf-8")
    print("kaydedildi:", cikti)


if __name__ == "__main__":
    main()
