"""Ön-hesap tablosundan rota istatistikleri: en kısa rota ile gölgeli rota karşılaştırması.

Kullanım:  python scripts/rota_degerlendir.py eskisehir [--kaynak meta] [--saatler 09:00 13:00 17:00] [--n 150] [--beta 3]
Rastgele (kuş uçuşu 500–1500 m) başlangıç-bitiş çiftleri için ortalama yürüme ve güneşte kalınan mesafe.
"""
import argparse
import math
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows konsolu (cp1254) ≥, ² gibi karakterlerde çökmesin
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from golge.graf import YolAgi, graf_kur, rota  # noqa: E402


def yukle(bolge, kaynak="meta"):
    z = np.load(KOK / "veri" / bolge / f"onhesap_{kaynak}.npz")
    ll = dict(zip(z["dugum_id"].tolist(), map(tuple, z["dugum_lonlat"])))
    return z, ll


def metre(ll, a, b):
    (lo1, la1), (lo2, la2) = ll[a], ll[b]
    k = math.cos(math.radians((la1 + la2) / 2))
    return math.hypot((lo2 - lo1) * k, la2 - la1) * 111320


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bolge")
    ap.add_argument("--saatler", nargs="+", default=["09:00", "11:00", "13:00", "15:00", "17:00", "19:00"])
    ap.add_argument("--kaynak", default="meta", help="ağaç kaynağı: onhesap_<kaynak>.npz (meta, unet_r34, ...)")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--tablo", default="tablo", help="tablo (bina+ağaç) ya da tablo_bina")
    a = ap.parse_args()
    z, ll = yukle(a.bolge, a.kaynak)
    zaman = z["zaman"].tolist()
    print(f"| Saat | Güneş yük. | Yolun gölgeli kısmı | En kısa: yol / güneşte | Gölgeli: yol / güneşte | Fazladan | Güneşte azalan |")
    print("|---|---|---|---|---|---|---|")
    for s in a.saatler:
        i = zaman.index(s)
        f = z[a.tablo][i].astype(np.float32) / 255
        g = graf_kur(YolAgi(z["u"], z["v"], z["uzunluk"], None, None, {}, {}), f, a.beta)
        V = sorted(g)
        rng = np.random.default_rng(2)
        Q = []
        while len(Q) < a.n:
            u, v = (V[j] for j in rng.integers(0, len(V), 2))
            if 500 < metre(ll, u, v) < 1500:
                _, l1, s1 = rota(g, u, v, "l")
                _, l2, s2 = rota(g, u, v, "c")
                Q.append((l1, s1, l2, s2))
        q = np.array(Q).mean(0)
        L = sum(d["l"] for *_, d in g.edges(data=True))
        S = sum(d["s"] for *_, d in g.edges(data=True))
        print(f"| {s} | {z['acilar'][i][0]:.0f}° | %{100 * (1 - S / L):.0f} | {q[0]:.0f} / {q[1]:.0f} m | "
              f"{q[2]:.0f} / {q[3]:.0f} m | +{q[2] - q[0]:.0f} m | −{q[1] - q[3]:.0f} m |")


if __name__ == "__main__":
    main()
