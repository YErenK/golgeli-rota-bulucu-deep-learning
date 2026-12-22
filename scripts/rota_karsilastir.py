"""Ağaç kaynağı rotayı değiştiriyor mu? Kaynaklar arası çapraz rota karşılaştırması.

Kullanım:  python scripts/rota_karsilastir.py osmaniye [--saatler 09:00 13:00 17:00] [--n 150] [--beta 3]

Aynı rastgele başlangıç-bitiş çiftleri (kuş uçuşu 500–1500 m) için her kaynağın gölge haritasıyla gölgeli rota bulunur.
  örtüşme : rotanın referans kaynağın rotasıyla ortak uzunluğu / birleşim uzunluğu (uzunluk ağırlıklı Jaccard)
  çapraz  : X kaynağıyla planlanan rota, Y kaynağının haritasında ölçülünce kaç m güneşte kalıyor (satır X, sütun Y)
Çapraz tablonun köşegeni "kendi haritasında" ölçümdür; köşegen dışı, kaynak yanlışsa rotanın ne kaybettirdiğini gösterir.
"""
import argparse
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "scripts"))
from golge.graf import YolAgi, graf_kur, rota  # noqa: E402
from rota_degerlendir import metre, yukle  # noqa: E402

VARSAYILAN = ["meta", "unet_r34", "segformer_b2", "restor_b2", "unet_r34_hibrit", "segformer_b2_hibrit",
              "restor_b2_hibrit"]


def kenar_uzunluk(g, r):
    return {frozenset(e): g[e[0]][e[1]]["l"] for e in zip(r, r[1:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bolge")
    ap.add_argument("--kaynaklar", nargs="+", default=VARSAYILAN)
    ap.add_argument("--referans", default="meta")
    ap.add_argument("--saatler", nargs="+", default=["09:00", "13:00", "17:00"])
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--beta", type=float, default=3.0)
    a = ap.parse_args()
    d = KOK / "veri" / a.bolge
    kaynaklar = [k for k in a.kaynaklar if (d / f"onhesap_{k}.npz").exists()]
    assert a.referans in kaynaklar
    veri = {k: yukle(a.bolge, k)[0] for k in kaynaklar}
    ll = yukle(a.bolge, kaynaklar[0])[1]
    cikti = [f"# {a.bolge.capitalize()}: ağaç kaynağı rotayı değiştiriyor mu?\n",
             f"{a.n} rastgele çift (kuş uçuşu 500–1500 m), β = {a.beta}. Örtüşme referansı: {a.referans}.\n"]
    for saat in a.saatler:
        graflar = {}
        for k, z in veri.items():
            i = z["zaman"].tolist().index(saat)
            f = z["tablo"][i].astype(np.float32) / 255
            graflar[k] = graf_kur(YolAgi(z["u"], z["v"], z["uzunluk"], None, None, {}, {}), f, a.beta)
        V = sorted(set.intersection(*(set(g) for g in graflar.values())))
        rng = np.random.default_rng(7)
        ciftler = []
        while len(ciftler) < a.n:
            u, v = (V[j] for j in rng.integers(0, len(V), 2))
            if 500 < metre(ll, u, v) < 1500:
                ciftler.append((u, v))
        K = len(kaynaklar)
        capraz = np.zeros((K, K))          # [planlayan, ölçen] güneşte m (ortalama)
        uzunluk = np.zeros(K)
        ortusme = np.zeros(K)
        kisa_gunes = np.zeros(K)           # en kısa rota, her haritada güneşte m
        for u, v in ciftler:
            rotalar = {k: rota(graflar[k], u, v, "c")[0] for k in kaynaklar}
            kisa = rota(graflar[kaynaklar[0]], u, v, "l")[0]
            ref = kenar_uzunluk(graflar[a.referans], rotalar[a.referans])
            for x, kx in enumerate(kaynaklar):
                r = rotalar[kx]
                ke = kenar_uzunluk(graflar[kx], r)
                uzunluk[x] += sum(ke.values())
                ortak = sum(l for e, l in ke.items() if e in ref)
                ortusme[x] += ortak / (sum(ke.values()) + sum(ref.values()) - ortak)
                for y, ky in enumerate(kaynaklar):
                    capraz[x, y] += sum(graflar[ky][p][q]["s"] for p, q in zip(r, r[1:]))
                kisa_gunes[x] += sum(graflar[kx][p][q]["s"] for p, q in zip(kisa, kisa[1:]))
        n = len(ciftler)
        capraz, uzunluk, ortusme, kisa_gunes = capraz / n, uzunluk / n, ortusme / n, kisa_gunes / n
        cikti += [f"\n## {saat}\n", f"| Planlayan kaynak | Rota (m) | {a.referans} rotasıyla örtüşme | "
                  + " | ".join(f"güneşte, {k} haritasında" for k in kaynaklar) + " |",
                  "|---|---|---|" + "---|" * K]
        for x, kx in enumerate(kaynaklar):
            hucre = [f"**{capraz[x, y]:.0f}**" if x == y else f"{capraz[x, y]:.0f}" for y in range(K)]
            cikti.append(f"| {kx} | {uzunluk[x]:.0f} | %{100 * ortusme[x]:.0f} | " + " | ".join(hucre) + " |")
        cikti.append(f"| (en kısa rota) | — | — | " + " | ".join(f"{kisa_gunes[y]:.0f}" for y in range(K)) + " |")
        # özet: her ölçen harita için, kendi kaynağıyla planlamak vs. referansla planlamak
        cikti.append("\nKendi haritasıyla planlamanın referansa göre kazancı (güneşte m, o haritada ölçülünce): "
                     + ", ".join(f"{k} {capraz[kaynaklar.index(a.referans), y] - capraz[y, y]:+.0f}"
                                 for y, k in enumerate(kaynaklar) if k != a.referans))
    cikti.append("\n**Not:** Dijkstra yalnız güneşi değil uzunluk × (1 + β·güneş oranı) maliyetini en aza indirir. Bu yüzden "
                 "bir kaynağın rotası kendi haritasında başka bir kaynağın rotasından birkaç metre daha güneşli çıkabilir "
                 "(o rota daha kısadır); küçük negatif kazançlar hata değildir. Kazançlar yuvarlanmamış ortalamalardan hesaplanır.")
    metin = "\n".join(cikti) + "\n"
    print(metin)
    (KOK / "notlar" / f"{a.bolge}_rota_karsilastirma.md").write_text(metin, encoding="utf-8")


if __name__ == "__main__":
    main()
