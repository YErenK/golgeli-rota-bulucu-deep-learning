"""Yol grafı, her yol parçasının güneşte kalan oranı ve rota hesabı.

Yaya kaldırımı yolun ortasında değil kenarındadır. Bu yüzden her yol parçasında, orta çizginin iki yanında
(ana caddelerde 6 m, diğerlerinde 3.5 m) 1.5 m aralıkla örnek noktalar alınır. Yaya gölgeli tarafı seçebileceği
için parçanın güneş oranı = iki taraftan güneşte kalanı az olanın oranı.

Düzeltme (önceki denemede hata): Dar sokakta kaldırım noktası bina içine düşebiliyordu. Gölge haritası bina
piksellerini "gölge" saydığı için o sokak yanlışlıkla gölgeli çıkıyordu. Artık nokta bina içindeyse orta çizgiye
doğru yaklaştırılır (ofset × 1, 2/3, 1/3, 0) ve ilk bina dışı nokta kullanılır.

Maliyet = uzunluk × (1 + β · güneşte_oran), β ≥ 0. Her zaman pozitif olduğu için Dijkstra doğru çalışır.
(Önerilen uzunluk × (1 − α·gölge) biçimi α ≥ 1 olursa sıfır/negatif maliyet üretip Dijkstra'yı bozar.)
"""
import math
from dataclasses import dataclass

import networkx as nx
import numpy as np

from .izgara import Izgara

YAYA_DISI = {"motorway", "motorway_link", "trunk", "trunk_link", "construction", "proposed", "raceway",
             "bus_guideway", "escape", "abandoned", "platform"}
GENIS_YOL = {"primary", "secondary", "tertiary", "primary_link", "secondary_link", "tertiary_link"}
# Zaten yaya/bisiklet yolu olan türler: kaldırım ofseti yok, orta çizginin kendisi örneklenir
YAYA_YOLU = {"footway", "path", "steps", "cycleway", "bridleway", "track", "corridor"}
ORNEK_ARALIGI_M = 1.5


@dataclass
class YolAgi:
    u: np.ndarray            # kenar başlangıç düğümü (OSM id)
    v: np.ndarray            # kenar bitiş düğümü
    uzunluk: np.ndarray      # metre
    ornek: np.ndarray        # bütün örnek noktaların düz (flat) piksel indeksleri, kenar ve taraf sırasıyla
    baslangic: np.ndarray    # her (kenar, taraf) grubunun `ornek` içindeki başlangıcı  (uzunluk 2E)
    dugum_xy: dict           # {osm_id: (x, y) piksel}
    dugum_lonlat: dict       # {osm_id: (lon, lat)}

    def gunes_orani(self, golge: np.ndarray) -> np.ndarray:
        """Her kenar için güneşte kalan oran (0 = tamamen gölge, 1 = tamamen güneş)."""
        gunes = (~golge.ravel()[self.ornek]).astype(np.float32)
        adet = np.diff(np.append(self.baslangic, len(self.ornek)))
        taraf = np.add.reduceat(gunes, self.baslangic) / adet   # her (kenar, taraf) için ortalama
        return taraf.reshape(-1, 2).min(1)                       # gölgeli taraf


def yol_agi_kur(iz: Izgara, dugum: dict, yollar: list, bina: np.ndarray) -> YolAgi:
    H, W = iz.sekil
    xy = {i: iz.piksel(*p) for i, p in dugum.items()}
    U, V, L, ORN, BAS = [], [], [], [], []
    n = 0
    for e in yollar:
        tur = e["tags"].get("highway")
        if not tur or tur in YAYA_DISI or e["tags"].get("access") in ("private", "no"):
            continue
        ofset_m = 6.0 if tur in GENIS_YOL else 0.0 if tur in YAYA_YOLU else 3.5
        for a, b in zip(e["nodes"], e["nodes"][1:]):
            if a not in xy or b not in xy:
                continue
            (x0, y0), (x1, y1) = xy[a], xy[b]
            l = math.hypot(x1 - x0, y1 - y0) * iz.mp
            if l < 0.1:
                continue
            t = np.linspace(0, 1, max(2, int(l / ORNEK_ARALIGI_M) + 1))
            cx, cy = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            # birim normal (piksel cinsinden, yola dik)
            nxp, nyp = (y1 - y0) / (l / iz.mp), -(x1 - x0) / (l / iz.mp)
            taraflar = []
            for isaret in (-1, 1):
                secim = None
                for oran in (1.0, 2 / 3, 1 / 3, 0.0):
                    o = isaret * ofset_m * oran / iz.mp
                    xi, yi = np.round(cx + o * nxp).astype(int), np.round(cy + o * nyp).astype(int)
                    if (xi < 0).any() or (xi >= W).any() or (yi < 0).any() or (yi >= H).any():
                        secim = None
                        break
                    idx = yi * W + xi
                    if secim is None:
                        secim = idx.copy()
                        icerde = bina.ravel()[idx] > 0
                    else:  # yalnız hâlâ bina içinde kalan noktaları yaklaştır
                        secim[icerde] = idx[icerde]
                        icerde = icerde & (bina.ravel()[idx] > 0)
                    if not icerde.any():
                        break
                if secim is None:
                    break
                taraflar.append(secim)
            if len(taraflar) != 2:
                continue  # kutu dışına taşan kenar
            U.append(a); V.append(b); L.append(l)
            for s in taraflar:
                BAS.append(n); ORN.append(s); n += len(s)
    if not U:
        raise ValueError("Kutuda yaya için uygun yol parçası bulunamadı.")
    return YolAgi(np.array(U), np.array(V), np.array(L, np.float32), np.concatenate(ORN), np.array(BAS),
                  {i: xy[i] for i in set(U) | set(V)}, {i: dugum[i] for i in set(U) | set(V)})


def graf_kur(ag: YolAgi, gunes_orani: np.ndarray, beta: float) -> nx.Graph:
    """En büyük bağlı bileşenden graf. Kenar öznitelikleri: l (m), s (güneşte m), c (maliyet)."""
    g = nx.Graph()
    for u, v, l, f in zip(ag.u.tolist(), ag.v.tolist(), ag.uzunluk.tolist(), gunes_orani.tolist()):
        if g.has_edge(u, v) and g[u][v]["l"] <= l:
            continue  # paralel kenarlardan kısa olanı tut
        g.add_edge(u, v, l=l, s=l * f, c=l * (1 + beta * f))
    return g.subgraph(max(nx.connected_components(g), key=len)).copy()


def rota(g: nx.Graph, a, b, agirlik: str = "c"):
    """Dijkstra ile rota; (düğüm listesi, toplam uzunluk m, güneşte m)."""
    r = nx.dijkstra_path(g, a, b, weight=agirlik)
    kenarlar = list(zip(r, r[1:]))
    return r, sum(g[x][y]["l"] for x, y in kenarlar), sum(g[x][y]["s"] for x, y in kenarlar)


def bulut_carpani(direkt: float, dagilmis: float) -> float:
    """Doğrudan güneşin toplam ışınımdaki payı (0–1). Kapalı havada gölge aramanın anlamı azalır.

    Kullanım: beta_etkin = beta × bulut_carpani. Ölçüm Open-Meteo'nun direct_radiation ve diffuse_radiation alanlarından.
    """
    toplam = direkt + dagilmis
    return 0.0 if toplam <= 0 else direkt / toplam
