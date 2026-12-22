"""GlobalBuildingAtlas LoD1'den (CC BY-NC 4.0) bölgedeki OSM binalarının yüksekliğini çeker.

GBA, OSM kaynaklı binaları OSM way kimliğiyle taşır ("osm<way_id>TUR"). Bu yüzden konum eşlemesi gerekmez:
bölgenin OSM bina kimlikleri, 5°×5° LoD1 JSON dosyası akış hâlinde (diske yazmadan) taranarak bulunur.

Kullanım:  python scripts/gba_boy.py osmaniye [--karo africa/e035_n40_e040_n35]
Çıktı: veri/<bolge>/gba_boy.json  {way_id: [boy_m, varyans]}
"""
import argparse
import json
import re
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows konsolu (cp1254) ≥, ² gibi karakterlerde çökmesin
import time
import urllib.request
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
from golge import veri  # noqa: E402

URL = "https://huggingface.co/datasets/zhu-xlab/GBA.LoD1/resolve/main/LoD1/{}.json"
DESEN = re.compile(rb'"osm(\d+)[A-Z]{3}": \{"height": ([-+0-9.eE]+), "var": ([-+0-9.eE]+)\}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bolge")
    ap.add_argument("--karo", default="africa/e035_n40_e040_n35")
    a = ap.parse_args()
    d = KOK / "veri" / a.bolge
    osm = json.loads((d / "osm.json").read_text(encoding="utf-8"))
    aranan = {e["id"] for e in osm["elements"] if e["type"] == "way" and "building" in e.get("tags", {})}
    print(f"OSM bina sayısı {len(aranan)}; LoD1 {a.karo} taranıyor...", flush=True)
    bulunan, kalan, t0, okunan = {}, b"", time.time(), 0
    with urllib.request.urlopen(urllib.request.Request(URL.format(a.karo), headers=veri.UA), timeout=120) as r:
        beklenen = int(r.headers.get("Content-Length") or 0)
        while True:
            parca = r.read(8 << 20)
            if not parca:
                break
            okunan += len(parca)
            blok = kalan + parca
            son = 0
            for m in DESEN.finditer(blok):
                son = m.end()
                w = int(m.group(1))
                if w in aranan:
                    bulunan[w] = [round(float(m.group(2)), 2), round(float(m.group(3)), 2)]
            kalan = blok[max(son, len(blok) - 300):]  # bölünmüş son kaydı sonraki parçaya taşı
            if okunan % (64 << 20) < (8 << 20):
                print(f"  {okunan >> 20} MB, bulunan {len(bulunan)} ({time.time() - t0:.0f} sn)", flush=True)
    if beklenen and okunan != beklenen:
        raise RuntimeError(f"akış erken kesildi: {okunan}/{beklenen} bayt; tekrar çalıştır")
    (d / "gba_boy.json").write_text(json.dumps(bulunan), encoding="utf-8")
    print(f"bitti: {len(bulunan)}/{len(aranan)} bina eşleşti → {d / 'gba_boy.json'}")


if __name__ == "__main__":
    main()
