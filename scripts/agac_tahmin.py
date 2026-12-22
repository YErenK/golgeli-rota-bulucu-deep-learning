"""Bölgenin ortofotosunda ağaç modelini (ONNX) çalıştırır ve ağaç olasılığını gölge ızgarasına indirger.

Kullanım:  python scripts/agac_tahmin.py osmaniye modeller/unet_r34.onnx [--pencere 1024]

Çıktılar (veri/<bolge>/):
  olasilik_<model>.npz : 0.48 m çözünürlükte olasılık (uint8, 0–255) + Mercator konumu (etiketleme/görsel için)
  agac_<model>.npy     : ızgaraya (0.6 m) alan ortalamasıyla indirgenmiş olasılık (float32, 0–1)
                         → sehir_hazirla.py --agac veri/<bolge>/agac_<model>.npy --agac-boyu 8
  agac_<model>.jpg     : önizleme (ortofoto üstüne yeşil ağaç maskesi)
"""
import argparse
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows konsolu (cp1254) ≥, ² gibi karakterlerde çökmesin
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "scripts"))

from golge.ortho import izgaraya_ortala, pencereli_tahmin  # noqa: E402
from sehir_hazirla import BOLGELER  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bolge", choices=BOLGELER)
    ap.add_argument("model", help="ONNX dosyası (girdi: RGB 0–255, NCHW; çıktı: olasılık)")
    ap.add_argument("--pencere", type=int, default=1024)
    ap.add_argument("--kucult", type=int, default=4)
    a = ap.parse_args()

    iz, d, ad = BOLGELER[a.bolge], KOK / "veri" / a.bolge, Path(a.model).stem
    r = dict(np.load(d / "ortho.npz"))
    secenek = ort.SessionOptions()
    secenek.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    oturum = ort.InferenceSession(a.model, secenek, providers=["CPUExecutionProvider"])
    t0 = time.time()
    olas = pencereli_tahmin(oturum, r["a"], a.pencere, kucult=a.kucult)
    print(f"tahmin bitti: {time.time() - t0:.0f} sn, ağaç (≥0.5) %{100 * (olas >= 0.5).mean():.1f}")

    k = a.kucult
    kaba = {"a": olas, "x0": r["x0"], "y0": r["y0"], "s": float(r["s"]) * k}
    np.savez_compressed(d / f"olasilik_{ad}.npz", a=(olas * 255).round().astype(np.uint8),
                        x0=kaba["x0"], y0=kaba["y0"], s=kaba["s"])
    izg = izgaraya_ortala(olas, kaba, iz)
    np.save(d / f"agac_{ad}.npy", izg)
    print(f"ızgara {izg.shape}, ağaç alanı (≥0.5) %{100 * (izg >= 0.5).mean():.1f} → {d / f'agac_{ad}.npy'}")

    # önizleme: ortofoto (küçültülmüş) + yeşil maske
    g = 2 * k  # önizleme 0.96 m: önce küçült, sonra float32 karıştır (bellek)
    rgb = r.pop("a")[::g, ::g][:olas.shape[0] // 2, :olas.shape[1] // 2].astype(np.float32)
    m = (olas[::2, ::2][:rgb.shape[0], :rgb.shape[1]] >= 0.5)[..., None]
    rgb = np.where(m, 0.45 * rgb + np.float32(0.55) * np.float32([40, 230, 60]), rgb).astype(np.uint8)
    im = Image.fromarray(rgb)
    im.thumbnail((2400, 2400))
    im.save(d / f"agac_{ad}.jpg", quality=85)


if __name__ == "__main__":
    main()
