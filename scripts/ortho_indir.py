"""Bir bölgenin ortofotosunu indirir: veri/<bolge>/ortho.npz (+ önizleme ortho_onizleme.jpg).

Kullanım:  python scripts/ortho_indir.py osmaniye [--z 19]
"""
import argparse
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows konsolu (cp1254) ≥, ² gibi karakterlerde çökmesin
from pathlib import Path

import numpy as np
from PIL import Image

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "src"))
sys.path.insert(0, str(KOK / "scripts"))

from golge.ortho import ortho_indir  # noqa: E402
from sehir_hazirla import BOLGELER, ORTOFOTO  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bolge", choices=ORTOFOTO)
    ap.add_argument("--z", type=int, default=19, help="zoom; z19@2x ≈ 0.12 m/px (37°K)")
    a = ap.parse_args()
    d = KOK / "veri" / a.bolge
    r = ortho_indir(BOLGELER[a.bolge], ORTOFOTO[a.bolge], d / "ortho.npz", z=a.z)
    H, W = r["a"].shape[:2]
    kucuk = r["a"][::8, ::8]  # görünüm (kopya değil); önizleme ve boş piksel oranı için yeterli
    print(f"mozaik {W}x{H}, {float(r['s']):.3f} Mercator m/px ≈ {float(r['s']) * BOLGELER[a.bolge].k0:.3f} m/px, "
          f"boş piksel ≈%{100 * (kucuk.max(2) == 0).mean():.1f}")
    im = Image.fromarray(np.ascontiguousarray(kucuk))
    im.thumbnail((2000, 2000))
    im.save(d / "ortho_onizleme.jpg", quality=85)


if __name__ == "__main__":
    main()
