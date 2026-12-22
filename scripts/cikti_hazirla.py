"""Rapor ve sunum çıktılarını üretir: rapor/rapor.pdf, sunum/sunum.pdf, sunum/sunum.pptx.

Kullanım:
  python scripts/cikti_hazirla.py            # repodaki sürümler (öğrenci numarasız)
  python scripts/cikti_hazirla.py --teslim   # teslim/ altına numaralı kopyalar (numara teslim/ogrenci.txt'den okunur)

Gerekenler (Windows): Google Chrome (HTML → PDF ve slayt görüntüleri), Microsoft PowerPoint (pptx, COM üzerinden).
pptx her slaytın 1920×1080 görüntüsünden ve sunum.html'deki konuşmacı notlarından oluşur (görüntü tabanlı).
"""
import argparse
import html
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PS_PPTX = r"""
$ErrorActionPreference = "Stop"
$dir = $args[0]; $out = $args[1]; $n = [int]$args[2]
$notes = Get-Content (Join-Path $dir "notlar.json") -Raw -Encoding UTF8 | ConvertFrom-Json
$pp = New-Object -ComObject PowerPoint.Application
$pres = $pp.Presentations.Add(0)
$pres.PageSetup.SlideWidth = 960; $pres.PageSetup.SlideHeight = 540
for ($i = 1; $i -le $n; $i++) {
  $s = $pres.Slides.Add($i, 12)
  $null = $s.Shapes.AddPicture((Join-Path $dir "s$i.png"), 0, -1, 0, 0, 960, 540)
  $s.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = $notes[$i - 1]
}
if (Test-Path $out) { Remove-Item $out }
$pres.SaveAs($out, 24); $pres.Close(); $pp.Quit()
"""


def chrome(*arg):
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--allow-file-access-from-files", "--hide-scrollbars",
                    *arg], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def numara_ekle(kaynak: Path, hedef: Path, numara: str | None):
    """HTML'deki boş <span class="ogrno"></span> alanını numarayla doldurup kaynağın yanına geçici kopya yazar
    (göreli görsel yolları bozulmasın diye aynı klasörde)."""
    t = kaynak.read_text(encoding="utf-8")
    if numara:
        assert '<span class="ogrno"></span>' in t, f"{kaynak}: numara alanı yok"
        t = t.replace('<span class="ogrno"></span>', f'<span class="ogrno"> · {html.escape(numara)}</span>')
    hedef.write_text(t, encoding="utf-8")


def pdf(html_yol: Path, cikti: Path):
    chrome("--no-pdf-header-footer", f"--print-to-pdf={cikti}", html_yol.as_uri())
    sayfa = max(int(x) for x in re.findall(rb"/Count (\d+)", cikti.read_bytes()))
    print(f"{cikti.relative_to(KOK)}: {sayfa} sayfa")
    return sayfa


def pptx(html_yol: Path, cikti: Path):
    t = html_yol.read_text(encoding="utf-8")
    slaytlar = re.findall(r'<section class="slayt[^"]*".*?</section>', t, re.S)
    notlar = []
    for s in slaytlar:
        m = re.search(r'<aside class="not">(.*?)</aside>', s, re.S)
        notlar.append(re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m.group(1)))).strip() if m else "")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for i in range(1, len(slaytlar) + 1):  # ?temiz: gezinme yardımı gizli; 1.5× → 1920×1080
            chrome("--force-device-scale-factor=1.5", "--window-size=1280,720", "--virtual-time-budget=4000",
                   f"--screenshot={d / f's{i}.png'}", f"{html_yol.as_uri()}?temiz#{i}")
        (d / "notlar.json").write_text(json.dumps(notlar, ensure_ascii=False), encoding="utf-8")
        (d / "yap.ps1").write_text(PS_PPTX, encoding="utf-8-sig")
        subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(d / "yap.ps1"),
                        str(d), str(cikti), str(len(slaytlar))], check=True)
    print(f"{cikti.relative_to(KOK)}: {len(slaytlar)} slayt (notlarla)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teslim", action="store_true", help="teslim/ altına öğrenci numaralı kopyalar")
    a = ap.parse_args()
    numara = None
    hedef = {"rapor": KOK / "rapor", "sunum": KOK / "sunum"}
    if a.teslim:
        bilgi = KOK / "teslim" / "ogrenci.txt"
        m = re.search(r"No:\s*(\S+)", bilgi.read_text(encoding="utf-8")) if bilgi.exists() else None
        if not m:
            sys.exit("teslim/ogrenci.txt içinde 'Öğrenci No: ...' satırı yok")
        numara = m.group(1)
        hedef = {"rapor": KOK / "teslim", "sunum": KOK / "teslim"}
    for ad in ("rapor", "sunum"):
        kaynak = KOK / ad / f"{ad}.html"
        gecici = kaynak.with_name(f".{ad}_cikti.html")
        try:
            numara_ekle(kaynak, gecici, numara)
            sayfa = pdf(gecici, hedef[ad] / f"{ad}.pdf")
            if ad == "rapor" and sayfa > 3:
                print("UYARI: rapor 3 sayfayı aşıyor")
            if ad == "sunum":
                pptx(gecici, hedef[ad] / "sunum.pptx")
        finally:
            gecici.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
