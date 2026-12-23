"""Rapor ve sunum çıktılarını üretir: rapor/rapor.pdf ve sunum/sunum.pdf.

Kullanım:
  python scripts/cikti_hazirla.py            # repodaki sürümler (öğrenci numarasız)
  python scripts/cikti_hazirla.py --teslim   # teslim/ altına numaralı kopyalar (numara teslim/ogrenci.txt'den okunur)

Gerekenler (Windows): Google Chrome (rapor HTML → PDF), Microsoft PowerPoint (sunum pptx → PDF, COM üzerinden).
Sunumun kaynağı düzenlenebilir sunum/sunum.pptx; sunum/sunum.html aynı içeriğin canlı uygulamalı tarayıcı sürümüdür.
--teslim modunda pptx kopyasının kapağında adın yanına öğrenci numarası eklenir.
"""
import argparse
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PS_SUNUM = r"""
$ErrorActionPreference = "Stop"
$src = $args[0]; $pptxOut = $args[1]; $pdfOut = $args[2]; $no = $args[3]
$pp = New-Object -ComObject PowerPoint.Application
$pres = $pp.Presentations.Open($src, $true, $false, $false)
if ($no) {
  $bulundu = $false
  foreach ($sh in $pres.Slides(1).Shapes) {
    if ($sh.HasTextFrame) {
      $f = $sh.TextFrame.TextRange.Find("Yusuf Eren Kurul")
      if ($f) { $null = $f.InsertAfter(" · " + $no); $bulundu = $true; break }
    }
  }
  if (-not $bulundu) { throw "kapakta ad bulunamadı" }
  if (Test-Path $pptxOut) { Remove-Item $pptxOut }
  $pres.SaveCopyAs($pptxOut)
}
if (Test-Path $pdfOut) { Remove-Item $pdfOut }
$pres.SaveAs($pdfOut, 32)
$n = $pres.Slides.Count; $pres.Close(); $pp.Quit(); Write-Output $n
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


def sunum(hedef: Path, numara: str | None):
    """sunum/sunum.pptx → PDF (PowerPoint); numara verilirse kapağa ekli pptx kopyası da yazılır."""
    with tempfile.TemporaryDirectory() as d:
        ps = Path(d) / "sunum.ps1"
        ps.write_text(PS_SUNUM, encoding="utf-8-sig")
        r = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps),
                            str(KOK / "sunum" / "sunum.pptx"), str(hedef / "sunum.pptx"), str(hedef / "sunum.pdf"),
                            numara or ""], check=True, capture_output=True, text=True)
    print(f"{(hedef / 'sunum.pdf').relative_to(KOK)}: {r.stdout.strip()} slayt"
          + (f" · {(hedef / 'sunum.pptx').relative_to(KOK)} (numaralı)" if numara else ""))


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
    kaynak = KOK / "rapor" / "rapor.html"
    gecici = kaynak.with_name(".rapor_cikti.html")
    try:
        numara_ekle(kaynak, gecici, numara)
        if pdf(gecici, hedef["rapor"] / "rapor.pdf") > 3:
            print("UYARI: rapor 3 sayfayı aşıyor")
    finally:
        gecici.unlink(missing_ok=True)
    sunum(hedef["sunum"], numara)


if __name__ == "__main__":
    main()
