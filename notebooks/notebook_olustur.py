"""egitim_colab.ipynb dosyasını üretir (hücreleri düz Python olarak burada tutmak sürüm kontrolünü kolaylaştırır).

Kullanım:  python notebooks/notebook_olustur.py
"""
import json
from pathlib import Path

HUCRELER = []


def md(s):
    HUCRELER.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def kod(s):
    HUCRELER.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                     "source": s.strip("\n")})


md(r"""
# Gölgeli Rota Bulucu — Ağaç örtüsü segmentasyonu (Colab eğitimi)

Bu notebook, hava/drone fotoğrafından **ağaç taçlarını** piksel piksel bulan iki model eğitir ve karşılaştırır:

| Model | Tür | Not |
|---|---|---|
| **U-Net (ResNet34)** | CNN (evrişimli sinir ağı) | encoder ImageNet ön eğitimli |
| **SegFormer (MiT-B2)** | Transformer | encoder ImageNet ön eğitimli, boyutu U-Net-R34'e yakın (~25M parametre) |
| restor/tcd-segformer-mit-b2 | Transformer, **hazır** | veri setinin yazarlarının tam veriyle eğittiği model → üst referans (baseline) |
| ExG kuralı | eşik kuralı | "yeşilse ağaçtır" (2G − R − B), derin öğrenme yok → alt referans |

**Veri:** [restor/tcd](https://huggingface.co/datasets/restor/tcd) (OAM-TCD, CC-BY-4.0): 0.1 m/piksel, 2048×2048 drone/hava
görüntüleri ve elle çizilmiş ağaç örtüsü maskeleri. Colab süresine sığsın diye eğitimde 7 parçanın 2'si kullanılır.

**Uyarlama (Osmaniye için):** Hedef sahne Osmaniye (Şubat 2023, ~0.12 m/piksel, kış: uzun gölgeler, bazı ağaçlar yapraksız).
Bu yüzden eğitimde (1) 0.65–1.15 ölçek artırma, (2) renk oynatma + gri tonlama, (3) yapay gölge kullanılır.

**Çıktılar** (sonda indirilecek): `unet_r34.onnx`, `segformer_b2.onnx`, `restor_b2.onnx`, `sonuclar.json`, `egitim_egrisi.png`.
Bunları proje klasöründe `golge-rota/modeller/` içine koy.

> Çalışma zamanı: **Runtime → Change runtime type → T4 GPU**. Toplam süre ~60–80 dk.

> **Oturum koparsa emek kaybolmaz:** ilk hücre Google Drive'ı bağlar (izin penceresine onay ver). Eğitim her doğrulamada
> (500 iterasyonda bir, ~5 dk) checkpoint'i `MyDrive/golge-rota/<ad>_checkpoint.pt`'ye yazar; biten model
> `MyDrive/golge-rota/<ad>.pt` olur. Koptuğunda yeni oturumda yine **Runtime → Run all** de: biten model yüklenir,
> yarım kalan checkpoint'ten devam eder. Sonuçlar (`modeller.zip`) de Drive'a kopyalanır.
""")

kod(r"""
# 1) Kurulum ve GPU kontrolü
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip -q install "segmentation-models-pytorch>=0.5" onnx onnxruntime
import torch, segmentation_models_pytorch as smp, transformers
print("torch", torch.__version__, "| smp", smp.__version__, "| transformers", transformers.__version__,
      "| GPU:", torch.cuda.is_available())

# Google Drive: checkpoint'ler ve sonuçlar buraya yazılır (oturum koparsa kaldığı yerden devam edilir)
import os
try:
    from google.colab import drive
    drive.mount("/content/drive")
    KAYIT = "/content/drive/MyDrive/golge-rota"
except Exception as e:
    print("Drive bağlanamadı, yalnız yerel diske kaydedilecek (oturum koparsa kaybolur):", e)
    KAYIT = "/content/kayit"
os.makedirs(KAYIT, exist_ok=True)
print("kayıt klasörü:", KAYIT, "| içindekiler:", sorted(os.listdir(KAYIT)))
""")

kod(r"""
# 2) Ayarlar
AYAR = dict(
    egitim_parcalari=2,      # 7 eğitim parquet dosyasından kaçı (her biri ~550 görüntü, ~460 MB)
    kirp=512,                # eğitim parçası boyutu (piksel)
    olcek=(0.65, 1.15),      # <1: uzaklaştır (daha kaba çözünürlük). Osmaniye z20 ≈ 0.84
    batch=8,
    iterasyon={"unet_r34": 4000, "segformer_b2": 4000},
    lr={"unet_r34": 3e-4, "segformer_b2": 2e-4},
    dogrulama_her=500,
    tohum=42,
)
import random, numpy as np
random.seed(AYAR["tohum"]); np.random.seed(AYAR["tohum"]); torch.manual_seed(AYAR["tohum"])
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"
""")

kod(r"""
# 3) Veriyi indir (yalnızca gereken parquet dosyaları)
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

def parca_oku(ad):
    yol = hf_hub_download("restor/tcd", f"data/{ad}", repo_type="dataset")
    t = pq.read_table(yol, columns=["image_id", "image", "annotation", "validation_fold", "biome_name"]).to_pylist()
    return [dict(id=r["image_id"], img=r["image"]["bytes"], mask=r["annotation"]["bytes"],
                 fold=r["validation_fold"], biome=r["biome_name"]) for r in t]

egitim_ham = []
for i in range(AYAR["egitim_parcalari"]):
    egitim_ham += parca_oku(f"train-0000{i}-of-00007.parquet")
test = parca_oku("test-00000-of-00001.parquet")
dogrulama = [r for r in egitim_ham if r["fold"] == 0]     # görüntü bazlı bölme: aynı görüntü iki kümede olmaz
egitim = [r for r in egitim_ham if r["fold"] != 0]
print(f"eğitim {len(egitim)}, doğrulama {len(dogrulama)}, test {len(test)} görüntü")
assert len(egitim) > 100 and len(dogrulama) > 20 and len(test) > 50, "veri bölmesi beklenmedik"
""")

kod(r"""
# 4) Görüntü çözme ve veri artırma (augmentation)
import cv2
cv2.setNumThreads(0)
ORT = np.array([0.485, 0.456, 0.406], np.float32) * 255   # ImageNet ortalaması (RGB)
SS = np.array([0.229, 0.224, 0.225], np.float32) * 255    # ImageNet standart sapması

import io
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

def coz(r):
    img = cv2.imdecode(np.frombuffer(r["img"], np.uint8), cv2.IMREAD_COLOR)
    img = np.array(Image.open(io.BytesIO(r["img"])).convert("RGB")) if img is None else img[:, :, ::-1]  # BGR -> RGB
    m = np.array(Image.open(io.BytesIO(r["mask"])))
    if m.ndim == 3:
        m = m[..., :3].max(2)            # alfa kanalı varsa yok say (alfa=255 her yeri ağaç yapardı)
    return np.ascontiguousarray(img), (m > 0).astype(np.uint8)                              # 1 = ağaç

# Maske biçimini ilk örneklerde doğrula (sessiz hata olmasın)
for r in egitim[:3]:
    _i, _m = coz(r); _ham = np.array(Image.open(io.BytesIO(r["mask"])))
    print("görüntü", _i.shape, _i.dtype, "| maske", _ham.shape, _ham.dtype, "değerler", np.unique(_ham)[:8], "| ağaç oranı", _m.mean().round(3))
    assert _i.shape[:2] == _m.shape and 0 < _m.mean() < 0.98, "maske beklenmedik biçimde"

def renk_oynat(x, rng):
    x = x.astype(np.float32)
    x = (x - x.mean()) * rng.uniform(0.75, 1.25) + x.mean() * rng.uniform(0.75, 1.25)   # kontrast, parlaklık
    gri = x.mean(2, keepdims=True)
    x = gri + (x - gri) * rng.uniform(0.6, 1.3)                                         # doygunluk
    if rng.random() < 0.1:                                                              # gri tonlama: rengi ezberleme
        x = np.repeat(x.mean(2, keepdims=True), 3, 2)
    if rng.random() < 0.3:                                                              # yapay gölge (kış güneşi)
        h, w = x.shape[:2]
        maske = np.zeros((h, w), np.float32)
        pts = rng.integers(0, max(h, w), (rng.integers(3, 7), 2)).astype(np.int32)
        cv2.fillPoly(maske, [cv2.convexHull(pts)], 1.0)
        maske = cv2.GaussianBlur(maske, (31, 31), 0)[..., None]
        x = x * (1 - maske * rng.uniform(0.3, 0.6))
    return np.clip(x, 0, 255)

class TCD(torch.utils.data.Dataset):
    def __init__(self, satirlar, egit):
        self.s, self.egit = satirlar, egit
    def __len__(self):
        return len(self.s) * (8 if self.egit else 1)      # eğitimde her görüntüden farklı rastgele kesitler
    def __getitem__(self, i):
        rng = np.random.default_rng()
        img, m = coz(self.s[i % len(self.s)])
        k = AYAR["kirp"]
        if self.egit:
            o = rng.uniform(*AYAR["olcek"]); c = min(int(k / o), img.shape[0], img.shape[1])
            y, x = rng.integers(0, img.shape[0] - c + 1), rng.integers(0, img.shape[1] - c + 1)
            img = cv2.resize(img[y:y+c, x:x+c], (k, k), interpolation=cv2.INTER_AREA if c > k else cv2.INTER_LINEAR)
            m = cv2.resize(m[y:y+c, x:x+c], (k, k), interpolation=cv2.INTER_NEAREST)
            if rng.random() < 0.5: img, m = img[:, ::-1], m[:, ::-1]
            r = rng.integers(4); img, m = np.rot90(img, r), np.rot90(m, r)
            img = renk_oynat(img, rng)
        else:                                               # doğrulama: ortadan 1024×1024
            y0, x0 = max((img.shape[0] - 1024) // 2, 0), max((img.shape[1] - 1024) // 2, 0)
            img, m = img[y0:y0+1024, x0:x0+1024], m[y0:y0+1024, x0:x0+1024]
        x = ((np.asarray(img, np.float32) - ORT) / SS).transpose(2, 0, 1)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(m))[None].float()

yukle = lambda s, egit, b: torch.utils.data.DataLoader(TCD(s, egit), batch_size=b, shuffle=egit, num_workers=2,
                                                       pin_memory=True, drop_last=egit, persistent_workers=egit)
# Bir örneğe bakalım
import matplotlib.pyplot as plt
x, y = TCD(egitim, True)[0]
plt.figure(figsize=(8, 4)); plt.subplot(121); plt.imshow(np.clip(x.numpy().transpose(1, 2, 0) * SS + ORT, 0, 255).astype(np.uint8))
plt.title("artırılmış görüntü"); plt.axis("off"); plt.subplot(122); plt.imshow(y[0], cmap="Greens"); plt.title("ağaç maskesi"); plt.axis("off")
""")

kod(r"""
# 5) Modeller, kayıp fonksiyonu ve metrikler
def model_kur(ad):
    if ad == "unet_r34":
        return smp.Unet("resnet34", encoder_weights="imagenet", classes=1)
    if ad == "segformer_b2":
        return smp.Segformer("mit_b2", encoder_weights="imagenet", classes=1)
    raise ValueError(ad)

bce = torch.nn.BCEWithLogitsLoss()
def kayip(logit, y):
    # BCE piksel başına doğru sınıfı öğretir; Dice örtüşmeyi (IoU benzeri) doğrudan büyütür, sınıf dengesizliğine dayanıklı
    logit = logit.float()                     # FP16'da sigmoid/toplam hassasiyet kaybını önle
    p = torch.sigmoid(logit)
    dice = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)
    return bce(logit, y) + dice.mean()

class Sayac:
    # Bütün pikselleri toplayarak hesaplar (görüntü başına ortalama değil): TP/FP/FN/TN
    def __init__(self): self.tp = self.fp = self.fn = self.tn = 0
    def ekle(self, tahmin, gercek):
        t, g = tahmin.bool(), gercek.bool()
        self.tp += (t & g).sum().item(); self.fp += (t & ~g).sum().item()
        self.fn += (~t & g).sum().item(); self.tn += (~t & ~g).sum().item()
    def sonuc(self):
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        return dict(IoU=tp / max(tp + fp + fn, 1), F1=2 * tp / max(2 * tp + fp + fn, 1),
                    kesinlik=tp / max(tp + fp, 1), duyarlilik=tp / max(tp + fn, 1),
                    dogruluk=(tp + tn) / max(tp + fp + fn + tn, 1))
""")

kod(r"""
# 6) Eğitim döngüsü (karışık hassasiyet / AMP, cosine öğrenme oranı)
import time, math, copy, os, json
GECMIS = {}

@torch.no_grad()
def dogrula(model, ld):
    model.eval(); s = Sayac()
    for x, y in ld:
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(x.to(CIHAZ, non_blocking=True))
        s.ekle(p.float() > 0, y.to(CIHAZ))
    model.train(); return s.sonuc()

def kaydet(nesne, yol):   # yarım yazılmış dosya kalmasın: önce geçici dosyaya yaz, sonra tek adımda yeniden adlandır
    torch.save(nesne, yol + ".tmp"); os.replace(yol + ".tmp", yol)

def egit(ad):
    model = model_kur(ad).to(CIHAZ)
    for yol in (f"{KAYIT}/{ad}.pt", f"{ad}.pt"):   # eğitimi önceden bitmiş (Drive'da ya da elle yüklenmiş): yeniden eğitme
        if os.path.exists(yol):
            model.load_state_dict(torch.load(yol, map_location=CIHAZ))
            g = yol[:-3] + "_gecmis.json"
            if os.path.exists(g):
                with open(g) as fg:
                    GECMIS[ad] = json.load(fg)
            print(f"{ad}: kayıtlı ağırlıklar yüklendi ({yol}), eğitim atlandı")
            return model.eval()
    opt = torch.optim.AdamW(model.parameters(), lr=AYAR["lr"][ad], weight_decay=1e-4)
    N = AYAR["iterasyon"][ad]
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=AYAR["lr"][ad], total_steps=N, pct_start=0.05)
    olcek = torch.amp.GradScaler("cuda")
    ld, ld_d = yukle(egitim, True, AYAR["batch"]), yukle(dogrulama, False, 2)
    gecmis, en_iyi, t0, it = [], (-1, None), time.time(), 0
    ck = f"{KAYIT}/{ad}_checkpoint.pt"
    if os.path.exists(ck):   # yarım kalan eğitim: model, optimizer, öğrenme oranı takvimi ve AMP ölçeği geri yüklenir
        c = torch.load(ck, map_location="cpu", weights_only=False)   # CPU'ya: en iyi kopya GPU belleğini işgal etmesin
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])   # optimizer durumu parametrelerin cihazına taşınır
        sch.load_state_dict(c["sch"]); olcek.load_state_dict(c["olcek"])
        it, gecmis, en_iyi = c["it"], c["gecmis"], c["en_iyi"]
        del c
        assert sch.total_steps == N, "AYAR['iterasyon'] değişmiş: checkpoint'i sil ya da eski değeri kullan"
        print(f"{ad}: checkpoint'ten devam ediliyor, it {it}/{N} (en iyi doğrulama IoU {en_iyi[0]:.3f})")
    while it < N:
        for x, y in ld:
            x, y = x.to(CIHAZ, non_blocking=True), y.to(CIHAZ, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                L = kayip(model(x), y)
            opt.zero_grad(set_to_none=True); olcek.scale(L).backward()
            s0 = olcek.get_scale(); olcek.step(opt); olcek.update()
            if olcek.get_scale() >= s0:   # taşma (inf/nan) yüzünden adım atlandıysa öğrenme oranını ilerletme
                sch.step()
            it += 1
            if it % AYAR["dogrulama_her"] == 0 or it == N:
                m = dogrula(model, ld_d); gecmis.append(dict(it=it, kayip=L.item(), **m))
                print(f"{ad} it {it}/{N}  kayıp {L.item():.3f}  doğrulama IoU {m['IoU']:.3f}  F1 {m['F1']:.3f}  ({(time.time()-t0)/60:.1f} dk)")
                if m["IoU"] > en_iyi[0]:
                    en_iyi = (m["IoU"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                kaydet(dict(model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(),
                            olcek=olcek.state_dict(), it=it, gecmis=gecmis, en_iyi=en_iyi), ck)
                print(f"   checkpoint kaydedildi → {ck}")
            if it >= N: break
    model.load_state_dict(en_iyi[1])
    for yol in (f"{ad}.pt", f"{KAYIT}/{ad}.pt"):
        kaydet(en_iyi[1], yol)
        with open(yol[:-3] + "_gecmis.json", "w") as fg:
            json.dump(gecmis, fg)
    GECMIS[ad] = gecmis
    return model.eval()

MODELLER = {}
MODELLER["unet_r34"] = egit("unet_r34")
""")

kod(r"""
MODELLER["segformer_b2"] = egit("segformer_b2")
""")

kod(r"""
# 7) Hazır model (restor) ve ExG kuralı
from transformers import SegformerForSemanticSegmentation

class RestorSarmal(torch.nn.Module):
    # restor modeli 2 sınıf verir ve çıktısı girdi boyutunun 1/4'üdür: ağaç olasılığını tam boyuta büyütüp logit'e çeviririz
    def __init__(self):
        super().__init__()
        self.m = SegformerForSemanticSegmentation.from_pretrained("restor/tcd-segformer-mit-b2")
    def forward(self, x):
        z = self.m(pixel_values=x).logits
        z = torch.nn.functional.interpolate(z, scale_factor=4.0, mode="bilinear", align_corners=False)  # ONNX'te dinamik boyut için
        return (z[:, 1:2] - z[:, 0:1])          # log(p_ağaç / p_arka) = sigmoid'e girecek logit
MODELLER["restor_b2"] = RestorSarmal().to(CIHAZ).eval()

def exg_skor(x):
    # x normalize edilmiş tensor -> RGB 0..255'e geri dön; ExG = 2g - r - b (renk oranlarıyla)
    rgb = x * torch.tensor(SS, device=x.device)[:, None, None] + torch.tensor(ORT, device=x.device)[:, None, None]
    s = rgb.sum(1, keepdim=True) + 1e-3
    r, g, b = rgb[:, 0:1] / s, rgb[:, 1:2] / s, rgb[:, 2:3] / s
    return 2 * g - r - b

# ExG eşiğini doğrulama kümesinde seç (adil olsun diye)
@torch.no_grad()
def exg_esik_sec():
    ld = yukle(dogrulama, False, 2); adaylar = np.linspace(-0.05, 0.25, 31); S = [Sayac() for _ in adaylar]
    for x, y in ld:
        e = exg_skor(x.to(CIHAZ)); y = y.to(CIHAZ)
        for s, a in zip(S, adaylar): s.ekle(e > a, y)
    iou = [s.sonuc()["IoU"] for s in S]; return float(adaylar[int(np.argmax(iou))])
EXG_ESIK = exg_esik_sec(); print("ExG eşiği", EXG_ESIK)
""")

kod(r"""
# 8) TEST: resmi test kümesi, tam 2048×2048 görüntü 1024'lük parçalarda (GPU belleği için)
def parcali(fn, x, k=1024):
    p = torch.zeros((x.shape[0], 1, *x.shape[2:]), dtype=torch.bool, device=x.device)
    for i in range(0, x.shape[2], k):
        for j in range(0, x.shape[3], k):
            p[..., i:i+k, j:j+k] = fn(x[..., i:i+k, j:j+k])
    return p

@torch.no_grad()
def test_et(fn, adet=None):
    s = Sayac(); biyom = {}
    for r in test[:adet]:
        img, m = coz(r)
        x = torch.from_numpy(((img.astype(np.float32) - ORT) / SS).transpose(2, 0, 1)).to(CIHAZ)[None]
        y = torch.from_numpy(m).to(CIHAZ)[None, None]
        p = parcali(fn, x)
        s.ekle(p, y)
        b = biyom.setdefault(r["biome"] or "?", Sayac()); b.ekle(p, y)
    return s.sonuc(), {k: v.sonuc()["IoU"] for k, v in biyom.items()}

def model_fn(model):
    def f(x):
        with torch.autocast("cuda", dtype=torch.float16):
            return model(x).float() > 0
    return f

SONUC = {}
SONUC["ExG kuralı"] = test_et(lambda x: exg_skor(x) > EXG_ESIK)
for ad in ["unet_r34", "segformer_b2", "restor_b2"]:
    SONUC[ad] = test_et(model_fn(MODELLER[ad]))
print("| Yöntem | IoU | F1 | Kesinlik | Duyarlılık | Doğruluk |\n|---|---|---|---|---|---|")
for ad, (m, _) in SONUC.items():
    print(f"| {ad} | {m['IoU']:.3f} | {m['F1']:.3f} | {m['kesinlik']:.3f} | {m['duyarlilik']:.3f} | {m['dogruluk']:.3f} |")
""")

kod(r"""
# 9) Ölçek dayanıklılığı: test görüntülerini Osmaniye çözünürlüğüne (≈0.12 m) ve daha kabasına küçültünce ne oluyor?
@torch.no_grad()
def olcekli_test(fn, o, adet=120):
    s = Sayac()
    for r in test[:adet]:
        img, m = coz(r)
        k = int(2048 * o) // 32 * 32
        img = cv2.resize(img, (k, k), interpolation=cv2.INTER_AREA); m = cv2.resize(m, (k, k), interpolation=cv2.INTER_NEAREST)
        x = torch.from_numpy(((img.astype(np.float32) - ORT) / SS).transpose(2, 0, 1)).to(CIHAZ)[None]
        s.ekle(parcali(fn, x), torch.from_numpy(m).to(CIHAZ)[None, None])
    return s.sonuc()["IoU"]
OLCEK = {}
for ad in ["unet_r34", "segformer_b2", "restor_b2"]:
    OLCEK[ad] = {f"{0.1/o:.2f} m": olcekli_test(model_fn(MODELLER[ad]), o) for o in (1.0, 0.84, 0.5)}
    print(ad, OLCEK[ad])
""")

kod(r"""
# 10) Eğitim eğrisi ve örnek tahminler
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
for ad, g in GECMIS.items():
    ax[0].plot([h["it"] for h in g], [h["kayip"] for h in g], label=ad); ax[1].plot([h["it"] for h in g], [h["IoU"] for h in g], label=ad)
ax[0].set_title("eğitim kaybı"); ax[1].set_title("doğrulama IoU"); ax[0].set_xlabel("iterasyon"); ax[1].set_xlabel("iterasyon"); ax[1].legend()
plt.tight_layout(); plt.savefig("egitim_egrisi.png", dpi=130); plt.show()

r = test[7]; img, m = coz(r)
x = torch.from_numpy(((img[:1024, :1024].astype(np.float32) - ORT) / SS).transpose(2, 0, 1)).to(CIHAZ)[None]
fig, ax = plt.subplots(1, 5, figsize=(18, 4))
ax[0].imshow(img[:1024, :1024]); ax[0].set_title("görüntü"); ax[1].imshow(m[:1024, :1024], cmap="Greens"); ax[1].set_title("gerçek")
for a, ad in zip(ax[2:], ["unet_r34", "segformer_b2", "restor_b2"]):
    a.imshow(model_fn(MODELLER[ad])(x)[0, 0].cpu(), cmap="Greens"); a.set_title(ad)
for a in ax: a.axis("off")
plt.tight_layout(); plt.savefig("ornek_tahmin.png", dpi=110); plt.show()
""")

kod(r"""
# 11) ONNX'e aktar: laptopta onnxruntime ile (torch kurmadan) Osmaniye görüntüsünde çalıştırmak için.
# Sarmal: girdi RGB 0..255 float (N,3,H,W) -> normalizasyon içeride -> çıktı ağaç olasılığı (N,1,H,W)
class OnnxSarmal(torch.nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m
        self.register_buffer("ort", torch.tensor(ORT).view(1, 3, 1, 1)); self.register_buffer("ss", torch.tensor(SS).view(1, 3, 1, 1))
    def forward(self, x):
        return torch.sigmoid(self.m((x - self.ort) / self.ss))

import onnxruntime as ort
for ad in ["unet_r34", "segformer_b2", "restor_b2"]:
    s = OnnxSarmal(MODELLER[ad]).float().cpu().eval()
    ornek = torch.rand(1, 3, 512, 512) * 255
    torch.onnx.export(s, ornek, f"{ad}.onnx", input_names=["rgb"], output_names=["olasilik"], opset_version=17,
                      dynamic_axes={"rgb": {0: "n", 2: "h", 3: "w"}, "olasilik": {0: "n", 2: "h", 3: "w"}}, dynamo=False)
    # doğrulama: ONNX çıktısı PyTorch ile aynı mı? İzleme boyutundan FARKLI boyutlarda da dene (dinamik boyut çalışıyor mu)
    oturum = ort.InferenceSession(f"{ad}.onnx")
    for h, w in ((512, 512), (1024, 1024), (640, 768)):
        g = torch.rand(1, 3, h, w) * 255
        with torch.no_grad(): t = s(g).numpy()
        o = oturum.run(None, {"rgb": g.numpy()})[0]
        assert o.shape == t.shape, f"{ad} {h}x{w}: ONNX şekli {o.shape} ≠ {t.shape}"
        print(f"{ad} {h}x{w}: ONNX en büyük fark {float(np.abs(o - t).max()):.2e}")
    MODELLER[ad].to(CIHAZ)
""")

kod(r"""
# 12) Sonuçları kaydet ve indir
import json
with open("sonuclar.json", "w") as f:
    json.dump(dict(ayar=AYAR, test={k: v[0] for k, v in SONUC.items()}, test_biyom={k: v[1] for k, v in SONUC.items()},
                   olcek=OLCEK, gecmis=GECMIS, exg_esik=EXG_ESIK,
                   veri=dict(egitim=len(egitim), dogrulama=len(dogrulama), test=len(test))),
              f, ensure_ascii=False, indent=1)
!zip -q modeller.zip unet_r34.onnx segformer_b2.onnx restor_b2.onnx sonuclar.json egitim_egrisi.png ornek_tahmin.png
import shutil
shutil.copy("modeller.zip", f"{KAYIT}/modeller.zip")   # tarayıcı indirmesi kaçarsa Drive'da durur
print("Drive'a kopyalandı:", f"{KAYIT}/modeller.zip")
from google.colab import files
files.download("modeller.zip")
""")


def main():
    nb = {"cells": HUCRELER, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                          "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                          "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    for h in nb["cells"]:  # ipynb kaynakları satır listesi olarak saklanır
        h["source"] = [s + "\n" for s in h["source"].split("\n")]
        h["source"][-1] = h["source"][-1].rstrip("\n")
    hedef = Path(__file__).with_name("egitim_colab.ipynb")
    hedef.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("yazıldı:", hedef)


if __name__ == "__main__":
    main()
