# Gölgeli Rota Bulucu

**Drone görüntüsünden ağaç segmentasyonu ile gölgeli yaya rotası** · Deep Learning dersi final projesi · Yusuf Eren Kurul · 2026

[![Uygulama: 15 Temmuz 17:00, Osmaniye merkez. Kırmızı kesikli en kısa rota, yeşil gölgeli rota](notlar/gorseller/uygulama_ekran.png)](https://yerenk.github.io/golgeli-rota-bulucu-deep-learning/demo/)

*15 Temmuz 17:00, Osmaniye merkez: kırmızı kesikli en kısa rota, yeşil gölgeli rota. Görsele tıklayınca uygulama açılır.*

Yayalar için, **şu anki** (ya da seçilen) güneşe ve havaya göre yazın en gölgeli, kışın en güneşli rotayı bulan web uygulaması.
Gölge kaynakları binalar ve ağaçlardır. Ağaçları drone ortofotosundan **kendi eğittiğimiz segmentasyon modelleri**
(U-Net-ResNet34, SegFormer-B2) çıkarır. Meta+WRI CHM v2 hazır ağaç haritası karşılaştırma ölçütü (baseline) olarak kullanılır.

Sahne: **Osmaniye merkez** (OpenAerialMap drone ortofotosu, 0.12 m, 14.02.2023). Rapordaki sayılar 15 Temmuz içindir;
uygulama gölgeyi yılın her günü ve her dakikası için tarayıcıda hesaplar.

## Uygulama

**Tanıtım:** https://yerenk.github.io/golgeli-rota-bulucu-deep-learning/ ·
**Uygulama:** https://yerenk.github.io/golgeli-rota-bulucu-deep-learning/demo/

Yerelde `demo/index.html` dosyasını tarayıcıda açmak yeterlidir (kurulum yok). İnternet yoksa hava verisi gelmez;
saat cihazdan alınır, gölge ve rota yine hesaplanır.

- **Şimdi** (varsayılan): İstanbul saati ve Open-Meteo'dan anlık bulut, sıcaklık, UV. Saat dakikada bir ilerler.
  **Yaz günü**: rapordaki 15 Temmuz. **Tarih seç**: herhangi bir gün; 7 gün içindeyse Open-Meteo saatlik tahmini kullanılır.
- **Ne arıyorsun?** Otomatik (hissedilen ≥ 20 °C ya da UV ≥ 6 → gölge, değilse güneş), Gölge ya da Güneş.
- Haritada iki noktaya tıklayın ya da bir örnek seçin (`❄`: kış örneği). Kırmızı kesikli en kısa rota, yeşil gölgeli
  (turuncu: güneşli) rotadır. Kart, yürüme süresini ve güneşte kalan farkı gösterir.
- **Modelleri karşılaştır**: U-Net, SegFormer, SegFormer + Meta boyu, restor, Meta, yalnız binalar. Perde ile drone
  görüntüsü ve modelin ağaç maskesi yan yana. **Ayarlar**: zemin gölgesi katmanı, bulut, β.
- Durum adres çubuğunda: `demo/#a=1228&b=579&mod=yaz&saat=17:00&golge=1` (ayrıca `mod=plan&tarih=YYYY-MM-DD`,
  `tercih=golge|gunes`, `bulut=0–100`, `kiyas=1`).

**Gölge motoru** (`demo/motor.js`): Python çekirdeğinin (`src/golge/`) birebir JavaScript karşılığıdır. Gölge yalnız yol
örnek noktalarında (96 bin nokta) hesaplanır, rota başına ~25–60 ms. Python ile eşlik testleri (`tests/test_golge.py`):
motor, 15 Temmuz'un 27 anındaki ön-hesap tablolarını bit bit yeniden üretir; kış, gece ve alçak güneş anlarında da aynı
sonucu verir; Dijkstra rotaları networkx ile aynıdır.

## Yöntem

1. **Ağaç segmentasyonu** (`notebooks/egitim_colab.ipynb`, Colab, T4):
   - U-Net-ResNet34 ve SegFormer-B2, OAM-TCD veri setinin 2/7 parçasıyla eğitildi: 512 px kırpma, ölçek
     augmentasyonu 0.65–1.15, 4000 iterasyon.
   - Modeller ONNX'e aktarıldı. Laptopta CPU'da kayan pencereyle (1024 px) çalışır.
2. **Gölge:**
   - Güneş konumu NOAA formülleriyle hesaplanır.
   - Gölge, 0.6 m ızgarada yükseklik haritası üzerinde ray-march ile bulunur.
   - Bina boyu sırasıyla OSM `height`/`building:levels` etiketinden, yoksa GlobalBuildingAtlas LoD1'den (en az 3 m),
     o da yoksa 5 kat varsayımından gelir.
   - Model maskesindeki ağaçlara sabit 8 m boy verilir. "Hibrit" kaynaklarda ağacın yeri yine modelden gelir, boyu Meta
     CHM'den alınır (Meta o noktada boy vermiyorsa 8 m). Model ∪ Meta birleşimi denendi ama el etiketinde IoU'yu 0.31'e
     düşürdüğü için bırakıldı: Meta'nın yanlış pozitifleri gölgeyi şişiriyordu.
3. **Rota:**
   - OSM yaya ağında Dijkstra kullanılır. Maliyet: `uzunluk × (1 + β·(1 − bulut)·güneşte_kalan_oran)`; güneş aranırken
     `uzunluk × (1 + β·(1 − bulut)·(1 − güneşte_kalan_oran))`. Maliyet hiç negatif olmaz.
   - Δ m'lik gölgeli bir sapma s m güneşi siliyorsa, Δ < β_etkin·s olduğunda seçilir.
   - Bir yol parçasının güneş payı iki kaldırımdan, gölge aranırken gölgeli olanı, güneş aranırken güneşli olanıdır.

## Sonuçlar

**OAM-TCD test seti** (439 görüntü, IoU):

| Kaynak | IoU |
|---|---|
| ExG "yeşilse ağaç" kuralı | 0.453 |
| U-Net-R34 (bizim) | 0.765 |
| SegFormer-B2 (bizim) | 0.782 |
| restor SegFormer-B2 (hazır, OAM-TCD'nin tamamıyla eğitilmiş) | 0.805 |

**Osmaniye el etiketi** (0.12 m, yalnız 5 rastgele kare, kare bazlı bootstrap ile %95 güven aralığı):

| Kaynak | IoU |
|---|---|
| U-Net (bizim) | 0.650 [0.47–0.73] |
| SegFormer (bizim) | 0.632 [0.41–0.77] |
| restor | 0.676 [0.46–0.83] |
| Meta CHM v2 | 0.195 [0.08–0.29] |
| ExG | 0.086 [0.00–0.22] |

Ayrıntılar ve 10 karelik sonuçlar: `notlar/osmaniye_degerlendirme.md`.

**Rota etkisi** (Osmaniye, 13:00, 150 rastgele rota, β = 3):

- Gölgeli yol payı ağaç hesaba katılmazsa %12, modellerle %21–24 (Meta boyuyla da %21–24), Meta CHM ile %23.
- Gölgeli rota ortalama +46–53 m yürüyüşle güneşte 84–88 m daha az kalır (modeller ve hibritler; Meta kendi haritasında +64 / −98 m).
- Modellerimizin rotası Meta rotasıyla %68–71 örtüşür (restor %72).

Ayrıntılar: `notlar/osmaniye_rota_*.md` ve `notlar/osmaniye_rota_karsilastirma.md`.

## Yeniden üretme

Python 3.12 gerekir; `pip install numpy scipy pillow networkx onnxruntime`.

```bash
python scripts/ortho_indir.py osmaniye                           # OpenAerialMap ortofotosu (0.12 m)
python scripts/sehir_hazirla.py osmaniye                         # OSM ve Meta CHM (gba_boy.py bunun osm.json'ını okur)
python scripts/gba_boy.py osmaniye                               # GBA bina boyları
python scripts/sehir_hazirla.py osmaniye --gba                   # ön-hesap, Meta kaynağı
python scripts/agac_tahmin.py osmaniye modeller/unet_r34.onnx    # ağaç olasılığı (segformer_b2, restor_b2 için de)
python scripts/sehir_hazirla.py osmaniye --gba --agac veri/osmaniye/agac_unet_r34.npy --agac-boyu 8 [--hibrit]
python scripts/etiket_degerlendir.py osmaniye                    # el etiketi IoU
python scripts/rota_degerlendir.py osmaniye --kaynak unet_r34    # rota tablosu
python scripts/rota_karsilastir.py osmaniye                      # kaynaklar arası rota karşılaştırması
python scripts/demo_hazirla.py osmaniye                          # demo/veri/ (yol ağı, boy rasterları)
python scripts/rapor_gorsel.py osmaniye                          # rapor/sunum görselleri
python scripts/sunum_gorsel.py osmaniye                          # "beş adım" görselleri (notlar/gorseller/)
python scripts/cikti_hazirla.py                                  # rapor.pdf (Chrome), sunum.pdf (sunum.pptx'ten, PowerPoint)
python tests/test_golge.py                                       # testler (JS eşlik testleri için Node gerekir)
```

Windows konsolunda `PYTHONIOENCODING=utf-8` önerilir.

**Modeller:** `modeller/unet_r34.onnx` ve `modeller/segformer_b2.onnx` repoda. Hazır restor modeli (`restor_b2.onnx`, 110 MB)
GitHub dosya sınırını aştığı ve başkasına ait olduğu için repoda yok; `notebooks/egitim_colab.ipynb` onu HuggingFace'ten
(`restor/tcd-segformer-mit-b2`) indirip ONNX'e aktarır. Ham veri (`veri/`) betiklerle yeniden üretilir; el etiketleri
(`veri/osmaniye/etiket/etiketler.json`) repodadır.

## Klasörler

| Klasör | İçerik |
|---|---|
| `src/golge/` | Güneş, gölge, ızgara, graf ve rota çekirdeği |
| `scripts/` | Veri hazırlama, çıkarım, değerlendirme, demo üretimi |
| `notebooks/` | Colab eğitim notebook'u (`notebook_olustur.py` ile üretilir) |
| `modeller/` | ONNX modeller, `sonuclar.json`, eğitim eğrisi |
| `demo/` | Web uygulaması: `index.html`, gölge motoru `motor.js`, `veri/` |
| `index.html` | Tanıtım sayfası (GitHub Pages kökü) |
| `notlar/` | Sonuç tabloları ve görseller |
| `rapor/`, `sunum/` | 3 sayfalık rapor (HTML → PDF) ve sunum: HTML (10 slayt, animasyonlu, canlı uygulama gömülü; ← → gezinme, N notlar, F tam ekran), aynı içerikte düzenlenebilir `sunum.pptx` (konuşmacı notlarıyla) ve PDF |
| `deneme/` | İlk prototipler (Tekirova, Eskişehir) |

## Sınırlılıklar

- Ortofoto kışın çekilmiş (Şubat 2023): yaprak döken ağaçlar çıplak. Deprem sonrası enkaz ve çadırlar görüntüde var.
- El etiketi küçük (10 kare), bu yüzden güven aralıkları geniş.
- Belirsiz pikseller değerlendirmeye dahil edilirse model IoU'su 0.51–0.75 aralığına yayılır.
- GBA yüksek binaların boyunu düşük tahmin eder ve deprem öncesi veriye dayanır. Duyarlılık analizi 16 m sabit boyla
  yapıldı (`notlar/osmaniye_rota_meta_kat5.md`).
- Ağaç boyu sabit 8 m kabul edildi. OSM'deki bazı binalar ortofotoyla uyuşmuyor.
- Ağaçlar kışın da opak engel sayılır; yaprak döken ağaçlarda kış gölgesi fazla tahmin edilir. Kışın güneş alçak
  olduğundan boy hataları gölgeye daha çok yansır (8 m ağaç: Temmuz öğlen ~2.3 m, Aralık öğlen ~14 m gölge).

## Veri ve lisanslar

| Veri | Kaynak | Lisans |
|---|---|---|
| Osmaniye ortofotosu | OpenAerialMap (HOT) | CC BY-NC 4.0 |
| OAM-TCD eğitim verisi | Restor / ETH Zürich (`restor/tcd`) | CC BY 4.0 |
| restor hazır modeli (`restor/tcd-segformer-mit-b2`) | Restor | kod Apache-2; NVIDIA SegFormer araştırma lisansı; CC BY-NC görüntülerle de eğitildi |
| Ağaç boyu haritası CHM v2 | Meta + World Resources Institute | CC BY 4.0 |
| Bina boyları | GlobalBuildingAtlas LoD1 (TUM) | CC BY-NC 4.0 |
| Yol ve bina geometrisi | © OpenStreetMap katkıcıları | ODbL 1.0 |
| Hava (uygulamada canlı) | Open-Meteo | CC BY 4.0 |

Ticari olmayan (NC) lisanslı veriler nedeniyle türetilmiş veriler (`veri/`, `demo/veri/`) yalnız ticari olmayan
amaçlarla kullanılabilir.
