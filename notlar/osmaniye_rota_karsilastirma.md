# Osmaniye: ağaç kaynağı rotayı değiştiriyor mu?

150 rastgele çift (kuş uçuşu 500–1500 m), β = 3.0. Örtüşme referansı: meta.


## 09:00

| Planlayan kaynak | Rota (m) | meta rotasıyla örtüşme | güneşte, meta haritasında | güneşte, unet_r34 haritasında | güneşte, segformer_b2 haritasında | güneşte, restor_b2 haritasında | güneşte, unet_r34_hibrit haritasında | güneşte, segformer_b2_hibrit haritasında | güneşte, restor_b2_hibrit haritasında |
|---|---|---|---|---|---|---|---|---|---|
| meta | 1293 | %100 | **442** | 467 | 440 | 464 | 470 | 442 | 466 |
| unet_r34 | 1306 | %67 | 464 | **444** | 418 | 445 | 448 | 422 | 448 |
| segformer_b2 | 1301 | %66 | 466 | 449 | **416** | 446 | 454 | 421 | 450 |
| restor_b2 | 1304 | %66 | 465 | 448 | 418 | **443** | 452 | 421 | 446 |
| unet_r34_hibrit | 1306 | %69 | 464 | 445 | 419 | 446 | **447** | 421 | 448 |
| segformer_b2_hibrit | 1307 | %67 | 465 | 448 | 416 | 445 | 449 | **417** | 447 |
| restor_b2_hibrit | 1306 | %68 | 464 | 448 | 419 | 443 | 450 | 421 | **445** |
| (en kısa rota) | — | — | 587 | 588 | 556 | 584 | 591 | 559 | 587 |

Kendi haritasıyla planlamanın referansa göre kazancı (güneşte m, o haritada ölçülünce): unet_r34 +23, segformer_b2 +23, restor_b2 +21, unet_r34_hibrit +23, segformer_b2_hibrit +25, restor_b2_hibrit +21

## 13:00

| Planlayan kaynak | Rota (m) | meta rotasıyla örtüşme | güneşte, meta haritasında | güneşte, unet_r34 haritasında | güneşte, segformer_b2 haritasında | güneşte, restor_b2 haritasında | güneşte, unet_r34_hibrit haritasında | güneşte, segformer_b2_hibrit haritasında | güneşte, restor_b2_hibrit haritasında |
|---|---|---|---|---|---|---|---|---|---|
| meta | 1277 | %100 | **841** | 912 | 886 | 904 | 912 | 886 | 904 |
| unet_r34 | 1260 | %71 | 875 | **890** | 863 | 889 | 892 | 865 | 890 |
| segformer_b2 | 1265 | %68 | 881 | 892 | **858** | 888 | 894 | 860 | 890 |
| restor_b2 | 1260 | %72 | 872 | 892 | 864 | **887** | 893 | 866 | 888 |
| unet_r34_hibrit | 1261 | %71 | 875 | 890 | 862 | 888 | **891** | 864 | 890 |
| segformer_b2_hibrit | 1272 | %71 | 877 | 890 | 856 | 886 | 891 | **858** | 887 |
| restor_b2_hibrit | 1267 | %73 | 869 | 890 | 861 | 885 | 891 | 862 | **886** |
| (en kısa rota) | — | — | 943 | 983 | 955 | 978 | 984 | 956 | 978 |

Kendi haritasıyla planlamanın referansa göre kazancı (güneşte m, o haritada ölçülünce): unet_r34 +22, segformer_b2 +27, restor_b2 +17, unet_r34_hibrit +21, segformer_b2_hibrit +29, restor_b2_hibrit +18

## 17:00

| Planlayan kaynak | Rota (m) | meta rotasıyla örtüşme | güneşte, meta haritasında | güneşte, unet_r34 haritasında | güneşte, segformer_b2 haritasında | güneşte, restor_b2 haritasında | güneşte, unet_r34_hibrit haritasında | güneşte, segformer_b2_hibrit haritasında | güneşte, restor_b2_hibrit haritasında |
|---|---|---|---|---|---|---|---|---|---|
| meta | 1299 | %100 | **324** | 349 | 319 | 338 | 351 | 321 | 339 |
| unet_r34 | 1306 | %77 | 333 | **340** | 310 | 330 | 342 | 312 | 332 |
| segformer_b2 | 1298 | %75 | 339 | 346 | **311** | 333 | 348 | 313 | 335 |
| restor_b2 | 1300 | %76 | 336 | 345 | 312 | **330** | 347 | 314 | 332 |
| unet_r34_hibrit | 1303 | %77 | 334 | 341 | 311 | 331 | **342** | 313 | 332 |
| segformer_b2_hibrit | 1298 | %74 | 340 | 347 | 312 | 335 | 348 | **313** | 336 |
| restor_b2_hibrit | 1299 | %77 | 335 | 345 | 313 | 330 | 347 | 315 | **332** |
| (en kısa rota) | — | — | 481 | 493 | 458 | 484 | 491 | 456 | 482 |

Kendi haritasıyla planlamanın referansa göre kazancı (güneşte m, o haritada ölçülünce): unet_r34 +10, segformer_b2 +9, restor_b2 +8, unet_r34_hibrit +8, segformer_b2_hibrit +8, restor_b2_hibrit +7

**Not:** Dijkstra yalnız güneşi değil uzunluk × (1 + β·güneş oranı) maliyetini en aza indirir. Bu yüzden bir kaynağın rotası kendi haritasında başka bir kaynağın rotasından birkaç metre daha güneşli çıkabilir (o rota daha kısadır); küçük negatif kazançlar hata değildir. Kazançlar yuvarlanmamış ortalamalardan hesaplanır.
