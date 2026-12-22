# Osmaniye el etiketi değerlendirmesi

Osmaniye el etiketi: 10 kare × 512² px (0.12 m), değerlendirilen ızgara hücresi 96581. ExG eşiği: 0.06.

**ince (0.12 m)**

| Kaynak | IoU [%95 GA] | F1 | Kesinlik | Duyarlılık | Yeşil duyarlılık | Yapraksız duyarlılık |
|---|---|---|---|---|---|---|
| Meta CHM v2 | 0.371 [0.22–0.51] | 0.541 | 0.443 | 0.695 | 0.677 | 0.762 |
| restor_b2 | 0.729 [0.67–0.77] | 0.843 | 0.847 | 0.840 | 0.818 | 0.919 |
| segformer_b2 | 0.707 [0.63–0.74] | 0.828 | 0.785 | 0.876 | 0.869 | 0.902 |
| unet_r34 | 0.700 [0.64–0.73] | 0.824 | 0.833 | 0.815 | 0.803 | 0.858 |
| ExG kuralı | 0.140 [0.08–0.20] | 0.245 | 0.266 | 0.227 | 0.284 | 0.022 |

**ızgara (0.6 m, bina maskeli)**

| Kaynak | IoU [%95 GA] | F1 | Kesinlik | Duyarlılık | Yeşil duyarlılık | Yapraksız duyarlılık |
|---|---|---|---|---|---|---|
| Meta CHM v2 | 0.419 [0.27–0.54] | 0.591 | 0.528 | 0.671 | 0.663 | 0.701 |
| restor_b2 | 0.702 [0.64–0.74] | 0.825 | 0.855 | 0.797 | 0.785 | 0.842 |
| segformer_b2 | 0.689 [0.61–0.73] | 0.816 | 0.799 | 0.833 | 0.834 | 0.828 |
| unet_r34 | 0.676 [0.61–0.71] | 0.806 | 0.841 | 0.775 | 0.772 | 0.786 |
| ExG kuralı | 0.159 [0.12–0.21] | 0.275 | 0.482 | 0.192 | 0.242 | 0.007 |

**yalnız rastgele 5 kare — ince (0.12 m)**

| Kaynak | IoU [%95 GA] | F1 | Kesinlik | Duyarlılık | Yeşil duyarlılık | Yapraksız duyarlılık |
|---|---|---|---|---|---|---|
| Meta CHM v2 | 0.195 [0.08–0.29] | 0.326 | 0.243 | 0.493 | 0.310 | 0.879 |
| restor_b2 | 0.676 [0.46–0.83] | 0.807 | 0.818 | 0.796 | 0.707 | 0.983 |
| segformer_b2 | 0.632 [0.41–0.77] | 0.775 | 0.697 | 0.872 | 0.819 | 0.983 |
| unet_r34 | 0.650 [0.47–0.73] | 0.788 | 0.809 | 0.768 | 0.756 | 0.795 |
| ExG kuralı | 0.086 [0.00–0.22] | 0.158 | 0.109 | 0.285 | 0.416 | 0.008 |

**yalnız rastgele 5 kare — ızgara (0.6 m, bina maskeli)**

| Kaynak | IoU [%95 GA] | F1 | Kesinlik | Duyarlılık | Yeşil duyarlılık | Yapraksız duyarlılık |
|---|---|---|---|---|---|---|
| Meta CHM v2 | 0.270 [0.10–0.44] | 0.425 | 0.375 | 0.491 | 0.310 | 0.883 |
| restor_b2 | 0.638 [0.37–0.84] | 0.779 | 0.828 | 0.735 | 0.619 | 0.984 |
| segformer_b2 | 0.604 [0.33–0.79] | 0.753 | 0.713 | 0.798 | 0.713 | 0.981 |
| unet_r34 | 0.618 [0.39–0.72] | 0.764 | 0.823 | 0.712 | 0.673 | 0.798 |
| ExG kuralı | 0.156 [0.00–0.23] | 0.270 | 0.334 | 0.227 | 0.330 | 0.005 |

**belirsiz piksel duyarlılığı — ince (0.12 m), 10 kare**

| Kaynak | IoU (belirsiz hariç) | belirsiz = ağaç | belirsiz = arka plan | alt sınır | üst sınır |
|---|---|---|---|---|---|
| Meta CHM v2 | 0.371 | 0.356 | 0.348 | 0.303 | 0.409 |
| restor_b2 | 0.729 | 0.583 | 0.683 | 0.534 | 0.746 |
| segformer_b2 | 0.707 | 0.589 | 0.654 | 0.528 | 0.729 |
| unet_r34 | 0.700 | 0.551 | 0.667 | 0.514 | 0.714 |
| ExG kuralı | 0.140 | 0.136 | 0.135 | 0.111 | 0.166 |
