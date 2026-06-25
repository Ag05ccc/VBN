# Adım 2 — Retrieval Genelleme Araştırma Log'u (otonom)

> Bu dosya, "görülmemiş coğrafyada retrieval top-1'ini ~%30'dan ~%50+'a çıkarma"
> hedefiyle yürütülen otonom araştırma döngüsünün kalıcı kaydıdır. Her deney
> (E1, E2, ...) için **konfigürasyon → sonuç → analiz → karar** zinciri burada
> tutulur; plan, sonuçlara göre burada güncellenir.
>
> Mandate (kullanıcı, 2026-06-25): "Uzun sürebilir, bu aşamada bunu yapmak
> zorundayız... benden geri dönüş bekleme, plana sadık ilerle, sonuçlara göre planı
> güncelle, denemeleri ve sonuçları analiz ederek detaylı kaydet. Hedef top-1
> ~0.50+ gelene kadar denemelere devam et."
>
> Durdurma ölçütü: en az bir görülmemiş partta (P01 ve/veya P09) **top-1 ≥ 0.50**
> (ideal: P01 VE P09 birlikte ≥ 0.50), VEYA tüm makul kaldıraçlar tükenip plan
> "veri/mimari yetersiz" sonucuna ulaşır.

---

## 0. Çıkış noktası (bu döngüden önce ölçülen taban)

Retrieval yöntemleri, gerçek dron→uydu (UAV-VisLoc z16), **top-1 / recall@10**:

| Yöntem | P01 (görülmemiş) | P03 (eğitilmiş*) | P09 (en zor) |
|---|---|---|---|
| Game4Loc **B3-FT** (= mevcut varsayılan, Adım 1) | 0.29 / 0.82 | 0.82 / 0.99 | 0.34 / 0.70 |
| AnyLoc (zero-shot) | 0.35 / 0.84 | 0.41 / 0.80 | 0.00 / 0.06 |
| Game4Loc zero-shot | 0.29 / 0.71 | 0.26 / 0.65 | 0.02 / 0.08 |
| DINOv3-VLAD (eski varsayılan) | 0.14 / 0.54 | 0.06 / 0.32 | 0.005 / 0.06 |

\*P03 caveat: B3-FT kısmen P03 bölgesinde eğitildi → oradaki 0.82 "eğitilmiş".

**Adım 1 (tamam):** varsayılan descriptor DINOv3-VLAD → B3-FT. Doğrulandı: P03
CEP50 209m (eski ~2149m'nin ~10x'i), süit 547 yeşil. Ama **görülmemiş hâlâ
çözülmedi** (B3-FT unseen top-1 ~0.29–0.34). Adım 2 bunun için.

**Elenmiş ucuz kaldıraçlar (bu oturum):** local-VPR voting retrieval (recall@10 ~0);
XFeat inlier re-ranking (ayırt etme %9 — yanlış karolar da ≥10 inlier alıyor). Yani
sinyal ucuz hileden değil, **descriptor'ın kendisinden** gelmek zorunda → Adım 2.

---

## 1. Plan (kaldıraçlar, öncelik sırası)

1. **E1 — Reverse-fold diagnostiği:** `train=P01+P09, test=P03+P04`. "Model
   genelleyemiyor mu (model zaafı) yoksa bu özel split mi şanssız (split yanlılığı)"
   sorusunu ayırır. Tek eğitim koşusu, en bilgilendirici ilk adım.
2. **E2 — Part-dengeli + daha çok parça:** dengeli örnekleyiciyle daha geniş train
   seti (örn. 01+03+04+09 → kalanlarda test).
3. **E3 — Veri çeşitliliği:** tarih-uyumsuz çiftler + AerialVL karışımı.
4. **E4+ — Mimari/eğitim varyasyonları:** sonuçlara göre (loss, augment, backbone).

Her deneyden sonra bu plan, §"Plan güncellemeleri" altında revize edilir.

---

## 2. Deney Log'u

### E1 — Reverse-fold cross-area (train=02+08, test=03+04) — EĞİTİM KOŞUYOR (2026-06-25)
- **Plan sapması (logged):** Orijinal plan "train=01+09, test=03+04" idi. Ama
  altyapı haritası gösterdi ki **P09 upstream prep'te kayıtlı değil** (SATE_LATLON'da
  yok) ve P01/P09 henüz tile'lanmamış → maliyetli kurulum. Aynı *decisive* soruyu
  (memorization vs generalization) **zaten tile'lanmış 02+08'le eğitip 03+04'te test
  ederek** çok daha az kurulumla yanıtlıyorum. 02(Changjiang-23)+08(Huzhou-3) ile
  03+04(Taizhou) coğrafi olarak ayrık → gerçek cross-area.
- **Hipotez:** B3, 03+04'te eğitilince orada top-1 ~0.82 alıyor. Eğer 02+08'de
  eğitip 03+04'ü held-out tutunca 03+04 top-1 ~0.30'a düşerse → model sadece
  eğitilmiş bölgeyi ezberliyor (UAV-VisLoc-içi eğitim umutsuz; harici veri/mimariye
  geç). ~0.6+ kalırsa → cross-region genelleme mümkün.
- **Konfig:** `train_visloc.py`, model `vit_base_patch16_rope_reg1_gap_256.sbb_in1k`,
  warm-start `vit_base_eva_gta_cross_area.pth`, lr 1e-4, batch 24, with_weight k=5,
  20 epoch, img 384. Driver'lar: `tests/_artifacts/clx_visloc_{prep,train}_revfold.py`.
  Run dizini: `third_party/.../work_dir/visloc/.../0625005632/`.
- **Prep sonucu:** cross-area part-disjoint doğrulandı — **train 02+08 = 2104 dron
  görüntüsü, test 03+04 = 1506 (held-out)**. (Not: eval gallery `satellite/` havuzunu
  glob'luyor; kalan 406 AerialVL '90' tile'ı `_satellite_aerialvl90_backup/`'a alındı
  — kayıtsız part KeyError'ını önlemek için, geri-alınır.)
- **Sonuç (in-training, Game4Loc IoU-gallery R@1, held-out 03+04):** zero-shot
  (GTA cross-area) **25.4%** → e1 28.5 → e2 31.6 → e10 30.7 → e13 33.2 → tepe **e16
  34.5%** → e20 34.3%. Başarılı koşu dizini: `.../0625010233/` (batch 24; ilk
  iki deneme OOM'du çünkü vns-atlas-viewer 2.3 GiB tutuyordu — kullanıcı Atlas'ı
  kapattı, GPU serbest kaldı). DataTest top-1 (bizim metrik) ölçülüyor.
- **Ön analiz (memorization GÜÇLÜ):** B3-FT 03+04'te eğitilince orada R@1 ~%92
  (in-distribution). Bu model 02+08'de eğitilip 03+04 held-out olunca R@1 ancak
  **%34.5** — zero-shot %25.4'ün biraz üstü, in-distribution %92'nin ÇOK altı. Yani
  03+04 "kolay" değil; sadece eğitilince ezberleniyor. **Cross-region genelleme
  zayıf** (~9 puan transfer var ama hedefin çok altında). DataTest top-1 ile
  kesinleştirilecek.
- **Sonuç (DataTest, bizim top-1 metriği; model = revfold e15, en iyi held-out R@1):**

  | Parça | Grup | top-1 | recall@10 | CEP50 | B3-FT top-1 |
  |---|---|---|---|---|---|
  | 02 | trained | **0.727** | 0.98 | 236m | — |
  | 08 | trained | **0.674** | 0.88 | 241m | — |
  | 03 | held-out | **0.240** | 0.65 | 1259m | 0.82 |
  | 04 | held-out | **0.444** | 0.80 | 353m | 0.80 |
  | 01 | unseen | 0.278 | 0.72 | 767m | 0.29 |
  | 09 | unseen | 0.231 | 0.63 | 1626m | 0.34 |

- **KESİN ANALİZ — MEMORIZATION (split yanlılığı DEĞİL):** Bir bölge yalnızca eğitim
  setindeyse yüksek top-1 veriyor (02/08 trained → 0.73/0.67; 03 B3'te trained → 0.82).
  Held-out olunca **çöküyor** (03: 0.82→**0.24**, 04: 0.80→**0.44**). Unseen 01/09 ≈ B3-FT
  (0.28/0.23). Yani model cross-view eşleştirmeyi **bölgeye özel ezberliyor**, genel bir
  drone↔uydu eşleştirme öğrenmiyor → **cross-region genelleme yok.** Sorun split-spesifik
  şans değil, modelin/verinin genelleme zaafı.
- **Karar / plan etkisi:** E1 + B4 (4 bölge, unseen yükselmedi) + AV (naive harici veri,
  zarar) birlikte → **"daha çok/farklı UAV-VisLoc bölgesinde eğit" kaldıracı ÇÜRÜTÜLDÜ**
  (her bölge yalnızca kendine yarıyor). 0.50 unseen'e ulaşmak için kalan kaldıraçlar:
  (a) görünüş/domain **augmentation** ile invariance zorlamak (test edilmedi — yapısal
  eşleşmeye odaklanmayı teşvik edebilir); (b) harici aerial veriyi **kademeli
  (pretrain→finetune)** kullanmak (naive mix=AV başarısızdı); (c) **mimari** (uydu-foundation
  backbone, örn. DINOv3-SAT; trainer şu an timm/DINOv3 desteklemiyor → kod değişimi).
  **Dürüst değerlendirme:** 0.50 unseen muhtemelen UAV-VisLoc-tek eğitimle ulaşılamaz;
  bu bir veri-çeşitliliği/mimari problemi. Pragmatik teslim: B3-FT eğitilmiş/önceden-survey'li
  bölgede güçlü (Adım 1, ~210m). Yine de mandate gereği kalan en umutlu ucuz kaldıracı
  (augmentation) E2'de deniyorum.

### E2 — Augmentation — ÇALIŞTIRMADAN ÇÜRÜDÜ (2026-06-25)
- **Bulgu:** `game4loc/dataset/visloc.py::get_transforms` incelendi — mevcut eğitim
  reçetesi **zaten güçlü augmentation içeriyor**: ColorJitter (b/c/s/h 0.15),
  AdvancedBlur/Sharpen (OneOf), GridDropout/CoarseDropout (OneOf), RandomRotate90,
  ImageCompression. B3/B4/B5 ve E1 **hepsi bunlarla** eğitildi ve yine de memorize etti.
- **Karar:** Augmentation eksik kaldıraç DEĞİL → E2 (daha fazla augment) çalıştırılmadı
  (GPU tasarrufu). Bu, "recipe-tweak ile çözülür" hipotezini daha da zayıflattı.

---

## SONUÇ (Adım 2, bu döngü): ucuz/uygulanabilir kaldıraçlar TÜKENDİ

Test edilen kaldıraçlar ve sonuçları (hepsi unseen genellemeyi yükseltMEDİ):

| Lever | Deney | Sonuç |
|---|---|---|
| Daha çok bölge (4) | B4 | unseen ~0.27-0.34, yükselmedi |
| Part-dengeli örnekleyici | B5 | yükselmedi |
| Harici veri (AerialVL naive mix) | AV | UAV-VisLoc'a ZARAR |
| Cross-area reverse-fold | **E1** | **memorization kanıtlandı** (held-out 03: 0.82→0.24) |
| Güçlü augmentation | E2 | reçetede ZATEN var → eksik değil |

**Kanıta-dayalı sonuç:** Görülmemiş coğrafyada top-1 ~0.50 hedefi, **mevcut veri
(UAV-VisLoc + AerialVL) ve mimariyle, eğitim-reçetesi ayarlarıyla ULAŞILAMAZ.** Sorun
bir hiperparametre/augment eksikliği değil; UAV-VisLoc'un 11 dar bölgesi cross-region
genelleme öğretmeye yetmiyor (model her bölgeyi ayrı ezberliyor) ve eldeki harici veri
(AerialVL, near-nadir) UAV-VisLoc oblik görünümüyle uyuşmuyor.

**Geriye kalan kaldıraçlar (hepsi büyük efor / kullanıcı kararı gerektirir):**
1. **Çok daha çeşitli aerial eğitim verisi** edinmek (UAV-VisLoc+AerialVL ötesinde;
   GTA-UAV 33K sentetik zaten warm-start'ta, daha fazlası gerekebilir). Veri-edinme işi.
2. **Mimari:** uydu-foundation backbone (örn. DINOv3-SAT) ile InfoNCE cross-view eğitimi
   — trainer timm/DINOv3 desteklemiyor, kod değişimi + risk; ayrıca DINOv3-VLAD retrieval
   zaten en zayıftı (kanıt kısmen aleyhte).
3. **Kapsamı daralt:** unseen'i bırak, **eğitilmiş/önceden-survey'li bölge** görevlerine
   odaklan — B3-FT bunu zaten çözüyor (Adım 1, P03 CEP50 ~210m).

**Pragmatik teslim:** Adım 1 (varsayılan = B3-FT) eğitilmiş bölgeyi 10x iyileştirdi ve
canlı. Unseen genelleme, bu oturumun ucuz deneyleriyle değil, yukarıdaki büyük
kaldıraçlardan biriyle (kullanıcı kararı) çözülebilir.

---

## Plan güncellemeleri
- **2026-06-25:** E1 (reverse-fold) memorization'ı kanıtladı; E2 (augmentation) reçetede
  zaten mevcut olduğu için çürüdü. Within-UAV-VisLoc recipe kaldıraçları **kesin tükendi**.
  Plan, "recipe tweak ile 0.50" hedefinden → "0.50 büyük veri/mimari efor gerektirir;
  kullanıcı hangi büyük kaldıraca yatırım yapacağına karar vermeli" konumuna revize edildi.

---

## Veri seti araştırması (deep-research, 2026-06-25) — Adım 1 büyük kaldıracı

98-agent doğrulanmış araştırma. Eğitime EKLENMEYE değer (gerçek dron/hava↔uydu, Çin-dışı
çeşitlilik), öncelik sırasıyla:

| Veri seti | Tip | Çeşitlilik | Lisans |
|---|---|---|---|
| **UAV-GeoLoc/World-UAV** (RA-L 2025) | nadir dron→uydu, **sentetik** (Google Earth) | 27 bölge, çok-ülke | CC BY-NC 4.0 |
| **ALTO** (CMU) | **gerçek** nadir UAV→NAIP orto | dar (Ohio/PA) | BSD-3 (ticari OK) |
| **GTA-UAV** (zaten var) | sentetik oblik | orta | Apache-2.0 |
| VPAIR | gerçek hava→render ref, Almanya | orta | akademik-only |

**ELEME (yer-seviyesi sokak görünümü, yanlış görüş açısı):** VIGOR, CV-Cities, CVUSA,
CVACT. Ama VIGOR'un cross-area protokolü unseen-eval şablonu olarak alınmalı (VIGOR de
aynı çöküşü üretiyor: top-1 %38→%9). **KAÇIN:** VDUAV (yayınlanmamış + sadece-Çin).

**ASIL BULGU (önemli):** Hiçbir açık veri seti "çeşitli + GERÇEK + dron→uydu" üçünü birden
karşılamıyor. Çeşitlilik katanlar sentetik (UAV-GeoLoc); gerçek olanlar coğrafi dar
(ALTO/VPAIR). **Ve elimizde zaten kanıt var ki sentetik çeşitlilik gerçek-unseen'i çözmüyor:
GTA warm-start (sentetik+çeşitli) modeli, yine de gerçek UAV-VisLoc bölgelerini ezberliyor.**

### E3 — UAV-GeoLoc örnek-test (KOŞUYOR, 2026-06-25)
- **Düzeltme:** UAV-GeoLoc gerçekte **185 GB** (araştırma "13 GB" demişti — yanlış; Country
  88 GB, Terrain 105 GB). Split-zip. Kullanıcı kararı: ~20 GB örnek indirip test.
- **Hipotez:** Sentetik çok-ülke çeşitliliği (UAV-GeoLoc) eklemek, gerçek UAV-VisLoc
  held-out (03+04) top-1'ini E1'in 0.24/0.44'ünün üstüne çıkarır mı? (GTA kanıtı düşük
  beklenti veriyor; ama sentetiğin gerçek-unseen'e transferini KESİN ölçer.)
- **Yöntem:** Country ilk 2 parça (~21 GB) indir → `zip -FF` ile ilk birkaç ülkeyi kurtar
  → Game4Loc formatına çevir → train (02+08 + UAV-GeoLoc) → eval held-out 03+04 + unseen
  01/09 → E1 ile A/B. _indirme koşuyor_

---

## 3. Plan güncellemeleri
_(Her deney sonrası buraya tarih + revizyon eklenir.)_
