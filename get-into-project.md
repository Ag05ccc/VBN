# VNS Projesine Giriş (get-into-project)

> Bu doküman, projeye yeni katılan biri için yazılmıştır. Konuya tamamen yabancı
> olduğunu varsayarak, basit bir dille, adım adım anlatır. Önce "ne yapıyoruz ve
> neden", sonra "nasıl çalışıyor", sonra "bugüne kadar ne denedik ve ne sonuç
> aldık", en sonda "yol haritası ve sıradaki adım" gelir.

---

## 1. Bu proje nedir? Hangi problemi çözüyoruz?

VNS = **Visual Navigation System** (Görsel Navigasyon Sistemi). Sabit kanatlı bir
İHA (insansız hava aracı) için geliştiriyoruz.

Normalde bir İHA nerede olduğunu **GPS** ile bilir. Ama GPS karıştırılabilir
(jamming), kandırılabilir (spoofing) veya tamamen kaybolabilir. Böyle bir durumda
uçak kendi konumunu bilemez hale gelir. Çok tehlikelidir.

**Bizim çözümümüz:** Uçağın altına bakan bir kamera koyuyoruz (kuşbakışı
görüntü). Bu kameranın gördüğü yer görüntüsünü, önceden hazırladığımız ve **GPS
koordinatları zaten bilinen** uydu haritası parçalarıyla (tile) karşılaştırıyoruz.
Kameranın o an hangi uydu parçasına benzediğini bulunca, uçağın Dünya üzerindeki
**mutlak konumunu** GPS olmadan geri kazanmış oluyoruz.

Nihai hedef: Bu konum tahminini **MAVLink** üzerinden otopilota (PX4 / ArduPilot)
geri besleyip GPS'in yerini almak veya onu desteklemek.

İki önemli temel prensip (bunları en baştan kafaya yerleştirmek gerekir):

- **IMU/sensör tek başına GPS'in yerini tutamaz.** Sadece ivmeölçer ve
  jiroskoptan konum hesaplarsanız hata zamanla karesel (ivme) ve hatta küpsel
  (jiro kayması) büyür. Yani er ya da geç **mutlak bir dış referans** (bizim uydu
  eşleştirmemiz) şart.
- **Bu bir "yer tanıma" (place recognition) problemidir, görsel odometri (VIO)
  değildir.** ORB-SLAM3, VINS-Fusion gibi VIO sistemleri kareler arası *göreli*
  hareketi hesaplar; bizimki uydu veritabanına karşı *mutlak* konum bulur. Bu
  ikisini karıştırmamak önemli.

---

## 2. Sistem nasıl çalışır? (Büyük resim, adım adım)

İki aşama var: **uçuştan önce hazırlık** (offline) ve **uçuş sırasında her kare
için çalışan döngü** (online).

### A) Uçuştan önce — hazırlık (offline)

1. **Uydu parçalarını indir ve veritabanı kur.** Bir bölgenin uydu görüntülerini
   küçük karelere (tile) bölüp yerel bir SQLite veritabanına, GPS koordinatına
   göre indeksleyerek kaydediyoruz. (`Atlas/` bunun için bir web arayüzü;
   `vns/tiles/` tile matematiğinin ve depolamanın tek kaynağı.)
2. **Her parçadan özellik (descriptor) çıkar ve arama indeksi kur.** Her uydu
   parçasını, DINOv3 yapay sinir ağıyla bir sayı vektörüne ("descriptor")
   çeviriyoruz. Tüm bu vektörleri **FAISS** adında hızlı bir arama indeksine
   koyuyoruz. İndeksteki her kayıt, kendi parçasının merkez enlem/boylamını
   taşır. (`vns/pipeline/dataset_preparation.py`, `vns/matching/faiss_index.py`)

### B) Uçuş sırasında — her kare için döngü (online)

Aşağıdaki adımlar her kamera karesi için sırayla işler:

1. **Kamera karesi girer.** (Bugün simülasyondan; ileride gerçek kameradan.)
2. **Özellik çıkarımı.** Aynı DINOv3 ağı, kamera karesini de bir descriptor
   vektörüne çevirir. (Önemli: Ağ konumu *hesaplamaz*, sadece özellik üretir.)
3. **Geri getirme / aday üretme (retrieval).** Karenin vektörü FAISS indeksinde
   aranır ve en benzeyen **ilk K parça** geri gelir; her birinin GPS koordinatı
   bellidir. (Bunlar Atlas'ta gördüğün "sarı noktalar" = aday parça merkezleri.)
4. **Mekânsal kapı (spatial gate).** Coğrafi olarak mantıksız sıçramalar (uçağın
   olamayacağı kadar uzaktaki adaylar) elenir. (`vns/matching/spatial_gate.py`)
5. **Geometrik doğrulama / hassaslaştırma.** Bir doğrulayıcı açıksa, kamera karesi
   her aday parçayla **SuperPoint + LightGlue** ile nokta-nokta eşleştirilir. Çok
   az eşleşen adaylar **reddedilir**; kabul edilen aday için konum, kaba "parça
   merkezi"nden **sürekli (alt-parça) bir enlem/boylama** hassaslaştırılır.
   (`vns/localization/low_rate/lightglue_verifier.py`)
6. **Füzyon / durum kestirimi.** Füzyon modülü mutlak düzeltmeyi (ve ileride
   high_rate göreli ölçümünü) alır, kötü düzeltmeleri reddeder, belirsizliği
   izler ve **tek bir nihai navigasyon durumu** üretir.
   (`vns/localization/fusion/simple_fusion.py`)
7. **Olay/çıktı yazımı.** Her kare için gerçek konum, tahmini konum, kamera ayak
   izi, hata (metre), aday eşleşmeler vb. bir olay olarak kaydedilir
   (`data/test_flights/latest.json` ve `latest.jsonl`). Atlas bunları görselleştirir.
8. **Otopilot adaptörü (gelecek).** Nihai durum MAVLink ile otopilota
   enjekte edilecek. Mesaj sınırı (`vns/communication/`) hazır ama gerçek
   PX4/ArduPilot enjeksiyonu, modül doğrulanana kadar **bilinçli olarak
   ertelendi**.

---

## 3. Üç çekirdek modül ve nasıl bağlandıkları

Sistemin kalbi üç katmandır. Üçü de gerçek, **değiştirilebilir** soyutlamalar
olarak (protokol + uygulama) kodda mevcut. Önemli not: tasarım bitti; kalan iş
bunları canlı runtime'a *temiz şekilde bağlamak* (kompozisyon).

| Katman | Sorumluluk | Hız | Çıktısı |
|--------|------------|-----|---------|
| **high_rate** (kareden kareye izleyici) | Ardışık iki kamera karesi arasındaki **göreli** hareketi (kayma, dönüş, hız) bulur. Haritayı bilmez; Dünya üzerinde nerede olduğunu bilmez. | Yüksek FPS | `HighRateMeasurement` |
| **low_rate** (mutlak yeniden konumlandırıcı) | Kamera karesini uydu **haritasıyla** eşleştirip **mutlak** enlem/boylam üretir; high_rate'in birikmiş kaymasını düzeltir; izleme koptuğunda toparlar. | Düşük FPS / talep üzerine | `LowRateMeasurement` |
| **fusion** (durum kestirimci) | **Tek nihai konumu o sahiplenir.** high_rate tahminini ve low_rate düzeltmesini birleştirir, kötü düzeltmeleri reddeder, belirsizliği izler. | Her kare | `FusedNavigationState` |

**Nasıl birlikte çalışırlar — "high_rate tahmin eder/idare eder, low_rate
düzeltir, fusion nihai durumu sahiplenir":**

```
her kamera karesi için:
    high_rate_ölçümü = high_rate.update(kare, önceki_durum)
    fusion.predict(high_rate_ölçümü)
    if scheduler.should_run(...):            # her N karede bir, belirsizlik artınca vb.
        low_rate_ölçümü = low_rate.localize(kare, fusion.durumu)
        fusion.correct(low_rate_ölçümü)
    olay_yaz(fusion.durumu)
```

Buradaki kilit fikir: **high_rate ve low_rate sadece "ölçüm" üretir, asla "durum"
sahiplenmez. Enlem/boylamı yalnızca fusion sahiplenir.** Bu, iki modülün aynı anda
konumu sahiplenip runtime'ın hangisine güveneceğini bilememesi tuzağını ortadan
kaldırmak için bilinçli bir karardır. Ne zaman pahalı low_rate'in çalışacağına bir
**zamanlayıcı** (`vns/localization/scheduler.py`) karar verir.

> Mimari notu (senin "fikir tam oturmamış" endişen): Üç modül temiz soyutlamalar
> olarak var, ama **canlı runtime** (`vns/runtime/test_flight.py`) hâlâ bu döngüyü
> elle bağlıyor ve low_rate yolu prosedürel `frame_matcher.py::match_frame`
> içinden geçiyor. Bunu düzeltmek için iki büyük refactor **tamamlandı**
> (63 alanlı dev `TestFlightOptions` config'i 7 modüler `RunConfig` parçasına
> bölündü; fusion/high_rate/scheduler dikişleri `NavigationPipeline`'dan akıyor).
> Tek parça (`match_frame` low_rate çıktısının protokole tam taşınması) Atlas olay
> şemasını etkilediği için **insan incelemesine ertelendi** — bu bir hata değil,
> bir şema kararı.

---

## 4. Kullandığımız modeller ve teknikler

En kritik ayrımı en baştan yapalım: bir model **şu an varsayılan/standart** mı,
**seçilebilir bir alternatif** mi, yoksa **sadece notlarda/dokümanda geçen, kodda
olmayan** bir fikir mi? Tablo en sonda.

### 4.1 DINOv3 — ViT-L/16, SAT-493M  *(ŞU ANKİ STANDART)*
- **Nedir (basitçe):** Görüntüyü zengin sayı vektörlerine çeviren, kendi kendine
  öğrenmiş bir görüntü sinir ağı (Vision Transformer). "SAT-493M" varyantı
  **493 milyon uydu görüntüsüyle** önceden eğitilmiş, yani havadan/tepeden
  görüntüleri zaten "tanıyor".
- **Bizdeki rolü:** Hem low_rate hem high_rate için **ana özellik çıkarıcı**.
  (`vns/features/dinov3_extractor.py`)
- **Neden seçtik:** Görevimiz kamera↔uydu eşleştirmesi olduğu için, uydu
  görüntüsüyle eğitilmiş bir omurga, sıradan yer fotoğraflarıyla eğitilmiş
  DINOv2'den çok daha uygun.
- **Artı / eksi:** Artı — alana uygun, güçlü havadan özellikler. Eksi — büyük/ağır
  bir model; ve tek başına gerçek kamera↔uydu problemini **çözmüyor** (aşağıda).

### 4.2 DINOv2 (ViT)  *(İLK OMURGAYDI; HÂLÂ SEÇİLEBİLİR)*
- **Nedir:** DINOv3'ün önceki nesli; sıradan yer fotoğraflarıyla eğitilmiş.
- **Bizdeki rolü:** Projenin başlangıç omurgasıydı. Artık DINOv3 standart, ama
  karşılaştırma için hâlâ seçilebilir. (`vns/features/patch_extractor.py`)
- **Artı / eksi:** Artı — genel amaçlı, iyi desteklenen. Eksi — havadan/tepeden
  görüntüde DINOv3'ten zayıf.

### 4.3 VLAD / hard-VLAD (toplama yöntemi)  *(ŞU ANKİ STANDART)*
- **Nedir:** Bir görüntünün çok sayıda küçük "yama (patch) vektörünü" **tek bir
  sabit uzunlukta özet vektöre** sıkıştıran bir tarif. Her yamanın, öğrenilmiş
  "tipik" merkezlerden (codebook) ne kadar farklı olduğunu kaydeder.
- **Bizdeki rolü:** DINOv3'ün yama ızgarasını, FAISS'in arayabileceği tek bir
  görüntü descriptor'ına çevirir. (`vns/features/vlad.py`)
- **Artı / eksi:** Artı — kompakt, sabit boy, aramaya uygun. Eksi — temsili veriyle
  eğitilmiş bir codebook gerektirir; "hard" atama (her yamayı tek en yakın merkeze
  zorlar) sınırda hassastır.

### 4.4 FAISS (kosinüs / en yakın komşu araması)  *(ŞU ANKİ STANDART)*
- **Nedir:** Bir sorgu vektörü verince, milyonlarca kayıtlı vektör arasından en
  benzeyenleri çok hızlı bulan bir kütüphane.
- **Bizdeki rolü:** low_rate'in **geri getirme motoru**. Her parçanın descriptor'ı,
  GPS koordinatıyla birlikte indekste durur; sorgu karesi için ilk-k parçayı
  döndürür. (`vns/matching/faiss_index.py`)
- **Artı / eksi:** Artı — çok hızlı, büyük veritabanına ölçeklenir (GPU yoksa
  otomatik CPU'ya düşer). Eksi — sadece benzerliğe göre sıralar; **en üst sonuç
  doğru olmak zorunda değil** ("FAISS rank-0 ≠ seçilen"), bu yüzden üstüne bir
  doğrulama aşaması gerekir.

### 4.5 SuperPoint + LightGlue (geometrik doğrulama/eşleştirme)  *(BAĞLI, ama opsiyonel)*
- **SuperPoint nedir:** Görüntüde ayırt edici nokta (köşe, kenar) bulan ve her
  birine bir tanımlayıcı veren bir ağ (klasik köşe bulucunun modern hali).
- **LightGlue nedir:** İki görüntünün noktalarını alıp, A'daki hangi nokta B'deki
  hangi noktaya karşılık geliyor diye hızlıca ve akıllıca eşleştiren bir ağ.
- **Bizdeki rolü (iki ayrı iş):**
  1. **low_rate doğrulayıcı/hassaslaştırıcı (asıl kullanım):** FAISS kaba adayları
     döndükten sonra, kamera karesi her adayın görüntüsüyle eşleştirilir; az
     eşleşen adaylar **reddedilir**, kabul edilen kaba parça merkezi RANSAC
     homografi ile **alt-parça hassas konuma** çekilir. Varsayılan KAPALI.
  2. **high_rate izleyici (alternatif):** İki ardışık *kamera karesi* arasındaki
     ince hareketi tahmin için. (`lightglue_frame_tracker.py`)
- **Neden:** Global descriptor seni doğru *parçaya* götürür ama hassas *konuma*
  götürmez; LightGlue bu son geometrik adımı ekler (testte 16358 m → 7.1 m gibi).
- **Artı / eksi:** Artı — kaba eşleşmeyi hassas konuma çevirir, yanlış kilitleri
  eler. Eksi — pahalı (bu yüzden high_rate'te her N karede bir çalışır) ve kamera
  ile harita çözünürlüğü (GSD) birbirine yakın değilse **hiç eşleşme bulamaz**.

### 4.6 AnyLoc (AnyLoc-VLAD-DINOv2)  *(SEÇİLEBİLİR ALTERNATİF)*
- **Nedir:** Yayınlanmış, "her yerde çalışır" iddiasındaki bir yer-tanıma yöntemi;
  büyük bir DINOv2 (ViT-G) + havacılık için ayarlanmış VLAD sözlüğü kullanır.
- **Bizdeki rolü:** low_rate için alternatif bir global descriptor çıkarıcı
  (`vns/features/cvgl_extractor.py`). Kendi DINOv3+VLAD tasarımımızı yerleşik bir
  temele karşı kıyaslamak için tutuluyor.
- **Artı / eksi:** Artı — güçlü sıfır-atış genelleme. Eksi — harici repo + sözlük
  dosyası gerektirir, çok ağır ViT-G kullanır, ve uydu-eğitimli DINOv3 yerine
  DINOv2'ye dayanır.

### 4.7 Sadece fikir aşamasında olanlar (KODDA YOK — dikkat)
- **SALAD / SelaVPR / CricaVPR / BoQ:** Modern VPR (yer tanıma) yöntemleri.
  **Yalnızca CLAUDE.md ve dokümanlarda geçiyor, hiçbir `.py` dosyasında yok.**
  İleride kıyaslanacak adaylar; çalışan bileşen değiller.
- **XFeat:** Çok hafif/hızlı bir nokta bulucu-eşleştirici (SuperPoint+LightGlue'ya
  ucuz alternatif). **Yalnızca `notes-to-me.txt`'de tek kelime olarak geçiyor**,
  kodda hiç referansı yok. Gömülü uçuş donanımı için ileride bir seçenek olabilir.

### Özet tablo

| Model / teknik | Kodumuzdaki durumu |
|---|---|
| **DINOv3 ViT-L/16 SAT-493M** | **ŞU ANKİ VARSAYILAN** omurga (her iki yol) |
| **VLAD / hard-VLAD** | **ŞU ANKİ VARSAYILAN** descriptor (DINOv3 yolu) |
| **FAISS (kosinüs)** | **ŞU ANKİ VARSAYILAN** geri getirme motoru |
| **SuperPoint + LightGlue** | **BAĞLI**, opsiyonel doğrula/hassaslaştır + alternatif high_rate |
| DINOv2 (CLS + patch) | İlk omurga; **hâlâ seçilebilir** |
| AnyLoc-VLAD-DINOv2 | **Seçilebilir alternatif** (harici repo+sözlük gerekir) |
| SALAD / SelaVPR / CricaVPR / BoQ | ⚠️ **Sadece dokümanda** — kod yok |
| XFeat | ⚠️ **Sadece bir not** — kod yok |

---

## 5. Kod tabanı haritası (klasör klasör, kısaca)

Ana kütüphane `vns/` altında (~119 `.py`, 18 paket). En çok dokunacağın yerler:

- **`vns/features/`** — Özellik çıkarımı. DINOv3 (`dinov3_extractor.py`), DINOv2
  (`patch_extractor.py`, `extractor.py`), VLAD (`vlad.py`), AnyLoc/cross-view
  (`cvgl_extractor.py`), omurga seçimi (`descriptor_factory.py`).
- **`vns/localization/low_rate/`** — Mutlak yeniden konumlandırma. FAISS tabanlı
  (`descriptor_faiss_relocalizer.py`), DINOv3+VLAD (`dinov3_vlad_relocalizer.py`),
  LightGlue doğrulayıcı (`lightglue_verifier.py`), seçim kaydı (`registry.py`).
- **`vns/localization/high_rate/`** — Kareden kareye izleme.
  (`visual_frame_tracker.py`, `lightglue_frame_tracker.py`, `sensor_manager.py`).
- **`vns/localization/fusion/`** — Durum kestirimi. (`simple_fusion.py`,
  `state_estimator.py`, ölçüm sözleşmeleri `measurements.py`).
- **`vns/localization/scheduler.py`** — low_rate ne zaman koşsun kararı.
- **`vns/pipeline/`** — Orkestrasyon. `navigation_pipeline.py` (temiz kompozisyon),
  `frame_matcher.py` (kare başına eşleştirme), `matcher_factory.py`,
  `dataset_preparation.py`.
- **`vns/runtime/`** — `test_flight.py` (sentetik test uçuşu motoru),
  `run_config.py` (gruplu yapılandırma), `events.py`.
- **`vns/datatest/`** — Gerçek veri seti tekrar oynatma (`python -m vns.datatest`).
  UAV-VisLoc / AerialVL dizilerini gerçek uçuş gibi oynatır.
- **`vns/simulation/`** — JSBSim dinamiği (`jsbsim_runner.py`), kare üretimi
  (`frame_source.py`), kamera modeli, mozaik, rota üreticiler.
- **`vns/matching/`** — Eşleştirme arka uçları: FAISS, template, patch, LightGlue,
  mekânsal kapı (`spatial_gate.py`).
- **`vns/communication/`** — MAVLink köprüsü ve mesajlar (`autopilot_adapter.py`,
  `mavlink_messages.py`, `messages.py`).
- **`vns/datasets/`** — Gerçek veri adaptörleri (`uav_visloc.py`, `aerial_vl.py`).
- **`vns/tiles/`** — Tile veritabanı, indirici, tile matematiği.
- **`vns/evaluation/`** — Metrikler (`metrics.py`), grafikler.
- **`vns/benchmark/`** — Kontrollü ve gerçek veri kıyas takımları.
- **`Atlas/`** — İnteraktif web arayüzü (tile tarayıcı + canlı test uçuşu /
  DataTest debug panelleri). **Kural:** VBN runtime, Atlas'ı asla import etmez;
  Atlas opsiyonel bir kokpittir.

Test takımı `tests/` altında ve pytest ile **~525 test** geçiyor (yeni
özellikler eklenirken bu sayı değişir; "byte-identical / default-OFF" yaklaşımı
sayesinde eklenen opsiyonel özellikler eski testleri bozmuyor).

---

## 6. Nasıl çalıştırılır?

```bash
# Gerçek veri seti tekrar oynatma (DataTest) — en sık kullanacağın yol:
cd /home/gz/VBN && PYTHONPATH=/home/gz/VBN .venv/bin/python -m vns.datatest \
  --dataset uav_visloc --root data/datasets/uav_visloc/extracted \
  --seq 03 --zoom 15 --matcher faiss

# Sentetik test uçuşu (JSBSim dinamiği ile):
python scripts/run_test_flight.py --route rectangle

# Atlas web arayüzü (tile tarayıcı + DataTest sekmesi):
python Atlas/scripts/tile_viewer.py   # tarayıcı: http://localhost:8765

# Kıyas takımları:
python -m vns.cli.run_benchmark
python -m vns.cli.run_real_benchmark --dataset uav_visloc
```

---

## 7. Bugüne kadar ne yaptık? (Modül modül durum)

Durum etiketleri: **done** = kurulu + doğrulanmış, açık engel yok;
**partial** = kurulu ve sınırlı koşulda çalışıyor ama bir engel kaldı;
**blocked** = kalan engel projenin şu anki araştırma cephesidir, çözülmeden
imzalanamaz.

| Modül | Durum | Özet (sayılarla) |
|-------|-------|------------------|
| **low_rate** | **blocked** | *Eğitilmiş* coğrafyada güçlü (P03: top-1 ~%80, CEP50 284 m). *Görülmemiş* parçalarda top-1 **~%27–34** (P01/P09) ve hiçbir kapı kombinasyonu "yanlış-kilit <%5 VE CEP50 <500 m" hedefine ulaşamadı. Engel **görülmemiş coğrafyada geri getirme kalitesi**, kablolama değil. |
| **high_rate** | **partial** | `VisualFrameTracker` + `LightGlueFrameTracker` var. Bir Kuzey-ekseni işaret hatası bulunup düzeltildi (commit 519ae30; `-heading` ile sürülmeli). Tek başına kayma/FPS henüz kıyaslanmadı. Runtime'a bağlı ama **varsayılan KAPALI**. |
| **fusion** | **partial → eğitilmiş coğrafyada doğrulandı** | `SimpleFusionEstimator` P03'te offline tekrar oynatmada: **284 m CEP50 / 521 m CEP90 / %1.9 yanlış-kilit** (matcher her 5 karede); margin kapısıyla **258 m / %0.7**. Global imzalanamaz çünkü low_rate girdisi kadar iyi olabilir. |
| **autopilot-egress** (MAVLink `GPS_INPUT`) | **partial** | `AutopilotAdapter` + `build_gps_input` `GPS_INPUT` gönderiyor; bağlı değilken güvenli no-op. **Henüz konum-kalite kapısı yok** — tahmin varsa gönderiyor. Gerçek enjeksiyondan önce bir güven/belirsizlik kapısı şart. |
| **SITL** (ArduPlane) | **partial / harici** | ArduPlane SITL kurulu (`/home/gz/ardupilot`, tcp:127.0.0.1:5760). Egress yolu buraya hedeflenebilir ama tam kapalı-döngü VNS→SITL testi henüz takımda yok. |
| **realistic-camera** (gerçek dron foto ↔ uydu ortofoto) | **blocked (araştırma)** | DataTest bunu projenin asıl çapraz-alan problemi olarak ortaya koydu: çıplak DINOv3-VLAD+LightGlue gerçek dron↔uydu'yu **çözmüyor** (kapısız ~2.5 km; tahmin etrafında kapı ~5 km'ye ıraksıyor; doğrulama+heading held=1.0). Bu bir hata **değil**. |

**Bugün imzalanabilecek tek şey:** `low_rate + fusion` ikilisi, offline tekrar
oynatmada, **eğitilmiş coğrafyada** (P03: 284 m CEP50 / %1.9 yanlış-kilit ya da
margin kapısıyla 258 m / %0.7). Bu gerçek, tekrarlanabilir bir sonuç ve meşru bir
kilometre taşı.

---

## 8. Hangi deneyleri yaptık, hangi sonuçları aldık?

### F-serisi (B3-FT model + füzyon, UAV-VisLoc üzerinde DataTest tekrar oynatma)

Model **B3-FT**: Game4Loc ViT-B 768-boyutlu, UAV-VisLoc 03+04 *aynı-bölge*
parçalarında ince ayarlanmış. Protokol: z16 `dataset_ortho`, tüm dizi (stride-1),
füzyon modu, low_rate her 5 karede.

| Koşu | CEP50 (m) | CEP90 (m) | Yanlış-kilit | Held (susma) |
|------|-----------|-----------|--------------|--------------|
| **P03** (eğitilmiş) kapısız | 284 | 521 | %1.9 | %0 |
| P03 margin kapısı | **258** | — | **%0.7** | %6.4 |
| **P01** (görülmemiş) kapısız | 632 | 2695 | %34 | %0 |
| P01 her iki kapı | 891 | — | %15.5 | %57 |
| **P09** (görülmemiş) kapısız | 682 | 7014 | %45 | %0 |
| P09 her iki kapı | 1610 | 4548 | %7.3 | %73 |

**Karar:** görülmemiş parçalarda "yanlış-kilit <%5 VE CEP50 <500 m" → **hiçbir
kombinasyon geçemedi**. P03 (eğitilmiş) koşulu korundu, hatta iyileşti.

Bu seride ayrıca: bir füzyon kare/poz senkron hatası bulunup düzeltildi (fix
kalitesi 3025 m → 230 m); kapı altyapısı eklendi (ek, varsayılan-KAPALI).

### B-serisi model varyantları (B3 / B4 / B5 + yeniden yakalama)

Format: **CEP50 / top-1 / recall**

| Parça | B3 (aday) | B4 (dengesiz) | B5 (dengeli) |
|-------|-----------|---------------|--------------|
| P01 | **705 / %29 / %82** | 917 / %30 / %72 | 739 / %27 / %78 |
| P03 | 210 / %82 / %99 | 207 / %80 / %100 | 212 / %76 / %100 |
| P09 | **685 / %34 / %70** | 684 / %33 / %71 | 1000 / %28 / %72 |

**EN ÖNEMLİ SONUÇ:** görülmemiş bölgede top-1 doğruluğu B3/B4/B5 boyunca
**~%27–34'te sabit kaldı**. Yani UAV-VisLoc içi eğitim varyasyonları **tükendi**.
**B3 aday model olarak kalıyor.** Kaldıraç artık ya **veri çeşitliliği**
(tarih-uyumsuz çiftler, AerialVL) ya da **mimari** (fine-zoom LightGlue doğrulama
kapısı).

### Diğer kıyas takımları (kısaca)
- **Golden Controlled Suite** — `TemplateMatcher` kullanır, model performansını
  değil **kablolama doğruluğunu** test eder. Geçmesi gerçek dünya hazırlığını
  *kanıtlamaz*.
- **Flight Compare (`faiss_verify`)** — her rota için `TestFlightRunner`'ı iki kez
  sürer: ham FAISS vs FAISS+LightGlue doğrulama. **Önemli uyarı: sayılar
  iyimser** — kamera kareleri, doğrulayıcının eşleştirdiği *aynı* mozaikten
  kesiliyor (`synthetic_same_mosaic`). Gerçek dron görüntüsü çok daha zor.

---

## 9. Projenin asıl darboğazı (dürüstçe)

> **Projeyi kilitleyen tek sayı: görülmemiş coğrafyada geri getirme top-1
> doğruluğu ~%30'dan ~%50–60'a çıkmalı.**

- Bunun altında **füzyon sistemi taşıyamaz.** P03'ü ~%80 top-1 ile taşıyor;
  P01/P09'u ~%30 top-1 ile taşıyamıyor.
- **Kapı hileleri hatayı yeniden dağıtır ama sinyal yaratmaz.** Yanlış-kilidi
  düşürürler, ama bunu held-rate'i (susmayı) patlatarak ve medyanı kaydırarak
  yaparlar (örn. P09'da her iki kapı yanlış-kilidi %7.3'e indiriyor ama held %73'e
  fırlıyor). Kapı zayıf geri getirmeyi *kurtaramaz*; sadece iyi geri getirmeyi
  *korur*.
- İlginç ve kilit gözlem: gerçek görüntüde **recall@top-10 ≈ %93–99 ama top-1 ≈
  %16–35**. Yani doğru parça neredeyse hep aday havuzunun *içinde*, ama descriptor
  onu *birinci sıraya koyamıyor*. Cevap geri getiriliyor ama tanımlanamıyor.
- **Çapraz-alan problemi:** kamera = gerçek dron fotoğrafı, harita = ayrı bir uydu
  ortofotosu. Çıplak DINOv3-VLAD+LightGlue bunu doğrudan çözmüyor. Bu bir hata
  değil, projenin çekirdek araştırma problemi.

---

## 10. En yeni mimari kaldıraç: fine-zoom LightGlue doğrulama kapısı

**Durum: kablolama KURULDU ve birim testleri yazıldı; ek + varsayılan-KAPALI;
henüz GPU'da KIYASLANMADI.** Kapalıyken tüm takım byte-identical (525 geçti).

- **Hedeflediği sorun:** Gerçek dron↔uydu'da LightGlue doğrulama katmanı şu anda
  karelerin **~%100'ünü reddediyor** (`held=1.0`). Çünkü kaba çözünürlüklü harita
  parçası (z15/z16, ~4 m/piksel) detay açısından fakir; çapraz-alan eşleştirmesi
  için yeterli doku yok.
- **Çözüm — "GSD-band split":** Adayları yine **kaba** zoom'da bul (FAISS indeksi
  değişmez), ama her adayı **daha ince** bir referanstan (veri setinin kendi tam
  çözünürlüklü ortofotosu `zoom+2`'de yeniden tile'lanmış, ~4× ince) render edip
  doğrula. Böylece LightGlue'nun eşleştirecek dokusu olur.
- **Kazanma koşulu:** `held` 1.0'ın altına düşer VE görülmemiş parçada
  yanlış-kilit düşerken CEP korunur — yani kapı, gerçek düzeltmeleri çöpe atmadan
  çapraz-alan yanlış-kilitlerini ayırt eder.
- **`atlas_esri` sınırı:** Bu kaynakta tam çözünürlüklü ortofoto yok, o yüzden
  doğrulayıcı kabaya düşer (no-op). Önce `dataset_ortho` üzerinde doğrula.

---

## 11. Metrikler — neyi nasıl ölçüyoruz, sonucu nasıl okuruz?

Her şey kare başına **tek bir çekirdek sayıya** dayanır: **`error_m`** = gerçek
konum ile tahmin edilen konum arasındaki mesafe (metre). Küçük = iyi. Diğer her
metrik ya bunu özetler ya da "modül ne kadar sık cevap verdi" sayar.

**Önce kareleri kovalara ayırırız** (oran metriklerinin paydası budur):
- `total_events` — tüm kareler.
- `skipped` — kameranın render edemediği kareler (harita kenarı vb.); modülün
  suçu değil, oranlardan dışlanır.
- `evaluated_frames` = `total_events − skipped` — **tüm oranların paydası.**
- `accepted_frames` — modülün bir konuma "bağlandığı" kareler.
- `held` — modülün cevap *vermeyi reddettiği* kareler. Emin değilken susmak
  **iyidir**; emin ve yanlış olmaktan güvenlidir.
- `false_locks` — kabul edilen ama hatası eşiği (varsayılan 200 m) aşan kareler.
  **Tehlikeli durum: hem emin hem yanlış.**

**Hata metrikleri (yalnız kabul edilen karelerde):**
- **RMSE** — karelerin karesel ortalamasının kökü; büyük hataları sert cezalandırır.
- **CEP50** — *medyan* hata. "CEP50 = 4 m" → fikslerin yarısı 4 m içinde. Tipik
  kaliteyi verir, aykırı değerlere dayanıklı.
- **CEP90** — fikslerin %90'ının içinde olduğu yarıçap. **Asıl geç/kal eşiği bu**
  (kabul: CEP90 ≤ 50 m). Ortalama birkaç kötü kareyi gizler; CEP90 gizlemez.
- `max_error_m`, `under_100m_pct`, `under_300m_pct` — destekleyici görünümler.

**Oran metrikleri (güvenlik sayıları, `evaluated_frames` üzerinde):**
- **held_rate** — ne sıklıkta sustu. Biraz susma sağlıklı; 1.0'a yakın susma
  "her şeyi reddediyor" demektir (başarısızlık). Kabul kuralı: `held_rate ≤ 0.5`.
- **false_lock_rate** — **ne sıklıkta emin-ama-yanlış oldu. EN KRİTİK GÜVENLİK
  METRİĞİ budur.** Konfigürasyonları karşılaştırırken ortalama hatayı değil bunu
  kıyaslarız (çünkü ham koşu her karede bağlanır, doğrulama koşusu seçerek
  bağlanır; ortalamaları farklı paydadadır, adil değildir — ama yanlış-kilit oranı
  aynı paydadadır).

**top-1 retrieval doğruluğu** — FAISS geri getirme aşamasını ölçer; projenin
döndüğü sayı budur. "FAISS'in döndürdüğü en iyi parça gerçekten doğru parça mı?"
Hedef: görülmemişte ≳%50–60; şu an ~%27–34.

**drift** — high_rate izleyicinin metriği. Mutlak fiks olmadan, sadece göreli
hareketle konum hatasının yavaş birikmesi. Ölçülen saf high_rate kayması 192 kare
üzerinde **~4.6–7.3 km** mertebesinde — yani high_rate tek başına bir çözüm değil,
mutlak fiksler *arasında* bir kısa-vade köprüsüdür.

**Bir kıyas sonucunu nasıl okurum?** `faiss_verify` her rotayı iki kez uçurur:
- `faiss_raw[...]` — sadece geri getirme; **bilgi amaçlı, hep geçer** (kötü olması
  doğrulayıcının düzelteceği *girdidir*, başarısızlık değil).
- `faiss_verify[...]` — **notlanan koşu.** Sadece şu koşulların hepsi sağlanırsa
  geçer: `cep90_m ≤ 50` VE `held_rate ≤ 0.5` VE `false_lock_rate ≤ raw` VE
  `evaluated_frames > 0`.

Sağlıklı bir satır şuna benzer:
`sweep-1: verify passed=True cep90=4.2 m false_lock=0.000 (raw 1.000) held=0.000 n=24`
— 24 kare, %90'ı 4.2 m içinde, hiç yanlış-kilit yok (ham olsa %100 olurdu), hiç
susma yok. **Tek uyarı:** yeşil takım **iyimserdir**, çünkü kamera karesi
doğrulayıcının eşleştirdiği aynı mozaikten kesilir. Yeşil = "pipeline doğru",
"sahaya hazır" demek değil.

---

## 12. Yol haritası ve sıradaki somut adım

Milestone'lar (kullanıcının `notes-to-me.txt` listesinden) ve gerçek durumları:

1. **low_rate geliştirme** — *partial* (eğitilmişte doğrulandı, genel modül olarak
   *blocked*). Engel: görülmemiş coğrafyada top-1 ~%30. **Bu, tüm projeyi
   kilitleyen sayı.**
2. **high_rate geliştirme** — *partial*. Modüller var, kritik işaret hatası
   düzeltildi (519ae30); tek başına kayma/FPS henüz kıyaslanmadı; varsayılan KAPALI.
3. **fusion + testler** — *partial → eğitilmişte doğrulandı*. P03'te 284 m CEP50.
   Globalde imzalanamaz çünkü low_rate'e bağımlı.
4. **ArduPilot / PX4 entegrasyonu (MAVLink enjeksiyon)** — *partial*. Egress var,
   ama **konum-kalite kapısı yok**; gerçek enjeksiyondan önce şart.
5. **ArduPilot SITL uçuşu + uçtan uca SITL testleri** — *partial / harici*. SITL
   kurulu; kapalı-döngü test henüz takımda yok. Pratikte 1. milestone'a bağlı.
6. **Gerçekçi kamera ile tam test/benchmark** — *blocked (araştırma)*. DataTest tam
   bunun için kuruldu ve çapraz-alan boşluğunu ölçtü. 1. milestone ile aynı engel.
7. **Sonrası: filtreleme / doğrulama / skorlama alt-modülleri** — *başlamadı*
   (doğru şekilde 6'ya bağlı). Erken prototipler (margin kapısı, innovation kapısı,
   yeniden yakalama) zaten var.

### SIRADAKİ TEK SOMUT ADIM

**fine-zoom LightGlue doğrulama kapısını `dataset_ortho` üzerinde GPU'da
doğrulamak.** Kablolama kurulu, varsayılan-KAPALI, 13 birim testi geçiyor; ama
henüz GPU'da kıyaslanmadı.

- **Neden bu adım:** Bağlayıcı kısıt üzerindeki iki kaldıraçtan en ucuzu (diğeri
  veri-çeşitliliği eğitimi). Doğru parça zaten ilk-10 havuzunda (recall@10
  ~%93–99) ama yanlış sıralanmış olduğu için, daha güçlü bir yeniden-sıralayıcı
  **yeniden eğitim olmadan** doğruluğu yükseltebilir.
- **Nasıl doğrulanır (tek-düğme A/B):** Aynı koşuyu `--verify-fine-zoom` kapalı ve
  açık çalıştır; hem eğitilmiş (P03) hem görülmemiş (P01) parçada; hem CLI/low_rate
  yolunda hem `run_datatest_pipeline(cfg, mode="fusion")` yolunda. **Kazanırsak:**
  `held` 1.0'ın altına düşer ve görülmemiş parçada yanlış-kilit düşerken CEP korunur.

---

## Hızlı başlangıç için 5 maddelik özet

1. **Amaç:** GPS olmadan, alttan bakan kamerayı uydu haritasıyla eşleştirip uçağın
   mutlak konumunu bulmak; sonra MAVLink ile otopilota beslemek.
2. **Üç modül:** high_rate (göreli, hızlı) tahmin eder, low_rate (mutlak, yavaş)
   düzeltir, fusion nihai konumu sahiplenir.
3. **Modeller:** DINOv3 (özellik) → VLAD (özet) → FAISS (geri getirme) →
   SuperPoint+LightGlue (doğrula + hassaslaştır). Hepsi sadece özellik/eşleştirme;
   konumu füzyon üretir.
4. **Asıl problem:** Görülmemiş coğrafyada top-1 ~%30, oysa ~%50–60 lazım. Eğitilmiş
   bölgede sistem güçlü (P03 CEP50 284 m), görülmemişte değil. Bu bir hata değil,
   çapraz-alan araştırma problemi.
5. **Sıradaki adım:** fine-zoom doğrulama kapısını GPU'da test etmek.

---

*Bu doküman, kod tabanının ve `docs/` altındaki MODULE_STATUS.md,
F_SERIES_FINAL_REPORT.md, LOCALIZATION_ARCHITECTURE.md, METRICS.md,
CONCEPTS_FAQ.md dosyalarının 2026-06 tarihli durumuna dayanır. Sayılar ve modül
durumları değiştikçe güncellenmelidir.*
