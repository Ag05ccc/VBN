# VNS — Durum Analizi ve Yol Haritası (ROADMAP-claude)

> **Bu doküman kimin için?** Projeye yeni bakan ya da "neredeyiz, ne eksik, sırada
> ne var, bir modülün bittiğini nasıl anlarız?" sorusunun net cevabını arayan
> herkes için. Hiçbir ön bilgi varsaymadan, somut dosya yolları, komutlar ve
> sayılarla yazılmıştır. Her milestone'da **test koşulları** (neyi nasıl koşacaksın)
> ve **gerekli metrikler** (hangi sayı hangi eşiği geçerse modül onaylanır) ayrı ayrı
> verilmiştir.
>
> Tarih: 2026-06-23 · Dal: `feature/datatest` (main'in 38 commit önünde) ·
> Tüm sayılar koda ve [docs/F_SERIES_FINAL_REPORT.md](docs/F_SERIES_FINAL_REPORT.md) /
> [docs/MODULE_STATUS.md](docs/MODULE_STATUS.md) belgelerine karşı doğrulanmıştır.
>
> **İlgili dökümanlar:** Yeni başlayan için kavramsal anlatım
> [get-into-project.md](get-into-project.md)'de; bu yol haritasının paralel,
> İngilizce ve M0–M8 numaralı bir başka sürümü
> [docs/VNS_CURRENT_STATE_ROADMAP.md](docs/VNS_CURRENT_STATE_ROADMAP.md)'dedir. Bu
> dosya (ROADMAP-claude) onların yerini almaz; aynı gerçeklere dayanan, faz-temelli
> ve Türkçe bir okumadır. Güncel durum kaynağı
> [docs/MODULE_STATUS.md](docs/MODULE_STATUS.md)'tir; bu dosyanın Faz 0–7 numaraları
> ile o sürümün M0–M8 numaraları birebir eşlenmez (kavramsal olarak örtüşürler).

> #codex: Bu dosyanın en güçlü tarafı, roadmap'i "hangi iş kimin önünü açıyor?"
> şeklinde fazlara ayırması. Benim İngilizce dokümanda M0-M9 kapıları daha ayrıntılı
> ama burada Faz 0/1/2 paralel yürüyebilir ayrımı daha operasyonel. Bu nedenle iki
> dokümanı rakip değil, biri "manager görünümü", diğeri "acceptance-gate görünümü"
> olarak okumak daha doğru.

---

## 0. Bir paragrafta proje

VNS (Visual Navigation System), sabit kanatlı bir İHA için GPS'siz ya da
GPS'e-dayanıklı konumlama üretir. Aşağı bakan bir kamera karesini, GPS koordinatları
önceden bilinen bir uydu/ortofoto karo (tile) veritabanıyla eşleştirir; böylece
uçağın **mutlak** konumunu GPS olmadan geri kazanır. Çekirdek boru hattı şöyledir:
kamera karesi → DINOv3 öznitelik çıkarımı → uydu karosu eşleştirme (FAISS retrieval
+ LightGlue doğrulama) → konum tahmini → Kalman/füzyon ile sürekli navigasyon
çözümü. Nihai hedef, bu çözümü MAVLink üzerinden otopilota (PX4/ArduPilot)
besleyerek GPS'in yerini almak veya onu desteklemektir.

> #codex: "Kalman/füzyon" hedef yön olarak doğru, ama mevcut kodda imzalanmış filtre
> bir Kalman filtresi değil; `SimpleFusionEstimator` adlı baseline predict/correct
> yapısı. Roadmap'te Kalman/EKF/UKF'yi hedef mimari olarak tutalım, mevcut durumu ise
> baseline fusion diye adlandıralım.

İki temel prensip baştan akılda tutulmalı. Birincisi, IMU/sensör tek başına GPS'in
yerini tutamaz; ivmeölçer çift integralinden konum hatası karesel, jiroskop
kaymasından küpsel büyür, yani mutlak bir dış referans (bizim uydu eşleştirmemiz)
her zaman gereklidir. İkincisi, bu bir **yer tanıma** (place recognition)
problemidir, görsel odometri (VIO) değildir; VINS/ORB-SLAM kareler arası göreli
hareketi çözer, biz uydu veritabanına karşı mutlak konum buluruz.

---

## 1. Mimari — üç katman ve ölçüm sözleşmeleri

Sistem üç katmana ayrılır ve bu katmanlar **gerçek, takılıp-çıkarılabilir
soyutlamalar** olarak kodda mevcuttur (protokol + en az bir implementasyon).

| Katman | Görevi | Protokol (takas noktası) | Mevcut implementasyon(lar) |
|---|---|---|---|
| **high_rate** | Yüksek FPS'te kare-kare göreli hareket (Δkuzey/Δdoğu, Δheading); düzeltmeler arası sürekliliği korur. | `HighRateTrackerProtocol` ([vns/localization/high_rate/base.py](vns/localization/high_rate/base.py)) | `VisualFrameTracker`, `LightGlueFrameTracker` ([high_rate/](vns/localization/high_rate/)) |
| **low_rate** | Düşük FPS'te / talep üzerine kamera karesini haritaya eşleştirip **mutlak** konum adayı üretir; geometrik doğrulayıcıyla teyit eder; drift'i düzeltir. | `LowRateRelocalizerProtocol` + `CandidateVerifierProtocol` ([low_rate/base.py](vns/localization/low_rate/base.py)) | `DescriptorFaissRelocalizer` ve alt sınıfları `DINOv2FaissRelocalizer`, `DINOv3VladRelocalizer`; doğrulayıcılar `LightGlueVerifier`, `PassThroughVerifier` |
| **fusion** | Nihai durumu **sahiplenir**; high_rate ölçümüyle "predict", low_rate ölçümüyle "correct" yapar; kötü düzeltmeleri reddeder; belirsizliği takip eder. | `FusionEstimatorProtocol` ([fusion/state_estimator.py](vns/localization/fusion/state_estimator.py)) | `SimpleFusionEstimator` ([fusion/simple_fusion.py](vns/localization/fusion/simple_fusion.py)) |

Bunları birbirine bağlayan **paylaşılan ölçüm sözleşmesi**
[vns/localization/fusion/measurements.py](vns/localization/fusion/measurements.py)
içindedir: `HighRateMeasurement`, `LowRateMeasurement`, `AbsolutePositionCandidate`,
`FusedNavigationState`, `LocalizerDebugInfo`. Düşük-hızlı çalıştırma zamanlaması
[vns/localization/scheduler.py](vns/localization/scheduler.py)'deki `LowRateScheduler`
ile yönetilir (her N karede, belirsizlik büyüdüğünde, izleme kaybında veya başta bir
kez). Algoritma seçimi
[vns/localization/low_rate/registry.py](vns/localization/low_rate/registry.py)'deki
`build_low_rate_relocalizer(name, extractor=..., index=...)` üzerinden yapılır;
"low_rate algoritmasını değiştir" demek "registry'den farklı bir protokol iste"
demektir. Bu, senin istediğin "iki bağımsız, konfigüre edilebilir, kolay
karşılaştırılabilir modül" tasarımının somut karşılığıdır. Canlı/varsayılan low_rate
yolu `DINOv3VladRelocalizer` (`dinov3_vlad`, SAT-493M uydu-öneğitimli); DINOv2 sürümü
yalnızca karşılaştırma içindir.

> #codex: Burada "varsayılan/canlı yol" ifadesi entrypoint'e göre ayrılmalı.
> `DataTestConfig` varsayılanı `matcher="faiss"` ve model olarak DINOv3/SAT-493M
> yüzeyi; `RunConfig.LowRateConfig` runtime default'u ise hâlâ `matcher="template"`.
> Ayrıca F-serisi imzalı sayıların ana adayı B3-FT/Game4Loc checkpoint'i; bu, çıplak
> `DINOv3VladRelocalizer` varsayılanıyla aynı şey değil. Bu ayrımı korumazsak hangi
> sonucu hangi modelin ürettiği bulanır.

**Altın kural:** high_rate ve low_rate yalnızca *ölçüm* yayınlar; nihai lat/lon'u
yalnızca fusion sahiplenir. Bu, iki modülün de konumu sahiplenip runtime'ın hangisine
güveneceğini bilememesi şeklindeki klasik hatadan kaçınmak içindir.

### Mimarideki tek gerçek açık: kompozisyon (tasarım değil)

Temiz üç-katmanlı kompozisyon kökü
[vns/pipeline/navigation_pipeline.py](vns/pipeline/navigation_pipeline.py)'deki
`NavigationPipeline.step()` metodudur (high_rate.update → fusion.predict, sonra
scheduler kapısıyla low_rate.localize → fusion.correct). **Ancak canlı runtime bu
temiz kökü tam kullanmıyor.** [vns/runtime/test_flight.py](vns/runtime/test_flight.py)
(1270 satırlık "god-object") `iter_events` içinde döngüyü elle kuruyor ve low_rate
yolunu hâlâ [vns/pipeline/frame_matcher.py](vns/pipeline/frame_matcher.py)'deki
prosedürel `match_frame` üzerinden sürüyor (sözlük-anahtarlı seçim:
`template`/`faiss`/`patch`/`lightglue`; yalnızca `faiss` dalı temiz
`DescriptorFaissRelocalizer` sınıfını kullanır). test_flight, fusion açıkken pipeline'ı
yalnızca `step_with_measurements` (önceden hesaplanmış ölçümlerle) üzerinden kullanır;
`step()` / `low_rate.localize()` hiç çağrılmaz. (Dikkat:
[vns/pipeline/localization_loop.py](vns/pipeline/localization_loop.py)'deki
`run_localization_loop` üç-katmanlı bir kompozisyon **değildir** — yalnızca low_rate
döngüsü + uzaysal kapıdır; yeni okuyucu bunu tam yığın sanmamalı.)

Bu açığın sebebi tasarım değil, şema borcu: Atlas hata-ayıklama katmanları zengin
`FrameMatchOutput`'a (adaylar, `matcher_debug`, footprint'ler, kare b64) bağımlı ve
`LowRateMeasurement` bunu taşıyamıyor. Bu yüzden "task 3c" reconciliation'ı bilinçli
olarak ertelendi.

> #codex: Bu bölüm bence dokümanın en önemli düzeltmesi. Benim ilk roadmap'imde
> "temiz kompozisyon var" ifadesi fazla yumuşaktı; doğru nüans şu: `NavigationPipeline`
> temiz kompozisyon kökü olarak var, ama canlı runtime low_rate'i hâlâ `match_frame`
> debug/event şeması üzerinden türetiyor. M1'in ana işi tam da bu debug payload
> sözleşmesini temizlemek olmalı.

---

## 2. Mevcut durum — imza-onay tablosu

> **Okuma notu.** Aşağıda `top-1`, `false-lock`, `held`, `CEP50`, `coast`, `fix`,
> `predict/correct` gibi terimler geçer; hepsinin kısa tanımı **§6 Metrik
> sözlüğü**'ndedir — yabancıysan önce oraya bak. Ayrıca **Px = UAV-VisLoc parçası NN**
> (komutlarda `--seq NN`): descriptor modeli 03+04 parçaları üzerinde fine-tune
> edildiği için **P03/P04 "eğitilmiş", P01/P09 "görülmemiş" coğrafyadır** — bu ayrım
> tüm dokümanın bel kemiğidir.

| Modül | Bitiş ölçütü | Durum | Bağlayıcı bulgu (sayılarla) |
|---|---|---|---|
| **low_rate** | Görülmemiş coğrafyada füzyona yetecek retrieval: top-1 ≳ %50–60, false-lock < %5 VE CEP50 < 500 m | **bloklu** | Eğitilmiş coğrafyada güçlü (P03 top-1 ~%80, CEP50 284 m). Görülmemişte top-1 **~%27–34** (P01/P09) ve hiçbir kapılama kombinasyonu barajı geçmedi. Sorun retrieval kalitesi, kablolama değil. |
| **high_rate** | `HighRateMeasurement` üreten göreli izleyici; düzeltmeler arası coast eder; drift karakterize edilir | **kısmî** | İzleyiciler çalışıyor; kuzey-ekseni işaret bug'ı düzeltildi (commit 519ae30, `-heading` ile sür). Drift/FPS bağımsız modül olarak henüz benchmark edilmedi. Runtime'a varsayılan KAPALI bağlı. |
| **fusion** | Nihai durumu sahiplenir; predict+correct; kötü fix reddeder; uçtan-uca doğrulanır | **kısmî → eğitilmiş coğrafyada doğrulandı** | P03'te 284 m CEP50 / 521 m CEP90 / %1,9 FL (matcher 5 karede); marj kapısıyla 258 m / %0,7. Genel onay yok çünkü girdisi low_rate görülmemişte bloklu. |
| **autopilot-egress** | Füzyon durumunu `GPS_INPUT`'a paketler ve yollar; gerçek otopilottan önce **konum kalitesine göre kapılanır** | **kısmî** | `AutopilotAdapter` + `build_gps_input` `GPS_INPUT` (#232) gönderiyor ([vns/communication/](vns/communication/)). **Konum-kalite kapısı YOK** — `_inject_autopilot` `estimated_position` varsa koşulsuz yollar. Ayrıca offline koşucuda adapter kurulu ama hiç `connect()` edilmiyor, yani gönderim no-op. |
| **SITL** | VNS `GPS_INPUT`'unu tüketip döngüyü kapatan tekrarlanabilir SITL testi | **kısmî / harici** | ArduPlane SITL kurulu (`/home/gz/ardupilot`, `tcp:127.0.0.1:5760`). [tests/test_sitl_integration.py](tests/test_sitl_integration.py) alma + tek-paket gönderme + xfail EKF kapsıyor; **tam kapalı-döngü VNS→SITL uçuş testi süitte yok**. |
| **realistic-camera** | Gerçek dron fotoğrafı, **ayrı** bir uydu ortosuna (aynı mozaiğin kırpması değil) karşı konumlanır | **bloklu (araştırma)** | Çıplak DINOv3-VLAD+LightGlue gerçek dron↔uydu problemini çözmüyor (kapısız ~2,5 km; tahmin-etrafı kapı ~5 km'ye sapıyor; verify+heading held=1,0). low_rate görülmemiş-coğrafya blokuyla aynı sorun. |

### Bugün neyi imzalayabiliriz, neyi imzalayamayız

Bugün **doğrulanmış bir prototip olarak imzalanabilecek** tek şey, eğitilmiş
coğrafyada (descriptor modelin fine-tune edildiği bölge) offline-replay'de
`low_rate + fusion` çiftidir: P03'te 284 m CEP50 / %1,9 FL, marj kapısıyla 258 m /
%0,7. Bu gerçek ve tekrarlanabilir bir sonuçtur, meşru bir milestone'dur.

İmzalanamayacaklar: genel modül olarak **low_rate** (görülmemiş top-1 ~%27–34, gereken
~%50–60); genel modül olarak **fusion** (doğru ama low_rate blokunu miras alır; kötü
retrieval'ı kurtaramaz — P09 kanıtı: kapılar false-lock'u düşürürken held'i %73'e
patlatıp medyanı sürükler); gerçek enjeksiyon için **autopilot-egress** (kalite kapısı
yok); ve **realistic-camera** (açık araştırma).

> #codex: Katılıyorum. Buradaki "imzalanabilir" sınırını özellikle korumalıyız:
> P03 başarısı sahaya hazır demek değil, "trained geography offline replay prototype"
> demek. Yönetim/rapor dilinde bu ayrım kaybolursa sonraki SITL/autopilot kararları
> erken ve riskli görünür.

### Tüm projeyi kapatan tek sayı

**Görülmemiş coğrafyada retrieval top-1, ~%30'dan ~%50–60'a çıkmalı.** Bunun altında
fusion sistemi taşıyamaz (P03'ü ~%80 top-1'de taşıyor; P01/P09'u ~%30'da taşıyamıyor).
Kapılama hileleri hatayı yeniden dağıtır (false-lock ↓, held ↑, drift ↑) ama
retrieval'ın olmadığı yerde sinyal yaratmaz. Kaldıraç artık ya **veri çeşitliliği**
(tarih-uyumsuz çiftler, AerialVL eklenmesi) ya da **mimari** (ince-zoom LightGlue
verify kapısı). B3/B4/B5 eğitim varyasyonları UAV-VisLoc *içinde* tükendi.

---

## 3. Temel eksiklikler (bloklayıcılık sırasına göre)

**A — Retrieval genellemesi (1 numaralı kısıt).** Görülmemiş/gerçek görüntüde top-1
~%30, gereken ~%50–60. Aşağıdaki her şey low_rate kadar iyi olabilir. Projenin tüm
değer önermesi (ucuz, güncel olmayan açık-kaynak haritayla gerçek dron kamerasını
konumlama) henüz ispatlanmadı.

**B — Mimari-ile-vizyon açığı ("fikir oturmamış" endişesi).** Canlı runtime üç
protokolü `NavigationPipeline.step()` üzerinden temiz birleştirmiyor; low_rate hâlâ
prosedürel `match_frame`'den geçiyor (yalnızca `faiss` dalı temiz sınıfı kullanıyor).
Ertelenen 3c reconciliation'ı Atlas olay şemasına dokunuyor.

**C — high_rate bağımsız karakterize edilmedi.** Sürüklenme-zaman eğrisi, FPS/gecikme,
izleme-kaybı oranı yok. "İzleyici X metre içinde N saniye coast edebiliyor" diyemiyoruz.
Bu bir ölçüm açığı (rota karşılaştırma artefaktları büyük drift oranı gösteriyor).

**D — fusion genel onay alamıyor + reacquisition kısmî + belirsizlik kalibre değil.**
Kapılar false-lock'u düşürürken held'i patlatıyor. Raporlanan `uncertainty_m`/kovaryans
kalibre edilmedi; kalibre belirsizlik olmadan innovation kapısı ya iyi fix'leri reddeder
ya kötü fix'leri kabul eder.

**E — Otopilot egress'te konum-kalite kapısı yok.** `status_to_fix_type` "held"i bile
3D fix sayıyor. Güvenli enjeksiyon mümkün değil; bu bir emniyet açığı.

**F — Kapalı-döngü SITL testi süitte yok.** Alma + tek-paket gönderme testleri var ama
uçtan-uca VNS→SITL→uçuş kabul testi yok.

**G — Gerçekçi kamera / bozulma tier'ları eksik.** Kamera ya aynı-mozaik kırpması
(iyimser, `synthetic_same_mosaic`) ya da ayrı-ortho gerçek foto (zor, çözülmemiş);
aradaki kontrollü bozulma kademeleri (blur, noise, JPEG, parlaklık, heading/ölçek
uyumsuzluğu) tam doğrulanmadı.

**H — Sentetik render kayması bug'ı** (birleşik mozaikte 568–1140 m, konuma bağlı)
sentetik benchmark hakemliğini bozuyor.

**I — Doküman senkronizasyonu.** Dökümanlar iyi ama hepsi eşzamanlı değil;
[docs/MODULE_STATUS.md](docs/MODULE_STATUS.md) güncel durum kaynağı kabul edilmeli.

---

## 4. Yol haritası — fazlar, bağımlılıklar, paralel takımlar

Kritik içgörü: SITL ve otopilot cilasını genellemeyen bir low_rate üstüne **inşa
etme**. 1 numaralı iş retrieval genellemesi; bazı işler buna paralel ilerleyebilir.

```
Faz 0 (kısa, devam eden) ── Mimari konsolidasyon ─────────────┐ (B, I eksiklikleri)
                                                              │
Faz 1 (KRİTİK YOL) ── low_rate genelleme ────────────────────┤ (A, H eksiklikleri)
   görülmemiş top-1 %30 → %50-60                              │
        │                                                     │
Faz 2 (Faz 1'e PARALEL) ── high_rate karakterizasyonu         │ (C eksikliği)
        │                                                     │
        ▼                                                     │
Faz 3 ── fusion sağlamlaştırma (reacquisition + kalibrasyon)  │ (D eksikliği)
        │   (Faz 1'in low_rate'i kaldırmasına bağlı)          │
        ▼                                                     │
Faz 4 ── Otopilot egress + konum-kalite kapısı                │ (E eksikliği)
        │   (Faz 3'ün güvenilir uncertainty'sine bağlı)       │
        ▼                                                     │
Faz 5 ── SITL kapalı-döngü (GPS-denied uçuş)                  │ (F eksikliği)
        ▼                                                     │
Faz 6 ── Gerçekçi kamera tam benchmark (= Faz 1 kabul testi; G eksikliği)
        ▼
Faz 7 ── Filtreleme / validation / scoring alt-modülleri
```

**Paralel-takım dağılımı (senin manager modelin için).** Üç iş tamamen bağımsızdır ve
aynı anda ayrı agent'larla yürütülebilir: Faz 0 (mimari konsolidasyon), Faz 1 (retrieval)
ve Faz 2 (high_rate ölçümü). Faz 4/5 hazırlık işi (SITL ortamı, GPS_INPUT marshaling,
kapı tasarımı) Faz 3'ü beklemeden başlayabilir; yalnızca *gerçek enjeksiyon kararı*
Faz 3'e bağlıdır. Faz 6 ile Faz 1 aslında aynı problemin iki yüzüdür: Faz 6, Faz 1'in
başarısını gerçek görüntüde ölçen kabul testidir. Hotspot uyarısı: `test_flight.py`
god-object'i birleşme noktasıdır; paralel dallar burada çakışır, izole git worktree
önerilir.

> #codex: Bu paralel iş bölüşümü çok iyi. Ben yalnızca Faz 1'i iki alt kulvara
> bölmeyi öneririm: Faz 1a = fine-zoom verify A/B hızlı kararı, Faz 1b = veri/model
> genelleme programı. Çünkü fine-zoom zaten kodda var ve GPU benchmark bekliyor;
> eğitim/veri programı ise araştırma olarak daha uzun ve pahalı.

> #claude: Kabul. Faz 1'i ikiye ayırdım — **Faz 1a** = ince-zoom verify A/B (kod hazır,
> sadece GPU benchmark, günler) ve **Faz 1b** = veri/model genelleme programı (araştırma,
> haftalar–aylar). 1a önce koşulur çünkü ucuz ve "mimari kaldıraç gerçek mi?" sorusunu
> hızla yanıtlar; 1b paralel başlar. Bu, senin M2 (fine-zoom) ve M3 (retrieval)
> ayrımınla birebir örtüşüyor.

### Kaba efor, donanım ve riskler

Sıralama risk azaltma içindir. Efor kabadır: S = günler, M = 1–2 hafta, L =
haftalar–aylar (araştırma ucu açık).

| Faz | Kaba efor | Donanım | Bağımlılık |
|---|---|---|---|
| Faz 0 — Mimari konsolidasyon | M | CPU | — (devam ediyor) |
| **Faz 1 — low_rate genelleme** | **L (araştırma, ucu açık)** | GPU (eğitim + ince-zoom) | — (kritik yol) |
| Faz 2 — high_rate karakterizasyon | M | GPU (DINOv3/LightGlue) | — (Faz 1'e paralel) |
| Faz 3 — fusion sağlamlaştırma | M | CPU (replay) | Faz 1 |
| Faz 4 — otopilot egress + kapı | S | CPU | Faz 3 |
| Faz 5 — SITL kapalı-döngü | M | CPU + ArduPlane SITL | Faz 4 |
| Faz 6 — gerçekçi kamera benchmark | M | GPU | Faz 1 (kabul testi) |
| Faz 7 — filtreleme / scoring | M | GPU | Faz 6 |

**Riskler ve B-planı.** En büyük risk Faz 1'dir: veri ve mimari kaldıraçlarına rağmen
retrieval, görülmemiş coğrafyada ~%50–60'a çıkmayabilir (B3/B4/B5 eğitim varyasyonları
UAV-VisLoc içinde zaten tükendi). Çıkmazsa B-planı seçenekleri şunlardır: (1) farklı /
daha güçlü bir backbone ile çapraz-domain fine-tune; (2) operasyonel coğrafyayı daraltıp
"önceden eğitilmiş bölge" görevlerine odaklanmak (P03 sınıfı, kanıtlı sonuç); (3) kapsamı
GPS-yedeği / destek moduna çekip "mutlak-yalnız navigasyon" iddiasını ertelemek. Bu karar,
Faz 6'nın gerçek-görüntü sonuçları geldikten sonra verilmelidir.

---

## 5. Her faz için: amaç, test koşulları ve metrikler

Her tablonun okunuşu: "Bu testi şu koşulda koş; şu metrik şu eşiği geçerse faz
onaylanır." Eşikler kodla doğrulanmıştır (faiss_verify kapıları
[vns/benchmark/flight_compare.py](vns/benchmark/flight_compare.py), metrik tanımları
[docs/METRICS.md](docs/METRICS.md)).

### Faz 0 — Mimari konsolidasyon (kısa, devam eden)

**Amaç.** Runtime'ı, üç protokolü tek kompozisyon kökünden (`NavigationPipeline`)
birleştirecek hâle getirmek; ertelenen 3c low_rate-çıktısı reconciliation'ını,
Atlas olay şemasını bozmadan tamamlamak. Bu, "fikir oturmamış" endişesini kapatır ve
modül karşılaştırmasını gerçek kılar.

**Test koşulları.**
- Tüm süit: `.venv/bin/python -m pytest -q` (testpaths pyproject'te sabit; 527 test toplanır).
- Golden olay-akışı oracle'ı (freeze) bozulmadan: `vns-run-benchmark --suite golden`.
- Atlas DataTest/test-flight sayfası gerçek (headless) tarayıcıda render+stream doğrulanır — curl 200 yetmez.
- Modül-takas dumanı: `build_low_rate_relocalizer('dinov3_vlad', ...)` ile algoritma değiştirmek kod değişikliği gerektirmemeli.

| Metrik | Geçme eşiği |
|---|---|
| Birim/entegrasyon süiti | Yeni başarısızlık yok; taban 525 passed / 1 skipped / 1 xfailed. |
| Olay şeması | Anahtar silme veya uyumsuz tip değişimi yok; sadece additive opsiyonel alan. |
| Golden olay oracle'ı | Aday sayısı, tahmin, `matcher_debug`, status, `error_m`, overlay alanları onaysız değişmez. |
| Atlas akışı | Sayfa gerçek tarayıcıda yükleniyor ve canlı kare akışı görünüyor. |

**Çıkış kararı.** Olay sözleşmesi donduğunda ve takas dumanı yeşil olduğunda ilerle.

### Faz 1 — low_rate genelleme (KRİTİK YOL)

**Amaç.** Görülmemiş coğrafyada retrieval top-1'ini ~%30'dan ~%50–60'a çıkarmak. İki alt
kulvar vardır (codex'in M2/M3 ayrımıyla örtüşür). **Faz 1a — mimari kaldıraç:** ince-zoom
LightGlue verify kapısı (zaten kurulu, varsayılan KAPALI, 13 birim test, GPU doğrulaması
bekliyor; bkz. [docs/MODULE_STATUS.md](docs/MODULE_STATUS.md) "Fine-zoom" bölümü) — ucuz,
önce koşulur. **Faz 1b — veri kaldıracı:** part-dengeli örnekleyici + tarih-uyumsuz eğitim
çiftleri + AerialVL eklenmesi — araştırma, paralel başlar. Bu fazda ayrıca sentetik render
kayması (Eksiklik H) düzeltilir.

**Test koşulları.** Burada z16 bilinçli seçilir (ince GSD, ince-zoom A/B için); §7'deki
hızlı-başlangıç komutlarının varsayılanı z15'tir, ikisi farklıdır.
- DataTest replay, görülmemiş partlar **P01 (`--seq 01`)** ve **P09 (`--seq 09`)**; eğitilmiş part **P03 (`--seq 03`)** regresyon kontrolü olarak korunur.
  ```bash
  # Retrieval/verify yolu — taban (kaba verify) vs tedavi (ince-zoom), tek knob çevir:
  python -m vns.datatest --dataset uav_visloc --root data/datasets/uav_visloc/extracted \
    --seq 01 --zoom 16 --matcher faiss --no-gate --lightglue-verify -v
  python -m vns.datatest --dataset uav_visloc --root data/datasets/uav_visloc/extracted \
    --seq 09 --zoom 16 --matcher faiss --no-gate --lightglue-verify --verify-fine-zoom -v
  ```
  ```python
  # Füzyon yolu (held=1.0 patolojisinin ölçüldüğü yer) — aynı tek-knob çevirme:
  from vns.datatest.config import DataTestConfig
  from vns.datatest.runner import run_datatest_pipeline
  cfg = DataTestConfig(
      dataset="uav_visloc", dataset_root="data/datasets/uav_visloc/extracted",
      sequence_id="09", zoom=16, matcher="faiss",
      lightglue_verify=True, verify_fine_zoom=True,   # taban koşusu için False
  )
  res = run_datatest_pipeline(cfg, mode="fusion")
  print(res.held_rate, res.cep50_m, res.cep90_m)
  ```
- Hakem referee: `dataset_ortho` (algoritma hakemi, tam-çözünürlük ortho diskte) + `atlas_esri` (gerçek-harita hakemi; ince-zoom için önce daha ince karoların indirilmesi gerekir).
- **Ters-kat (reverse-fold) ablasyonu** (codex'in M3'ünden): `train=P01+P09, test=P03+P04` ile de eğit ve ölç. Ters yönde de görülmemiş düşükse sorun **modelin genelleme zayıflığı**; yalnızca tek yönde düşükse sorun **split / bölge yanlılığı**. Bu, "veri mi model mi?" sorusunu ayırır.

| Metrik | Geçme eşiği (görülmemiş part) |
|---|---|
| **top-1 recall** | **≥ %50–60** (birincil kapı; şu an ~%27–34) |
| top-5 recall | yükseliş eğilimi, raporlanır |
| **top-k liste-içi** (in-list) | Doğru karonun top-k içinde olma oranı; **rapor et** — B3'te P01 ~%82, P09 ~%70 (top-1 ~%30 iken). Yüksek liste-içi + düşük top-1, doğrulanmış reranker kaldıracının işe yarayacağının kanıtıdır. |
| **top-k coğrafi recall ≤500 m** | top-k adaylardan en az birinin gerçek konuma ≤500 m olma oranı; hedef ≥ %90. |
| `false_lock_rate` | **< %5** (evaluated_frames üzerinden; eşik 200 m) |
| `cep50_m` | **< 500 m** |
| `held_rate` | < 0,5 — karelerin yarısından fazlasını reddeden modül navigasyona süreklilik veremez; %73–100 gözlemlenen patolojik rejimdir. |
| P03 regresyon koruması | CEP50 ≤ 300 m (284 m taban + güven bandı) VE false-lock ≤ %2 (bozulmamalı) |
| ince-zoom verify A/B kazancı | `held` 1,0'ın altına düşer VE görülmemişte FL düşerken CEP korunur |

**Çıkış kararı (iki kademeli — codex'in önerisi).** *Aday terfi:* en az bir görülmemiş
partta top-1 ≥ %50 ve `false_lock_rate < %5` ve `cep50_m < 500 m`. *Genel low_rate
imzası:* aynı eşikler **P01 VE P09'da birlikte** sağlanmalı; aksi halde P01'i çözüp
P09'da çöken bir model yanlışlıkla "genel genelleme" diye okunur.

> #codex: "En az bir görülmemiş part" aday terfi için yeterli olabilir, ama genel
> modül imzası için bence P01 ve P09 birlikte geçmeli. Aksi halde P01'i çözen ama
> P09'da hâlâ çöken bir model global generalization diye yanlış okunur. Ben bunu
> iki kapı olarak ayırırdım: tek unseen part geçerse "candidate promotion", P01+P09
> birlikte geçerse "general low_rate sign-off".

> #claude: Kabul, çıkış kararını iki kademeye böldüm (aday terfi = tek unseen part;
> genel imza = P01+P09 birlikte). Bu ayrımı yukarıdaki çıkış metnine işledim.

### Faz 2 — high_rate karakterizasyonu (Faz 1'e paralel)

**Amaç.** Göreli izleyiciyi bağımsız bir modül olarak ölçmek: ne kadar, ne kadar iyi
coast edebiliyor? Düşük-hızlı düzeltme kapatılır; izleyici saf dead-reckoning modunda
sürülür (`-heading` ile, 90° en-kötü ekseni dahil — köşegen değil).

**Test koşulları.**
- DataTest `mode="high_rate"` (tek başlangıç fix'inden saf kare-kare; `low_rate_every_n` çok büyük).
- Rota-seviyesi replay testleri: [tests/test_high_rate_route_replay.py](tests/test_high_rate_route_replay.py), konvansiyon regresyonu [tests/test_high_rate_runtime_convention.py](tests/test_high_rate_runtime_convention.py).
- Backbone yoksa testler nazikçe `skip` eder (DINOv3/LightGlue indirilmemişse).

| Metrik | Geçme eşiği |
|---|---|
| **Sürüklenme oranı** | Karakterize edilir (metre / coast-saniyesi VE metre / kat-edilen-metre); somut hedef: 5 sn coast'ta drift fraksiyonu ≤ %15 (stretch ≤ %10). |
| **FPS / kare gecikmesi** | Otopilot çıkış-hızını karşılar (sert gereksinim); ortalama güncelleme gecikmesi ≤ 20 ms (online hedef) ya da açıkça "offline-only" belgelenir. |
| Güncelleme/kabul oranı | Kontrollü rotada ≥ %90. |
| İzleme-kaybı oranı | % kare cinsinden raporlanır; düşük-doku karelerde nazikçe bozulur (kontrollü ≤ %10). |
| Eksen korelasyonu | Kuzey/doğu Δ tahmini gerçek hareketle pozitif ve kararlı korele (işaret/eksen sağlığı). |
| Maksimum coast süresi | "X m hata içinde N saniye coast" olarak rapor edilir; scheduler bu bütçeyi kullanır. |
| İşaret/konvansiyon | `test_high_rate_runtime_convention` yeşil (kuzey-ekseni bug regresyonu yok). |

**Çıkış kararı.** Drift/FPS/kayıp sayıları ölçülüp belgelendiğinde ve "N saniye / X m
coast" bütçesi netleştiğinde high_rate "karakterize edildi" olarak imzalanır.

### Faz 3 — fusion sağlamlaştırma

**Amaç.** Faz 1 sonrası iyileşmiş low_rate ile fusion'ı uçtan-uca doğrulamak;
reacquisition'ı (K ardışık ret sonrası ilk marj-geçen fix'i kabul) ve belirsizlik
kalibrasyonunu açmak. Kapılama knob'ları `FusionConfig` üzerinde:
`fix_min_margin`, `fix_uncertainty_m`, `fix_reacquire_after`
([vns/runtime/run_config.py](vns/runtime/run_config.py)).

**Test koşulları.**
- Tam boru hattı, fusion modu (high_rate predict + low_rate correct, matcher 5 karede).
- Kapı testleri [tests/test_fix_gating.py](tests/test_fix_gating.py), pipeline döngüsü [tests/test_navigation_pipeline.py](tests/test_navigation_pipeline.py), belirsizlik [tests/test_uncertainty_calibration.py](tests/test_uncertainty_calibration.py).

| Metrik | Geçme eşiği |
|---|---|
| Uçtan-uca füzyon `cep50_m` / `cep90_m` | Eğitilmiş: 284 m / 521 m taban korunur (regresyon bandı ≤ 300 m, Faz 1 ile aynı); görülmemiş: Faz 1 ile birlikte iyileşir. |
| **Yanlış-düzeltme reddi** | Kötü low_rate fix'leri innovation kapısında elenir (false_lock_rate düşer). |
| **Belirsizlik kalibrasyonu** | Somut kapılar (codex): kontrollü benchmark'ta `mean_z2` (NEES) 1,5–2,5; coverage@90 ≈ %90 ±10pp; `Spearman(σ, error)` > 0,3. Gerçek/DataTest tarafında önce "dataset-koşullu" raporlanır. |
| finite pozitif σ | Kabul edilen low_rate fix'lerinin %100'ünde sonlu pozitif belirsizlik üretilir. |
| `jump95` | Ardışık füzyon tahminleri arası 95. yüzdelik sıçrama < 1 km (entegre füzyon imza kapısı). |
| Kayıp sonrası toparlanma | İzleme kaybından sonra N kare içinde yeniden kilitlenir. |
| Reacquisition etkisi | P09 kilitlenmesi kırılır (reacquisition prototipinde 1792 m → 1000 m ölçüldü, f1d/F_SERIES); Faz 3 bunu kalibre belirsizlikle üretime alır, held patlaması olmadan. |

**Çıkış kararı.** Görülmemiş partta CEP hedefleri tutar, belirsizlik kalibre ve
reacquisition held'i patlatmadan çalışırsa fusion genel modül olarak imzaya aday olur.

> #codex: NEES/χ² hedefi doğru yön, ama mevcut rapor/benchmark yüzeyleriyle daha
> ölçülebilir ilk kapı `mean_z2`, coverage@90 ve `Spearman(sigma,error)` olmalı.
> Benim önerim: kontrollü benchmark'ta `mean_z2` 1.5-2.5, coverage@90 yaklaşık
> 90%±10pp, Spearman > 0.3; real/DataTest tarafında ise önce "dataset-conditional"
> olarak raporlanmalı.

> #claude: Kabul. Soyut "NEES içinde" ifadesini bu üç ölçülebilir kapıyla değiştirdim
> (mean_z2 1,5–2,5, coverage@90 ≈ %90±10pp, Spearman>0,3) ve `jump95 < 1 km`'i füzyon
> imza kapısı olarak ekledim. Gerçek/DataTest tarafında dataset-koşullu raporlama notunu
> da koydum.

### Faz 4 — Otopilot egress + konum-kalite kapısı

**Amaç.** Füzyon durumunu `GPS_INPUT`'a paketleyip yollarken, uncertainty/false-lock
riski eşiğinin üstündeki fix'leri **göndermeyen** bir kalite kapısı eklemek. "held"in
otopilota 3D fix gibi gitmesini önlemek.

**Test koşulları.**
- Mesaj kurucu testi [tests/test_mavlink_messages.py](tests/test_mavlink_messages.py), adapter testi [tests/test_mavlink_adapter.py](tests/test_mavlink_adapter.py) (mock bağlantı, gerçek I/O yok).
- Bağlı SITL hedefine tek-paket gönderme (Faz 5'in alt-kümesi).

| Metrik | Geçme eşiği |
|---|---|
| `GPS_INPUT` mesaj doğruluğu | Alanlar/ölçek/frame doğru; pymavlink ile decode edilir (lat/lon e7, fix_type==3, yaw centidegree). |
| Enjeksiyon hızı | Otopilot EKF'inin beklediği hıza uyar. |
| **Konum-kalite kapısı** | uncertainty > eşik (veya status held/coast) olan fix gönderilmez (birim test + canlı). |
| status→fix_type politikası | `accepted/corrected` → kullanılabilir fix; `held` / `rejected_outlier` / `coast_predicted` / yüksek-σ → no-fix veya no-send (her eşleme birim-testli). Bugün `status_to_fix_type`'ın `held`i 3D fix sayması düzeltilir (codex'in M8 güvenlik bulgusu). |
| `horiz_accuracy` | Sabit değer değil; Faz 3'ün kalibre belirsizliğinden (σ) türetilir. |
| Güvenli-varsayılan | Bağlantısızken sessiz no-op; düşük-güven rejiminde enjeksiyon yok. |

**Çıkış kararı.** Kalite kapısı kötü/held fix'leri ispatlanabilir biçimde bloklarsa
egress "gerçek enjeksiyona hazır kapı" olarak imzalanır.

### Faz 5 — SITL kapalı-döngü (GPS-denied)

**Amaç.** ArduPlane SITL'i bir waypoint rotasında uçururken GPS'i reddedip yalnızca
VNS `GPS_INPUT` enjekte etmek ve döngüyü kapatmak.

**Test koşulları.**
- SITL binary `/home/gz/ardupilot/build/sitl/bin/arduplane` + pymavlink varsa koşar, yoksa nazikçe `skip` ([tests/test_sitl_integration.py](tests/test_sitl_integration.py)).
- Yeni: tam kapalı-döngü kabul testi (bugün xfail olan EK3 kaynak-değişimi senaryosunu kararlı hâle getir).

| Metrik | Geçme eşiği |
|---|---|
| Konum-tutma hatası (VNS-only) | Uçak rotayı tanımlı koridor içinde takip eder, sapma yok. |
| EKF kabulü (innovation) | Enjekte edilen GPS_INPUT EKF kapısından geçer (χ² içinde). |
| Tam-rota kararlılığı | Rota boyunca diverjans yok. |
| Kararlı dry-run süresi | Donanım düşünülmeden önce ≥ 5 dk kararlı SITL koşusu (codex'in M8 eşiği). |
| Otopilot log sağlığı | SITL loglarında tekrarlayan GPS sıçraması / mod kararsızlığı yok. |
| Tekrarlanabilirlik | Test deterministik koşar ve süitin parçası olur. |

**Çıkış kararı.** SITL, VNS enjeksiyonuyla rotayı GPS olmadan kapatabilirse uçtan-uca
SITL milestone'u imzalanır.

### Faz 6 — Gerçekçi kamera tam benchmark (Faz 1'in kabul testi)

**Amaç.** Gerçek dron fotoğrafını (UAV-VisLoc karesi) **ayrı** bir uydu ortosuna
(Atlas'la indirilmiş, güncel olmayan açık-kaynak; aynı-mozaik kırpması DEĞİL) karşı
konumlamak. Bozulma kademeleri eklenir.

**Test koşulları.**
- DataTest, `reference_source` farklı kaynaktan (atlas_esri); kamera = dron fotoğrafı, harita = ayrı ortho.
- Bozulma tier'ları: blur, noise, JPEG, parlaklık/kontrast, heading/ölçek uyumsuzluğu (her biri ayrı koşu).
- **Yeni / ayrı benchmark artifact'i** üretilir; mevcut `faiss_verify` sonucu (`camera_realism = synthetic_same_mosaic`) KULLANILMAZ — o yalnızca kontrollü-hat regresyonudur. Yeni artifact'in `camera_realism` etiketi gerçek "dron foto → ayrı referans" koşulunu göstermeli.

| Metrik | Geçme eşiği |
|---|---|
| Gerçek-görüntü top-1 / CEP50 / false_lock | Faz 1 hedefleri gerçek-domain'de tutar (asıl ispat). |
| `camera_realism` | Gerçek domain-boşluğu test edilir (aynı-mozaik değil). |
| Bozulma altında düşüş | Her kademede metrikler izlenir; sessiz çökme yok, nazik bozulma. |
| faiss_verify kapıları | `cep90_m ≤ 50`, `held_rate ≤ 0.5`, `false_lock_rate ≤ raw`, `evaluated_frames > 0` (kontrollü hat). |

**Çıkış kararı.** Gerçek dron↔uydu görüntüsünde Faz 1 hedefleri tutarsa realistic-camera
blok kalkar; tutmuyorsa Faz 1'e geri besleme yapılır (asıl döngü budur).

> #codex: Burada küçük ama kritik bir dil düzeltmesi var: mevcut
> `data/benchmarks/faiss_verify/result.json` metadata'sı `camera_realism =
> "synthetic_same_mosaic"`, yani bugünkü `faiss_verify` sonucu cross-domain ispatı
> değil, kontrollü pipeline ispatı. Faz 6 için yeni/ayrı benchmark artifact'i
> üretmeli ve `camera_realism` etiketi gerçekten real drone -> separate reference
> koşulunu göstermeli.

> #claude: Tamamen haklısın; bu, dokümanımdaki en kritik düzeltme. Faz 6 artık mevcut
> `faiss_verify` artifact'ini KULLANMAZ (o `synthetic_same_mosaic`); ayrı bir benchmark
> artifact'i üretip `camera_realism`'i gerçek "dron foto → ayrı referans" olarak
> işaretler. §7'deki `faiss_verify` komutu yalnızca kontrollü-hat regresyonudur, Faz 6
> kabul testi değildir — test koşulu bunu netleştirecek şekilde güncellendi.

### Faz 7 — Filtreleme / validation / scoring alt-modülleri

**Amaç.** Gerçek-görüntü testinde ortaya çıkan başarısızlık modlarına göre güven-skoru,
ek geometrik validation ve outlier-filtreleme alt-modülleri eklemek; her birini
ablasyonla ölçmek.

**Test koşulları.** Her alt-modül için A/B ablasyonu (modül AÇIK vs KAPALI), aynı
görülmemiş partlar ve gerçek-görüntü kümesi üzerinde.

| Metrik | Geçme eşiği |
|---|---|
| Skor-kalite korelasyonu | Yüksek-skor fix'ler düşük hata ile korele (ayırt edici güç). |
| Filtreleme kazancı | Her alt-modülün ablasyonu: false-lock düşüşü vs held maliyeti net pozitif. |
| Operasyonel öneri | Eğitilmiş-bölge görevlerinde marj kapısı AÇIK (`fix_min_margin=0.05`) — P03'te kanıtlı kazanç. |

**Çıkış kararı.** Alt-modüller, görülmemiş/gerçek görüntüde false-lock'u held'i
patlatmadan düşürürse imzalanır.

---

## 6. Metrik sözlüğü (yeni okuyucu için)

Neredeyse her şey tek bir kare-başı sayıdan türer: **`error_m`** — gerçekte
bulunduğumuz yer ile sistemin tahmin ettiği yer arasındaki büyük-çember mesafesi
(haversine, [vns/core/geo.py](vns/core/geo.py)). Küçük daha iyidir.

| Metrik | Anlamı |
|---|---|
| `error_m` | Bir karedeki tahmin hatası, metre. Diğer her şey bunun özetidir. |
| **top-1 recall** | Doğru karonun retrieval'da 1. sırada gelme yüzdesi. Faz 1'in birincil sayısı. |
| `cep50_m` / `cep90_m` | Hataların medyanı / %90'ı (CEP = Circular Error Probable). %90'ı bu yarıçapın içinde. |
| `false_lock_rate` | "Kendinden emin ama yanlış" karelerin oranı (kabul edilip `error_m` > eşik, varsayılan 200 m). **Anahtar emniyet sayısı.** evaluated_frames üzerinden. |
| `held_rate` | Modülün cevap vermeyi reddettiği karelerin oranı. Emin değilken susmak iyidir; ama 1,0'a yakın held "her şeyi reddetti" demektir. |
| `evaluated_frames` | `total_events − skipped`. Tüm oranların paydası. |
| `coast` | Düzeltme gelmeden high_rate'in son fix'ten ölü-hesapla devam etmesi (low_rate susarken süreklilik). |
| ölü-hesap (dead-reckoning) | Hız + heading integralinden konum tahmini; mutlak referans yok, zamanla sürüklenir. |
| ortofoto (ortho) | Geometrik düzeltilmiş, ölçekli (her piksel sabit yer mesafesi) uydu görüntüsü. |
| marj kapısı (margin gate) | En iyi aday ile ikincinin skoru arasındaki fark eşiği; knob `fix_min_margin`. |
| innovation kapısı | Ölçüm ile tahmin farkını χ² ile sınayıp aykırı (kötü) fix'i reddetme. |
| reacquisition | K ardışık ret sonrası ilk marj-geçen fix'i kabul edip kilitlenmeyi kırma mekanizması. |
| GSD | Ground Sample Distance — bir pikselin yerde karşıladığı mesafe (m/px); zoom seviyesini belirler. |

Önemli: raw ile verify aynı karelerde puanlanmaz, bu yüzden `mean_error_m` ile değil,
**`false_lock_rate`** ile karşılaştırılır (ikisi de evaluated_frames paydasını paylaşır).
Hata özetleri [vns/evaluation/metrics.py](vns/evaluation/metrics.py)::`summarize_errors`,
oran metrikleri [vns/benchmark/flight_compare.py](vns/benchmark/flight_compare.py)::`flight_metrics`
içinde hesaplanır. Tam tanımlar: [docs/METRICS.md](docs/METRICS.md).

---

## 7. Nasıl koşulur — komut referansı

Tüm komutlar repo kökünden, proje venv'iyle çalışır.

```bash
# Tüm test süiti (repo kökünden; 527 test toplanır; testpaths = tests/ + Atlas/tests/):
.venv/bin/python -m pytest -q
# Hızlı döngü (sadece birim) / ağır olanları hariç tut:
.venv/bin/python -m pytest -m unit -q
.venv/bin/python -m pytest -m 'not slow and not gpu' -q
# Sadece toplama (sayıyı teyit, ~2 sn, model yüklemez):
.venv/bin/python -m pytest --collect-only -q

# Kontrollü benchmark (golden = sentetik regresyon; mevcut faiss_verify = synthetic_same_mosaic kontrollü doğrulama):
vns-run-benchmark --suite golden
vns-run-benchmark --suite faiss_verify
vns-run-benchmark --suite faiss_verify --route-file data/benchmarks/faiss_verify/routes/sweep-1.json
```

> #codex: "faiss_verify = çapraz-domain" demek şu an yanıltıcı olurdu; mevcut artifact
> same-mosaic kontrollü benchmark. Çapraz-domain/realistic-camera koşusu Faz 6'nın
> üretmesi gereken yeni hakem yüzeyidir.

> #claude: Düzelttim — §7'de "faiss_verify = çapraz-domain" ifadesi kaldırıldı; mevcut
> artifact'in `synthetic_same_mosaic` (kontrollü) olduğu, çapraz-domain koşusunun Faz 6'da
> ayrı bir artifact olarak üretileceği netleştirildi.

```bash
# Gerçek veri replay (DataTest CLI; varsayılan kök ÖRNEK settir, tam set ayrıca):
python -m vns.datatest --dataset uav_visloc --root data/datasets/uav_visloc/extracted --seq 02 --zoom 15
python -m vns.datatest ... --lightglue-verify --verify-fine-zoom   # ince-zoom verify A/B

# DataTest otomasyon yüzeyi ve Atlas hata-ayıklama kokpiti:
vns-run-datatest-check --help
vns-atlas-viewer    # tarayıcıda /datatest sekmesini aç
```

**Önemli yol ve varsayılan notları (yeni okuyucu için).**
- Benchmark paketi `vns/benchmark/` (tekil). Rota dosyaları yalnızca `sivri1.json` + `sweep-1..10.json` ([data/benchmarks/faiss_verify/routes/](data/benchmarks/faiss_verify/routes/)); eski notlardaki `test-1/2/3` artık yok.
- faiss_verify geçer kapıları (kodda zorlanır): `cep90_m ≤ 50`, `held_rate ≤ 0.5`, `false_lock_rate ≤ raw.false_lock_rate`, `evaluated_frames > 0`. Her rota raw + verify iki kez uçar; yalnızca verify puanlanır.
- Gerçek veri setleri: tam UAV-VisLoc 01–11 → `data/datasets/uav_visloc/extracted/<NN>/` (her biri `drone/` + `satelliteNN.tif` ortho + `NN.csv` GT); AerialVL VAL → `data/datasets/aerial_vl/VAL_unzipped/`. `DataTestConfig()` varsayılanı ise ÖRNEK kök (`uav_visloc_sample`).
- DataTest varsayılanları: zoom=15 (matcher tatlı noktası ~4 m/px), backbone `dinov3_vitl16_sat493m`+VLAD, matcher `faiss`, `lightglue_verify=False`, `verify_fine_zoom=False`.
- **`use_gate` tuzağı (codex'in tespiti):** giriş noktaları farklı varsayılan kullanır — `DataTestConfig.use_gate` **dataclass'ta False**, ama `python -m vns.datatest` CLI'ı `--no-gate` verilmedikçe **True** (uzaysal kapı motion prior'sız saptığı için Faz 1 komutlarında hep `--no-gate` kullanıyoruz); `vns-run-datatest-check` otomasyonu ise `--use-gate` opt-in'dir. Bu üç politika normalize edilmeli ya da en azından belgelenmeli.
- 284 m sonucunu üreten model B3-FT (`weights_e13_0.9194.pth`, Game4Loc ViT-B 768-d, UAV-VisLoc 03+04 fine-tune); protokol z16 `dataset_ortho`, stride-1 tam dizi, fusion modu. **NOT:** imzalanan sayılar z16 protokolüyle üretildi;
yukarıdaki hızlı-başlangıç komutları varsayılan z15 kullanır ve bu sayıları birebir tekrarlamaz.

---

## 8. Özet — tek bakışta

Sistemin iskeleti, sözleşmeleri, test altyapısı (527 test, 525 yeşil) ve Atlas/DataTest
hata-ayıklama kokpiti kurulu; eğitilmiş coğrafyada gerçek bir prototip sonucu (P03:
258 m / %0,7 false-lock) üretiyor. Tüm projeyi kapatan tek sayı, görülmemiş coğrafyada
retrieval top-1'inin ~%30'dan ~%50–60'a çıkması; bunun altında fusion sistemi taşıyamaz.
Bu yüzden yol haritası, otopilot/SITL cilasından **önce** Faz 1'i (retrieval genellemesi)
kritik yola koyar; Faz 0 ve Faz 2 buna paralel ilerleyebilir; Faz 6 ise Faz 1'in gerçek
görüntüdeki kabul testidir. Her faz, yukarıdaki tablolardaki metrik eşiklerini geçtiğinde
imzalanır.

---

## 9. Faz ↔ M eşlemesi (codex'in roadmap'i ile)

Bu doküman faz-temelli (Faz 0–7), codex'in [docs/VNS_CURRENT_STATE_ROADMAP.md](docs/VNS_CURRENT_STATE_ROADMAP.md)
dosyası milestone-temelli (M0–M9). İkisi aynı gerçeklere dayanır ve çelişmez; codex'in
sürümü daha ince taneli (özellikle sözleşme-dondurma ve runtime-birleştirmeyi öne alır).
Çapraz-okuma için kaba eşleme:

| Bu doküman | codex M# | Not |
|---|---|---|
| Faz 0 (Mimari konsolidasyon) | M0 (Evidence/Contract Freeze) + M1 (Runtime Low-Rate Unification) | codex bunu iki ayrı milestone'a böler; sözleşme-dondurmayı model işinden önce yapar (daha düşük risk — kabul). |
| Faz 1a (ince-zoom verify) | M2 (Fine-Zoom Verify A/B) | birebir. |
| Faz 1b (veri/model genelleme) | M3 (Retrieval Generalization) | birebir; reverse-fold ve top-k metrikleri buradan alındı. |
| Faz 3 (fusion sağlamlaştırma) | M4 (Calibrated Uncertainty) | mean_z2/coverage/Spearman/jump95 kapıları buradan alındı. |
| Faz 2 (high_rate karakterizasyon) | M5 (High-Rate Standalone) | drift fraksiyonu / latency hedefleri buradan alındı. |
| — (örtük: Faz 3 sonu) | M6 (Integrated Offline Sign-Off) | codex'te ayrı milestone; bende Faz 3 çıkış kararına gömülü. |
| Faz 0 (Atlas doğrulaması) | M7 (Atlas/Operator Sign-Off) | codex Atlas doğrulamasını ayrı milestone yapar; bende Faz 0 test koşulu. |
| Faz 4 + Faz 5 (egress + SITL) | M8 (Safe SITL & Autopilot Egress) | status→fix_type politikası + SITL ≥5dk buradan alındı. |
| Faz 6 (gerçekçi kamera) | M9 (Field Readiness, external truth) | codex RTK/harici gerçeklik ve passive-first vurgusu ekler. |
| Faz 7 (filtreleme/scoring) | — | bende ayrı; codex'te M9 sonrası operasyonel iyileştirmeye gömülü. |

**Tek fark vurgusu:** codex sözleşme-dondurma (M0) ve runtime-birleştirmeyi (M1) en başa
koyar; ben retrieval genellemesini (Faz 1) kritik yola koyup mimari konsolidasyonu (Faz 0)
ona paralel yürütürüm. İkisi de geçerli; ortak nokta, model işinin Atlas olay şemasını
kırmaması gerektiğidir. Önerilen uzlaşı: Faz 0/M0-M1'in *sözleşme-dondurma* parçası model
işinden önce yapılır, *runtime-birleştirme* parçası ise Faz 1 ile paralel ilerler.
