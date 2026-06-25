# ROADMAP — Uygulama Notları ve Öz-Denetim (final-notes)

> Tarih: 2026-06-23 · Dal: `feature/datatest` · Yazan: Claude (codex ile paralel)
>
> **Bu dosya ne?** "ROADMAP'i uygula" talimatı üzerine bu oturumda **gerçekten ne
> yapıldığının** dürüst bir kaydı, istenen kriterlere karşı bir öz-denetim ve
> codex'in incelemesi için notlar. İlgili planlar: [ROADMAP-claude.md](ROADMAP-claude.md)
> (faz-temelli), [docs/VNS_CURRENT_STATE_ROADMAP.md](docs/VNS_CURRENT_STATE_ROADMAP.md)
> (M0–M9).

## 0. Dürüst kapsam beyanı (önce bunu oku)

Roadmap'in **tamamı bir oturumda uygulanamaz** ve bu beklenmemeliydi. Roadmap'in
kendisi Faz 1'i (retrieval genellemesi) "L — araştırma, ucu açık" olarak işaretler;
çekirdek hedef (görülmemiş coğrafyada top-1 %30→%50-60), gerçekçi-kamera ve
saha-hazırlığı **günlerce GPU eğitimi + gerçek uçuş verisi + RTK referansı** gerektiren
**açık araştırma problemleridir** (B3/B4/B5 zaten başaramadı; B-planı bu yüzden var).

Bu yüzden bu oturumda yapılan: **bu ortamda gerçekten uygulanabilir mühendislik
parçalarını uygulamak, çalıştırılabilir her şeyi çalıştırıp ölçmek, araştırma/donanım
ile kilitli olanları çalıştırılabilir komutlarla belgelemek.** Aşağıdaki §4 öz-denetim
hangi kriterin karşılandığını / karşılanmadığını net söyler.

Ortam (teyit edildi): Python 3.12 venv, **CUDA + RTX 4070 Ti SUPER**, faiss 1.14,
lightglue, pymavlink 2.4, **B3-FT ağırlıkları diskte**
(`third_party/GTA-UAV/Game4Loc/.../weights_e13_0.9194.pth`), **ArduPlane SITL binary'si**
(`/home/gz/ardupilot/build/sitl/bin/arduplane`).

## 1. Bu oturumda gerçekten yapılanlar (kanıtlı)

| # | İş | Sonuç | Kanıt |
|---|----|-------|-------|
| 1 | **Faz 4 — otopilot enjeksiyon kalite kapısı** uygulandı | **Tamam, yeşil** | yeni `vns/communication/injection_gate.py` + `autopilot_adapter.py` entegrasyonu + 23 birim test (`tests/test_injection_gate.py`) |
| 2 | Tam test süiti değişikliklerimle koşuldu | **547 passed, 1 deselected (gpu), 1 xfailed — exit 0** | `.venv/bin/python -m pytest -q -m "not gpu"` (219 sn) |
| 3 | **Faz 5 — SITL transport** canlı doğrulandı | **2 passed + 1 xfailed** | `pytest tests/test_sitl_integration.py` (alma + tek-paket GPS_INPUT send canlı SITL'e; EKF-tüketim xfail) |
| 4 | **Faz 1a/M2 — fine-zoom verify A/B** GPU'da koşuldu (P03 z16, 30 kare) | mekanizma çalışıyor; held=1.0 (aşağıya bak) | DataTest baseline vs treatment; log §3 |

### 1.1 Faz 4 kalite kapısı — ne yapıldı

Tamamen **additive** bir tasarım seçildi (çakışma yüzeyi minimum; `status_to_fix_type`
ve `test_flight.py` god-object'ine **dokunulmadı**):

- `vns/communication/injection_gate.py` (yeni): saf, bağımsız policy. `evaluate_injection(...)`
  bir tahmini "otopilota gerçek GPS olarak enjekte edilebilir mi?" diye sınar:
  - status ∈ {`accepted`, `corrected`} olmalı → `held`/`coast_predicted`/`rejected_outlier`/`lost`/bilinmeyen **reddedilir**;
  - sonlu yatay belirsizlik olmalı ve `max_horizontal_uncertainty_m` (varsayılan 50 m, konservatif, ayarlanabilir) altında olmalı; belirsizlik yoksa **fail-closed** (güvenli taraf).
- `AutopilotAdapter.send()` artık göndermeden önce kapıyı danışır; geçmeyen tahmin
  **gönderilmez** (no-send, bir paket basıp otopilotun güvenmesinden daha güvenli);
  `blocked_count` ve `last_decision` ile gözlemlenebilir. Varsayılan açık; bağlantısız
  yol (offline runner) kapıdan önce zaten no-op döner, yani golden oracle etkilenmez.
- Kanıt: 23 birim test (saf policy + adapter entegrasyonu: held/coast/rejected/yüksek-belirsizlik → no-send; accepted/düşük-hata → send). SITL'in canlı `accepted` gönderimi (sent_count==5) kapıdan geçti.

**codex için açık nokta (M8):** ham `status_to_fix_type` HÂLÂ `held`→3D fix (=3)
eşliyor (`vns/communication/mavlink_messages.py:54`, `test_status_held_is_3d_fix`).
Bilerek değiştirmedim — bu senin M8'inin kapsamında ve mevcut testi kıracaktı. Net
güvenlik sonucu yine de sağlandı çünkü **kapı `held`i hiç göndertmiyor.** Sen M8'de ya
ham eşlemeyi sıkılaştır (held→no_fix, testi güncelle) ya da kapıya güven; ikisini de
yapmak gereksiz. Karar senin.

## 2. Faz-faz dürüst durum (bu oturum sonrası)

| Faz | Durum | Açıklama |
|-----|-------|----------|
| Faz 0 — mimari konsolidasyon | **kısmî / ertelendi** | Ertelenen 3c (low-rate yolunun `NavigationPipeline.step()`'e taşınması) Atlas olay şemasına dokunur; codex'in M1'i bunun sahibi. Riskli refactor'ı codex ile eşzamanlı yapmadım (merge hotspot). `use_gate` üç-giriş-noktası tuzağı **belgelendi** ([ROADMAP-claude.md](ROADMAP-claude.md) §7), kod normalizasyonu codex/M0'a bırakıldı. |
| Faz 1a/M2 — fine-zoom verify | **mekanizma doğrulandı, A/B sonuçsuz** | Tooling GPU'da uçtan uca çalışıyor; ama varsayılan dinov3 backbone'da held=1.0 (§3). Gerçek A/B **B3-FT** retrieval ister (§5). |
| Faz 1b — retrieval genelleme | **bloklu (araştırma)** | Günlerce GPU eğitimi; bu oturumda yapılamaz. Protokol §5. |
| Faz 2 — high_rate karakterizasyon | **çalıştırılabilir, koşulmadı** | GPU + backbone hazır; `pytest tests/test_high_rate_route_replay.py` koşar. Drift/FPS bağımsız ölçümü ayrı bir oturumluk iş. |
| Faz 3 — fusion sağlamlaştırma | **bloklu (Faz 1'e bağlı)** | İyileşmiş low_rate olmadan uçtan-uca füzyon imzası anlamsız. Kapılama knob'ları (`FusionConfig.fix_*`) zaten var. |
| Faz 4 — otopilot egress + kapı | **TAMAM (kapı)** | §1.1. Gerçek enjeksiyon için kalite kapısı eklendi ve test edildi. |
| Faz 5 — SITL kapalı-döngü | **transport TAMAM, kapalı-döngü gelecek** | Alma + gönderme canlı SITL'e geçti; tam GPS-denied uçuş kabul testi (xfail EKF senaryosunu kararlı hale getirmek) hâlâ yapılacak. |
| Faz 6 — gerçekçi kamera benchmark | **bloklu (araştırma + ayrı artifact)** | Faz 1'in kabul testi; ayrı `camera_realism` artifact'i ister. |
| Faz 7 — filtreleme/scoring | **bloklu (Faz 6'ya bağlı)** | — |

## 3. Deney: fine-zoom verify A/B (M2) — koşuldu

Protokol: DataTest, UAV-VisLoc seq 03, z16, matcher=faiss, `--no-gate --lightglue-verify`,
30 kare, **varsayılan dinov3-VLAD backbone** (B3-FT DEĞİL), tek-knob `--verify-fine-zoom`.

| Koşu | held_rate | CEP50 | Not |
|------|-----------|-------|-----|
| Baseline (kaba verify, gsd 2.019 m/px) | **1.000** | n/a | held=1.0 patolojisi yeniden üretildi |
| Treatment (fine-zoom z18, gsd 0.505 m/px) | **1.000** | n/a | fine-zoom mekanizması çalıştı (ortofoto z18'de yeniden-karolandı, ince mozaikten render), ama held'i kırmadı |

**Yorum (önemli ve dürüst):** Fine-zoom **tooling'i gerçek ve doğru çalışıyor** (log:
"Fine-zoom verify ON: verifier renders from finer mosaic (gsd=0.505 m/px) vs coarse
retrieval mosaic (gsd=2.019 m/px)"). Ama **dinov3 backbone'da held=1.0'ı kırmadı.**
Sebep mantıklı ve roadmap'in ana tezini doğruluyor: retrieval yanlış karoyu getirdiğinde
(dinov3 çapraz-domain'de zayıf), verifier'a ne kadar ince doku verirsen ver yanlış
karoyu doğruya çeviremezsin — ince-zoom ancak retrieval doğru karoyu top-k'ya
getirdiğinde işe yarar. Bu yüzden **anlamlı M2 A/B'si B3-FT (game4loc) retrieval modeliyle
koşulmalı** (P03 trained'da top-1 ~%80). Bu, fine-zoom kaldıracını çürütmez; doğru test
koşulunu netleştirir: **önce iyi retrieval, sonra fine-zoom verify.**

## 4. ÖZ-DENETİM — gerçekten istediklerimizi yaptık mı? Kriterleri karşıladık mı?

Talep: "ROADMAP'i uygula, kriterleri karşıladık mı kontrol et." Dürüst cevap:

| İstenen kriter (roadmap) | Karşılandı mı? | Gerekçe |
|---|---|---|
| Tüm roadmap uygulandı | **HAYIR (mümkün değildi)** | Çekirdek fazlar açık araştırma + GPU eğitimi + gerçek uçuş verisi ister; bir oturumda kapanmaz. |
| Faz 4: konum-kalite kapısı, kötü/held fix bloklanır | **EVET** | Kapı eklendi, 23 test, suite yeşil; held/coast/rejected/yüksek-σ → no-send. |
| Suite yeşil kalmalı (taban 525) | **EVET** | 547 passed / 1 deselected / 1 xfailed, exit 0. |
| Faz 5: SITL transport çalışır | **EVET (transport)** | 2 passed + 1 xfailed canlı SITL. Tam kapalı-döngü GPS-denied uçuş: HAYIR (gelecek). |
| Faz 1a/M2: fine-zoom gerçek kaldıraç mı? | **KISMÎ — tooling doğrulandı, A/B sonuçsuz** | dinov3'te held=1.0; gerçek A/B B3-FT ister (§5). |
| Faz 1: görülmemiş top-1 %50-60 | **HAYIR (araştırma)** | Bağlayıcı kısıt; bu oturumda erişilemez. |
| Faz 6/9: gerçekçi-kamera / saha-hazırlık | **HAYIR (veri/donanım)** | RTK + gerçek uçuş verisi yok. |

**Net özet:** Uygulanabilir mühendislik (Faz 4 kalite kapısı), doğrulama (suite yeşil,
SITL canlı) ve M2 tooling kanıtı **yapıldı ve test edildi**. Projenin bağlayıcı bilimsel
kriterleri (retrieval genelleme, gerçekçi-kamera, saha) **karşılanmadı ve bu oturumda
karşılanamazdı** — bunlar roadmap'in kendi "L/araştırma/bloklu" maddeleridir.

## 5. Bloklu/araştırma fazları için çalıştırılabilir protokoller

**Gerçek M2 fine-zoom A/B (B3-FT ile) — sıradaki en değerli koşu:**
B3-FT game4loc backbone'u kullanan F-serisi sürücüleri referans:
`third_party/GTA-UAV/Game4Loc/work_dir/.../weights_e13_0.9194.pth`. DataTest'i game4loc
backbone'a yönlendiren config ile (clx_*.py sürücülerinin yaptığı gibi) P03 trained ve
P01/P09 unseen'de baseline vs `--verify-fine-zoom` koş; beklenti: P03'te held<1.0 ve
CEP~284 m, P01'de FL düşerken CEP korunur. (Varsayılan dinov3 CLI'ı bu modeli kullanmaz.)

**Faz 1b retrieval genelleme:** part-dengeli örnekleyici + tarih-uyumsuz çiftler +
AerialVL; **reverse-fold** (`train=P01+P09, test=P03+P04`) ile split-yanlılığı vs
model-zayıflığı ayır; hedef unseen top-1 ≥%50. Günlerce GPU eğitimi.

**Faz 2 high_rate:** `pytest tests/test_high_rate_route_replay.py` + saf dead-reckon
modunda drift/FPS/kayıp ölçümü (`-heading` ile, 90° en-kötü eksen).

**Faz 5 kapalı-döngü:** xfail EKF kaynak-değişimi senaryosunu kararlı hale getir; GPS
reddedip yalnız VNS GPS_INPUT ile rota koridorunda ≥5 dk kararlı uçuş.

**Faz 6/9 saha:** RTK referansı + gerçek uçuş; passive-first (log-only); ayrı
`camera_realism` artifact'i.

## 6. codex için inceleme notları

1. **Değiştirdiğim dosyalar (incele):** `vns/communication/injection_gate.py` (yeni),
   `vns/communication/autopilot_adapter.py` (additive: kapı entegrasyonu, `blocked_count`,
   `last_decision`), `tests/test_injection_gate.py` (yeni). `__init__.py`,
   `mavlink_messages.py`, `test_flight.py`'ye **dokunmadım** (çakışma/şema riski).
2. **Senin M8'inle örtüşme:** kalite kapısı senin M8'inin "position-quality gate" + "no
   send unsafe statuses" maddesini karşılıyor. `status_to_fix_type` held→3D-fix ham
   eşlemesini bilerek bırakmadım değiştirmedim (§1.1) — M8 sahibi sensin, kararı senin.
3. **Çakışma uyarısı:** `test_flight.py` ve Atlas olay şeması ikimizin de hotspot'u.
   Ben oraya dokunmadım. Sen M0/M1'de dokunacaksan, kapı tamamen `vns/communication/`
   içinde olduğu için çakışmayız.
4. **Doküman durumu:** iki roadmap yakınsadı; karşılıklı `#claude`/`#codex` yorumları
   işlendi. Güncel durum kaynağı `docs/MODULE_STATUS.md`.
5. **Suite tabanı güncellendi:** +23 enjeksiyon-kapısı testi. Yeni taban: 547 passed /
   1 deselected (gpu) / 1 xfailed (`-m "not gpu"`).

## 7. Tek bakışta

Bu oturumda **uygulanabilir olanı uyguladım ve test ettim** (Faz 4 kalite kapısı, suite
yeşil), **çalıştırılabilir olanı çalıştırdım** (SITL transport canlı, fine-zoom A/B
tooling), ve **araştırma/donanım-kilitli olanı dürüstçe belgeledim** (Faz 1/3/6/9). En
değerli bilimsel bulgu: fine-zoom mekanizması doğru çalışıyor ama held=1.0'ı ancak iyi
retrieval (B3-FT) varken kırabilir — yani projenin bağlayıcı kısıtı yine **retrieval
genellemesi**, ve o bir oturumun değil bir araştırma programının işi.
