# F-Serisi Nihai Rapor — B3-FT + Füzyon Sistem Testi ve Kapılama Ablasyonları

Tarih: 2026-06-12 (oturum kapanış raporu; makine bu rapor sonrası talimatla kapatıldı)
Model: B3-FT (`weights_e13_0.9194.pth`, Game4Loc ViT-B 768-d, UAV-VisLoc 03+04 same-area fine-tune)
Protokol: DataTest, z16 dataset_ortho, stride-1 (tam dizi), fusion modu (low_rate her 5 karede)

## 1. Sonuç Tablosu (F1b kapısız referans + F1c ablasyonları)

| Koşu | CEP50 (m) | CEP90 (m) | False-lock | Held | Fix sayısı |
|------|------|------|------|------|------|
| **P03** kapısız | 284 | 521 | %1,9 | %0 | 154 |
| P03 marj | **258** | — | **%0,7** | %6,4 | — |
| P03 hareket | 282 | — | %1,3 | %0,7 | — |
| P03 ikisi | 258 | — | %0,7 | %6,4 | — |
| **P01** kapısız | 632 | 2695 | %34 | %0 | 164 |
| P01 marj | 669 | — | %25 | %34 | — |
| P01 hareket | 875 | — | %30 | %27 | — |
| P01 ikisi | 891 | — | %15,5 | %57 | — |
| **P09** kapısız | 682 | 7014 | %45 | %0 | 154 |
| P09 marj | 664 | — | %34 | %35 | — |
| P09 hareket | 1792 | 8514 | %27 | %57 | 66 |
| P09 ikisi | 1610 | 4548 | %7,3 | %73 | 41 |

Karar ölçütleri: görülmemiş partlarda FL<%5 VE CEP50<500 m → **hiçbir kombinasyon geçemedi**.
P03 regresyon şartı (≤300 m, FL≤%2) → **korundu, hatta iyileşti** (marj: 258 m / %0,7).

## 2. Elde Edilenler (bu oturum zinciri)

- Füzyon kare/poz senkron bug'ı bulundu, düzeltildi (`RealImageFrameSource` poza-anahtarlı,
  `timestamps` parametresi) ve ampirik doğrulandı (fix kalitesi 3025→230 m; desen 16/31→3/38).
- Stride karıştırıcısı bulundu: 192-kare protokolü odometriye haksız; tam-dizi (F1b) standardı kuruldu.
- **Eğitilmiş coğrafyada sistem offline-replay düzeyinde doğrulandı:** 284 m CEP50 / 521 m CEP90 /
  %1,9 FL, matcher 5 karede bir. Marj kapısıyla 258 m / %0,7.
- Kapılama altyapısı eklendi (additive, varsayılan kapalı): `fix_min_margin` (marj kapısı,
  test_flight._apply_fusion) + `fix_uncertainty_m` (mevcut innovation gate'in eksik yakıtı).
  8 birim test; tam süit 486 yeşil.
- Sentetik-P09 render kayması ölçüldü (568-1140 m, konuma bağlı; birleşik mozaiğe özgü) — AÇIK.

## 3. Çıkarımlar

1. **Görülmemiş coğrafyada statik kapılama hedefe YETMİYOR.** Marj kapısı FL'yi düşürüyor
   (45→34, ikiliyle 7,3'e kadar) ama bedeli held oranının patlaması (%73) ve sürüklenmeyle
   medyanın bozulması. Fix-düzeyi analiz de %15 FL tabanını gösteriyordu — kapı, zayıf
   retrieval'ı telafi edemez, sadece iyi retrieval'ı korur (P03 kanıtı).
2. **Hareket kapısı tek başına zararlı olabilir** (P09: 682→1792 m): tahmin kaydığında iyi
   fix'leri de reddedip kilitleniyor. Yeniden-yakalama (reacquisition) mekanizması olmadan
   açılmamalı.
3. **Bağlayıcı kısıt retrieval top-1 kalitesi** (görülmemişte ~%30). Füzyon, %80+ top-1'de
   (P03) sistemi taşıyor; %30'da taşıyamıyor. Ölçülebilir eşik: kullanılabilir füzyon için
   görülmemiş bölgede top-1'in ~%50-60'a çıkması gerekiyor.

## 4. Sonraki Adımlar (öncelik sırasıyla)

1. **Retrieval iyileştirme (ana iş):** part-dengeli örnekleyici + tarih-uyumsuz eğitim çiftleri
   + AerialVL eklenmesi (B4'ün dengeli tekrarı). Hedef: görülmemiş top-1 %30→%50+.
2. **Verify katmanı alternatifi:** LightGlue doğrulamayı ince-zoom render ile fix kapısı olarak
   denemek (GSD-bant ayrımı) — görünüş-marjından daha güçlü bir false-lock ayıracı olabilir.
3. **Hareket kapısına reacquisition:** K ardışık ret sonrası marj-geçen ilk fix'i kabul et;
   sonra P09 hareket/ikili ablasyonlarını tekrarla.
4. **Sentetik render kayması düzeltmesi** (birleşik mozaikte sentetik benchmark hakemliği için).
5. Operasyonel öneri: eğitilmiş-bölge görevlerinde marj kapısı AÇIK (`fix_min_margin=0.05`)
   kullanılmalı — P03'te kanıtlı net kazanç.

## 5. Artefakt dizini

- Koşu verileri: `tests/_artifacts/clx_f1.json` (f1_*, f1b_*, f1c_* satırları), loglar `clx_f1*.log`
- Sürücüler: `clx_f0_smoke.py`, `clx_f1_run.py`, `clx_f1b_stride1.py`, `clx_f1c_gated.py`
- Probe: `clx_p_synth_probe.py` + `clx_visual/p09_synth_probe.png`
- Kod değişiklikleri: `vns/simulation/frame_source.py` (poza-anahtarlı kaynak),
  `vns/runtime/test_flight.py` (kapılar), `vns/datatest/{config,runner}.py` (knob'lar)
- Testler: `tests/test_frame_source_pose_keyed.py` (6), `tests/test_fix_gating.py` (8)

---
## EK (2026-06-12 akşam): B5 dengeli eğitim + f1d reacquisition sonuçları

| Part | B3 (aday) | B4 (dengesiz) | B5 (dengeli) |
|------|------|------|------|
| P01 | **705 / %29 / %82** | 917 / %30 / %72 | 739 / %27 / %78 |
| P03 | 210 / %82 / %99 | 207 / %80 / %100 | 212 / %76 / %100 |
| P09 | **685 / %34 / %70** | 684 / %33 / %71 | 1000 / %28 / %72 |

- Dengeleme, B4'ün P01 gerilemesini büyük ölçüde geri aldı (917→739) → dengesizlik hipotezi KISMEN doğru.
  Ama hiçbir yerde B3'ü geçemedi; P09'da geriledi (çizelge yarı-sönümlü kaldı — bilinen karıştırıcı).
- f1d: reacquisition P09 hareket-kilitlenmesini kırdı (1792→1000 m, beklendiği gibi) — güvenlik
  mekanizması olarak tutuluyor; ama 'both+reacq' kombinasyonları hedefe yaklaşamadı
  (koşulsuz kabul, yoğun-held rejimde kötü fix'i de içeri alıyor).
- BÜYÜK SONUÇ: görülmemiş bölge top-1'i B3/B4/B5'te ~%27-34'te sabit → UAV-VisLoc İÇİ eğitim
  varyasyonları tükendi. Kaldıraç artık VERİ ÇEŞİTLİLİĞİ (tarih-uyumsuz çiftler, AerialVL) veya
  MİMARİ (ince-zoom LightGlue verify kapısı). B3 aday model olarak kalır.
