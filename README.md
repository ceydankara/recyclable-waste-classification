# ♻️ Geri Dönüştürülebilir Atık Sınıflandırma

Atık fotoğraflarını **5 sınıfa** ayıran derin öğrenme projesi: **Cardboard, Glass, Metal, Paper, Plastic**.
ImageNet üzerinde önceden eğitilmiş 4 CNN mimarisi (transfer learning) aynı veri ayrımıyla eğitilip karşılaştırılır.

## Veri seti

[Recyclable Waste Image Dataset — Mendeley Data (h5pxbsdz4m/1)](https://data.mendeley.com/datasets/h5pxbsdz4m/1)

Görüntüler iki kaynaktan gelir: **Calheta Waste Management Facility** (atık tesisi) ve **Urban and Household Waste** (kentsel/ev atığı).
Veri seti bu depoya dahil değildir; yukarıdaki bağlantıdan indirilmelidir.

| Sınıf | Görüntü |
|---|---|
| Cardboard | 432 |
| Plastic | 315 |
| Paper | 98 |
| Metal | 95 |
| Glass | 49 |
| **Toplam** | **989** |

Temizlik adımında 12 tekrarlanan görüntü çıkarılır. Kalan 977 görüntü sınıf oranları korunarak (stratified)
**%70 eğitim / %15 doğrulama / %15 test** olarak ayrılır: 683 / 147 / 147.

## Notebook'lar

Proje, ekipteki görev dağılımına göre üç notebook'a ayrılmıştır. Sırayla çalıştırılmalıdır.

| Notebook | Görev | İçerik |
|---|---|---|
| [`01_veri_hazirlama_ve_mobilenetv2.ipynb`](01_veri_hazirlama_ve_mobilenetv2.ipynb) | Proje mimarisi, veri mühendisliği, temel model | Sınıf dağılımı, bozuk/tekrarlanan görüntü temizliği, %70/15/15 ayırma (`split.csv`), 224×224 + 0–1 normalizasyon pipeline'ı, **MobileNetV2** (mobil için `.tflite` çıktısı) |
| [`02_mimariler_ve_hiperparametre.ipynb`](02_mimariler_ve_hiperparametre.ipynb) | Derin öğrenme mimarileri ve hiperparametre optimizasyonu | **ResNet50, VGG16, EfficientNetB0**; veri artırma açık/kapalı kıyaslaması; learning rate, batch size, dropout ve Early Stopping için hiperparametre araması; eğitim eğrileri |
| [`03_degerlendirme_ve_hata_analizi.ipynb`](03_degerlendirme_ve_hata_analizi.ipynb) | Model değerlendirme, hata analizi, görselleştirme | Test seti metrikleri, karışıklık matrisleri, sınıf bazlı Precision/Recall/F1, en çok karışan sınıf çiftleri, güven analizi, eğitim süresi ve GPU/CPU kullanımı, rapor paketi |
| [`04_akademik_gelistirmeler_ve_karsilastirmali_analiz.ipynb`](04_akademik_gelistirmeler_ve_karsilastirmali_analiz.ipynb) | Ek doğrulama ve karşılaştırma | Kilitli testi ayırır. Yeni çıktılar `results/academic_development/` altına yazılır. Uzun eğitim `RUN_LONG_EXPERIMENTS = True` olmadan başlamaz (varsayılan `False`; sonuçlar diskte kayıtlı) |
| [`05_arayuz.ipynb`](05_arayuz.ipynb) | Web arayüzü (Gradio, tarayıcıda ayrı sekmede açılır) | Fotoğraf yükleyip **Analiz Et** ile modelin tahminini görme; güven eşiği altında "emin değil" uyarısı, dört modeli yan yana karşılaştırma, test setinden hazır örnekler, atığın atılacağı kutu önerisi. Eğitim yapmaz, kayıtlı `.keras` modellerini kullanır |

Bütün modeller aynı `split.csv` dosyasını kullanır. Test seti hiçbir seçime girmez: model, hiperparametre, erken durdurma ve SVM'in C değeri doğrulama setine göre seçilir.
Test yalnız raporlama için okunur (01'de MobileNetV2, 03'te dört model, 04'te SVM, bootstrap ve McNemar).
`split.csv` (`waste_project/`) git'e girmez; notebook 01 bu dosya varsa yeniden bölmez, olduğu gibi kullanır.

## Sonuçlar

Test seti: 147 görüntü. Eğitim Google Colab'da **Tesla T4 GPU** ile yapılmıştır. Bütün tablo ve grafikler [`results/`](results/) klasöründedir.

| Model | Accuracy | Precision (macro) | Recall (macro) | **F1 (macro)** | Hata | Parametre | Dosya |
|---|---|---|---|---|---|---|---|
| **EfficientNetB0** | **0.741** | **0.697** | **0.753** | **0.718** | 38 | 4.1 M | 29 MB |
| MobileNetV2 | 0.714 | 0.622 | 0.743 | 0.653 | 42 | 2.3 M | 10 MB |
| ResNet50 | 0.721 | 0.636 | 0.680 | 0.651 | 41 | 23.6 M | 211 MB |
| VGG16 | 0.701 | 0.612 | 0.639 | 0.625 | 44 | 14.7 M | 116 MB |

![Model karşılaştırması](results/model_karsilastirma.png)

**Öne çıkanlar**
- **EfficientNetB0** hem en başarılı hem de en küçük ikinci modeldir. Büyük modeller (ResNet50, VGG16) bu küçük veri setinde avantaj sağlamamıştır.
- Modeller arasındaki fark küçüktür: en iyi ile en kötü model arasında 6 test görüntüsü fark vardır. 147 görüntülük bir testte bu fark kesin bir üstünlük göstermez.
- **MobileNetV2**, ResNet50 ile aynı başarıyı 10 kat daha küçük bir modelle yakalar; mobil kullanım için uygundur (`.tflite` çıktısı).
- Doğrulama başarısı (~%77–78) ile test başarısı (~%74) birbirine yakındır; sonuçlar tutarlıdır.

### Hata analizi

![Karışıklık matrisleri](results/confusion_matrix_tum_modeller_yuzde.png)

- **Plastic** en çok karıştırılan sınıftır. Recall %57–68 arasındadır; en sık Cardboard'a (4 modelde toplam 26 hata) ve Metal'e (21 hata) karışır. Olası nedenler: baskılı ambalajlar ve parlak yüzeyler.
- **Metal** en düşük F1'a sahip sınıftır (~0.53–0.56); ezilmiş kutu ve şişelerin şekil benzerliği nedeniyle Plastic'e karışır.
- **Cardboard → Paper** karışması (19 hata) aynı malzemeden (lifli kağıt) kaynaklanır.
- **Glass** sınıfında testte yalnızca 7 görüntü vardır; bu sınıfın skorları (EfficientNetB0'da 7/7, VGG16'da 3/7) istatistiksel olarak güvenilir değildir.
- **Güven skoru:** EfficientNetB0'ın 0.6'dan düşük güvenle yaptığı tahminlerde doğruluk %46, 0.6 ve üzerinde %80'dir. Uygulamada düşük güvenli tahminler için "emin değilim" cevabı verilebilir.

### Eğitim eğrileri

![Eğitim eğrileri](results/egitim_egrileri_tum_modeller.png)

- **EfficientNetB0** en düzgün eğitilen modeldir; doğrulama başarısı ~0.78'de sabitlenir.
- **ResNet50**'de fine-tuning sonrası eğitim doğruluğu 0.92'ye çıkarken doğrulama 0.77'de kalır (aşırı öğrenme başlangıcı).
- **VGG16** son epoch'ta hâlâ iyileşmektedir; daha uzun eğitimden fayda görebilir.
- **MobileNetV2**'de fine-tuning sonucu iyileştirmemiştir.

### Hesaplama ve enerji kullanımı (Tesla T4)

| Aşama | Süre | Ort. GPU gücü | Ort. GPU kullanımı | GPU enerjisi |
|---|---|---|---|---|
| Veri artırma + hiperparametre araması (13 deney, EfficientNetB0) | 17.7 dk | 39 W | %16 | 11.6 Wh |
| MobileNetV2 eğitimi | 1.2 dk | 46 W | %38 | 0.9 Wh |
| ResNet50 eğitimi | 2.0 dk | 44 W | %28 | 1.5 Wh |
| VGG16 eğitimi | 2.4 dk | 61 W | %70 | 2.4 Wh |
| EfficientNetB0 eğitimi | 2.3 dk | 40 W | %15 | 1.5 Wh |
| **Toplam** | **~26 dk** | | | **~18 Wh (0.018 kWh)** |

- Hesaplamanın yaklaşık **%70'i deneylere** (en iyi ayarları bulmaya) harcanmıştır.
- Veri seti küçük olduğu için GPU büyük ölçüde boşta kalmıştır (VGG16 dışında kullanım %15–38).
- Enerji değerleri yalnızca GPU'yu kapsar; işlemci, RAM ve soğutma dahil değildir.

> Not: `results/` klasöründeki tablolarda yer alan **çıkarım süreleri (ms/görüntü) güvenilir değildir**. Bu süreler,
> modelin ilk çalıştırmadaki hazırlık süresini de içerir. Ölçüm `03` notebook'unda düzeltilmiştir; doğru değerler
> notebook yeniden çalıştırılınca elde edilir.

## Çalıştırma

### Google Colab (önerilen)
1. Veri setini Google Drive'a (Drive'ım) **klasör** ya da **zip** olarak yükleyin. Notebook veriyi Drive'da kendisi bulur.
2. Notebook'u Colab'da açın: **Runtime → Change runtime type → T4 GPU**.
3. `01 → 02 → 03` sırasıyla **Run all** ile çalıştırın. Çıktılar `Drive'ım/waste_project/` klasörüne yazılır.

### Yerel bilgisayar
```bash
pip install -r requirements.txt
```
Veri setini notebook'ların yanına `Recyclable Waste Image Dataset/` klasörü olarak açın ve notebook'ları sırayla çalıştırın.
Çıktılar `waste_project/` klasörüne yazılır. Ortam (Colab ya da yerel) otomatik algılanır.

## Çıktılar

Notebook'lar çalışınca aşağıdaki dosyaları üretir. Eğitilmiş modeller boyutları nedeniyle bu depoya eklenmemiştir.

| Klasör | İçerik |
|---|---|
| `waste_project/` | `split.csv`, MobileNetV2 modeli (`.keras`, `.tflite`), eğitim geçmişi |
| `waste_project/uye2/` | ResNet50 / VGG16 / EfficientNetB0 modelleri, deney sonuçları, eğitim süresi ve kaynak kayıtları |
| `waste_project/uye3/` | Karşılaştırma tabloları, karışıklık matrisleri, hata analizi grafikleri (300 dpi), `ozet.md` |
| `waste_project/uye4_rapor_paketi.zip` | Rapor ve sunum için bütün tablo ve grafikler |

Eğitim sırasında süre, CPU/RAM ve (GPU varsa) GPU kullanımı ile güç tüketimi (W) kaydedilir. Bu veriler enerji ve karbon ayak izi hesabında kullanılır.
