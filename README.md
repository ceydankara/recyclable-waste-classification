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

Bütün modeller aynı `split.csv` dosyasını kullanır. Test seti yalnızca `03` notebook'unda, en sonda bir kez kullanılır;
model ve ayar seçimleri doğrulama setine göre yapılır.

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

| Klasör | İçerik |
|---|---|
| `waste_project/` | `split.csv`, MobileNetV2 modeli (`.keras`, `.tflite`), eğitim geçmişi |
| `waste_project/uye2/` | ResNet50 / VGG16 / EfficientNetB0 modelleri, deney sonuçları, eğitim süresi ve kaynak kayıtları |
| `waste_project/uye3/` | Karşılaştırma tabloları, karışıklık matrisleri, hata analizi grafikleri (300 dpi), `ozet.md` |
| `waste_project/uye4_rapor_paketi.zip` | Rapor ve sunum için bütün tablo ve grafikler |

Eğitim sırasında süre, CPU/RAM ve (GPU varsa) GPU kullanımı ile güç tüketimi (W) kaydedilir. Bu veriler enerji ve karbon ayak izi hesabında kullanılır.
