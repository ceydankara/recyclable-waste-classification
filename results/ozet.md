# Atık Sınıflandırma — Model Değerlendirme Özeti (Üye 3)

- Test seti: 147 görüntü, 5 sınıf (Cardboard, Glass, Metal, Paper, Plastic)
- Değerlendirilen modeller: MobileNetV2, ResNet50, VGG16, EfficientNetB0
- **En iyi model (macro F1): EfficientNetB0** — F1 0.718, accuracy 0.741
- En hızlı model: MobileNetV2 (15.9 ms/görüntü)
- En zor sınıf (ortalama F1): Metal (0.544)
- En çok karışan çift: Plastic → Cardboard (26 hata, tüm modellerde toplam)

## Genel karşılaştırma

| Model          |   Accuracy |   Precision (macro) |   Recall (macro) |   F1 (macro) |   F1 (weighted) |   Hata sayısı |   Çıkarım (ms/görüntü) |   Parametre (M) |   Dosya boyutu (MB) |
|:---------------|-----------:|--------------------:|-----------------:|-------------:|----------------:|--------------:|-----------------------:|----------------:|--------------------:|
| EfficientNetB0 |      0.741 |               0.697 |            0.753 |        0.718 |           0.747 |            38 |                188.37  |           4.056 |              29.001 |
| MobileNetV2    |      0.714 |               0.622 |            0.743 |        0.653 |           0.725 |            42 |                 15.945 |           2.264 |               9.707 |
| ResNet50       |      0.721 |               0.636 |            0.68  |        0.651 |           0.727 |            41 |                103.79  |          23.598 |             210.578 |
| VGG16          |      0.701 |               0.612 |            0.639 |        0.625 |           0.701 |            44 |                 89.524 |          14.717 |             115.623 |

## Eğitim süresi ve GPU

| Model          |   F1 (macro) |   Accuracy |   Çıkarım (ms/görüntü) |   Parametre (M) |   Dosya boyutu (MB) |   toplam_epoch |   egitim_suresi_sn |   epoch_basina_sn | cihaz    |   ort_cpu_% |   max_cpu_% |   peak_ram_MB |   gpu_peak_bellek_MB |   ort_gpu_kullanimi_% |   ort_gpu_guc_W |   gpu_enerji_Wh |   egitim_suresi_dk | test_cihazi   |
|:---------------|-------------:|-----------:|-----------------------:|----------------:|--------------------:|---------------:|-------------------:|------------------:|:---------|------------:|------------:|--------------:|---------------------:|----------------------:|----------------:|----------------:|-------------------:|:--------------|
| EfficientNetB0 |         0.72 |       0.74 |                 188.37 |            4.06 |               29    |             25 |              138.2 |              5.53 | Tesla T4 |        66.6 |         100 |       10671.1 |               1297.3 |                  15   |            39.7 |            1.52 |               2.3  | Tesla T4      |
| MobileNetV2    |         0.65 |       0.71 |                  15.95 |            2.26 |                9.71 |             18 |               71.9 |              3.99 | Tesla T4 |        63.6 |         100 |        3819.3 |                nan   |                  37.7 |            45.9 |            0.92 |               1.2  | Tesla T4      |
| ResNet50       |         0.65 |       0.72 |                 103.79 |           23.6  |              210.58 |             12 |              121.8 |             10.15 | Tesla T4 |        66.2 |         100 |        9941.8 |               1736.5 |                  27.7 |            43.7 |            1.48 |               2.03 | Tesla T4      |
| VGG16          |         0.62 |       0.7  |                  89.52 |           14.72 |              115.62 |             24 |              143.8 |              5.99 | Tesla T4 |        44.5 |         100 |        9783.6 |               6863.2 |                  70.3 |            60.7 |            2.42 |               2.4  | Tesla T4      |

## Dosyalar

- `basari_hiz_dengesi.png`
- `classification_report_EfficientNetB0.txt`
- `classification_report_MobileNetV2.txt`
- `classification_report_ResNet50.txt`
- `classification_report_VGG16.txt`
- `confusion_matrix_EfficientNetB0.png`
- `confusion_matrix_MobileNetV2.png`
- `confusion_matrix_ResNet50.png`
- `confusion_matrix_VGG16.png`
- `confusion_matrix_tum_modeller_sayi.png`
- `confusion_matrix_tum_modeller_yuzde.png`
- `deney_kaynak_kullanimi.csv`
- `egitim_egrileri_tum_modeller.png`
- `egitim_suresi_gpu.png`
- `egitim_suresi_ve_gpu.csv`
- `en_cok_karisan_ciftler.png`
- `guven_analizi.csv`
- `guven_dagilimi.png`
- `hatali_ornekler_EfficientNetB0.png`
- `karisan_sinif_ciftleri.csv`
- `kaynaga_gore_basari.csv`
- `model_karsilastirma.csv`
- `model_karsilastirma.png`
- `sinif_bazli_f1_isi_haritasi.png`
- `sinif_bazli_metrikler.csv`
- `sinif_bazli_precision_isi_haritasi.png`
- `sinif_bazli_recall_isi_haritasi.png`
- `test_tahminleri.csv`
- `tum_modellerin_yanildigi_ornekler.png`
- `validation_egrileri_karsilastirma.png`
- `zor_ornekler.csv`