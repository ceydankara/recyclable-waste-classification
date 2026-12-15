# Geri dönüştürülebilir atık görüntülerinin sınıflandırılması

Bu dosya, mevcut deneyler korunarak eklenen doğrulama, klasik makine öğrenmesi karşılaştırması, açıklanabilirlik, istatistik ve karbon kayıtlarını akademik rapora aktarmak için düzenlenmiştir. Yayınlanan hold-out test skorları değiştirilmemiştir. Gerçekleşmeyen ölçümler ölçülmüş gibi yazılmamıştır.

## 1. Özet

Beş sınıflı (cardboard, glass, metal, paper, plastic) bir atık görüntüsü problemi, ImageNet üzerinde önceden eğitilmiş dört evrişimli ağ ile incelenmiştir: MobileNetV2, ResNet50, VGG16 ve EfficientNetB0. Veri kümesi João Alves'in Mendeley'de yayımladığı yazar tarafından toplanmış görüntülerdir. Temizlikten sonra 977 görüntü kalır. Yayınlanan ayrım 683 eğitim, 147 doğrulama ve 147 test görüntüsüdür. Test kümesi kilitlenmiştir; yeni model veya hiperparametre seçiminde kullanılmamıştır.

Yayınlanan tek bölünmeli testte en yüksek macro F1 EfficientNetB0'a aittir (0,718; doğruluk 0,741). On bin örnekli bootstrap ile bu tahminin %95 aralığı 0,628–0,791'dir. Diğer üç modelin aralıkları bununla örtüşür. EfficientNetB0 ile diğer ağlar arasındaki McNemar testleri 0,05 düzeyinde anlamlı değildir. Nokta tahminleri EfficientNetB0'ı öne çıkarır; 147 görüntülük test bu farkı kesin bir üstünlük olarak taşımaz.

Yeni deneyler aynı tariflerle, test görüntüleri dışarıda bırakılarak, 830 görüntülük geliştirme kümesinde tabakalı 5-fold doğrulama olarak koşulmuştur. Dondurulmuş CNN özelliklerinin doğrusal SVM ile sınıflandırılması ayrı bir karşılaştırmadır. Grad-CAM, yeniden eğitilen bir EfficientNetB0 üzerinde uygulanmıştır. Orijinal GPU enerjisi 17,95 Wh'dir. Türkiye şebeke katsayısıyla çarpım yalnızca varsayımsal bir senaryodur.

## 2. Giriş

Kaynağında ayrılmayan atık, geri dönüşüm verimini düşürür. Görüntüden malzeme tanıma, tesis bandı ve ev içi ayrıştırma için incelenmektedir. Küçük ve dengesiz saha verisinde sıfırdan eğitilen derin ağlar kolayca ezberler. Bu çalışmada ImageNet'ten aktarılan dört mimari, aynı kilitli test kümesiyle karşılaştırılmış; farkın şans eseri olup olmadığı, özelliklerin doğrusal bir sınıflandırıcıya yetip yetmediği ve kararın görüntünün neresine dayandığı ayrıca yoklanmıştır.

Amaç en yüksek doğruluğu ilan etmek değildir. Amaç, sızıntısız bir bölünme, tarif farklılıklarının açık kaydı, tekrar çalıştırılabilir deneyler ve abartısız bir sonuç cümlesidir.

## 3. Literatür

Atık görüntüsü sınıflandırmasının sık kullanılan referans koleksiyonu TrashNet'tir: altı sınıf, 2527 görüntü (Yang ve Thung, 2016). Fotovvatikhah ve arkadaşlarının 2025 sistematik taraması, halka açık atık kümelerinin çoğunda sınıf dengesizliği, aydınlatma farkı ve laboratuvar arka planı bulunduğunu; aktarım öğrenmeli CNN'lerin bu alandaki baskın yaklaşım olduğunu yazar (Sensors, 25(10), 3181). Bu projenin kümesi TrashNet değildir. Alves (2026) yüksek lisans çalışmasındaki 8068 görüntünün lisans kısıtı nedeniyle yalnızca yazarın topladığı alt kümeyi açmıştır (DOI: 10.17632/h5pxbsdz4m.1).

Kullanılan gövdeler standart modellerdir. VGG, 3×3 evrişimleri üst üste dizer (Simonyan ve Zisserman, 2015). ResNet, artık bağlantıyla daha derin ağları eğitilebilir kılar (He, Zhang, Ren ve Sun, 2016). MobileNetV2, ters artık blok ve doğrusal darboğazla mobil hesap bütçesine iner (Sandler, Howard, Zhu, Zhmoginov ve Chen, 2018). EfficientNet, derinlik, genişlik ve çözünürlüğü tek bir bileşik katsayıyla dengeler (Tan ve Le, 2019). Dördü de ImageNet üzerinde eğitilmiş ağırlıklarla başlar (Deng ve diğerleri, 2009). Özelliklerin görevler arasında aktarılabildiği Yosinski, Clune, Bengio ve Lipson (2014) ve Pan ile Yang'ın (2010) aktarım öğrenmesi taramasıyla uyumludur.

Sınıf dengesizliği, doğruluğu çoğunluk sınıfına yatırır (He ve Garcia, 2009). Buda, Maki ve Mazurowski (2018) bunun CNN'lerde de sistematik olduğunu gösterir. Bu projede denge, kayıp içine eğitim etiketlerinden hesaplanan sınıf ağırlığıyla aranır. Veri artırmanın genel etkisini Shorten ve Khoshgoftaar (2019) tarar. Bu çalışmada artırma, EfficientNetB0 üzerindeki aramada kapalı ayarın lehine sonuç verdiği için ResNet50, VGG16 ve EfficientNetB0'ın seçilmiş tarifinde kapalıdır. MobileNetV2'nin kendi tarifinde açıktır.

Grad-CAM, hedef sınıf skorunun son evrişim haritalarına göre gradyanını kullanarak kaba bir yerelleştirme üretir (Selvaraju ve diğerleri, 2017). SVM, marjı en büyük doğrusal (veya çekirdekli) ayracı arar (Cortes ve Vapnik, 1995). İki sınıflandırıcının aynı örneklerdeki doğru-yanlış farkı için McNemar testi, Dietterich'in (1998) önerdiği eşleştirilmiş testtir; tam sürümü uyumsuz çiftler üzerinde iki yanlı binom testidir (McNemar, 1947). Bootstrap güven aralığı Efron'un (1979) yeniden örnekleme çerçevesindedir.

## 4. Problem ve hedefler

Beş malzeme sınıfı birbirini dışlar. Her görüntünün tek bir etiketi vardır. Hedefler:

1. Yayınlanan hold-out sonuçlarını korumak.
2. Testi hiperparametre ve model seçiminin dışında tutmak.
3. Dört ağı, her biri kendi seçilmiş tarifiyle, tabakalı 5-fold içinde karşılaştırmak.
4. Dondurulmuş CNN özelliklerini SVM ile aynı kilitli testte skorlamak.
5. EfficientNetB0 kararları için Grad-CAM üretmek.
6. Macro F1 için bootstrap aralığı ve McNemar testi vermek.
7. Ölçülmüş GPU enerjisini, kaynağı belli bir emisyon senaryosundan ayırmak.

## 5. Veri kümesi

Kaynak: Alves, J. M. de L. (2026). *Recyclable Waste Image Dataset*, Mendeley Data, V1, DOI 10.17632/h5pxbsdz4m.1. Görüntüler Calheta atık tesisinden ve kentsel/ev ortamından toplanmıştır. Mendeley özeti halka açık alt kümeyi yaklaşık 1000 görüntü diye anlatır. Bu çalışma kopyasında sınıf klasörlerinde 989 görüntü dosyası vardır. Farkın nedeni dosyadan okunamaz; rapor 989 sayımına dayanır.

Ham sayım (proje kaydı): Cardboard 432, Plastic 315, Paper 98, Metal 95, Glass 49.

Temizlik, notebook 01 ile aynı kuralları kullanır: okunamayan dosya, kısa kenarı 50 pikselden küçük görüntü ve aynı MD5 özetine sahip kopya. On iki kopya çıkarılmıştır; bozuk veya çok küçük dosya çıkmamıştır. Kalan 977 görüntü. Yayınlanan test listesindeki bir dosya, kopya diye silinmemiştir. Bir test görüntüsüyle aynı özete sahip geliştirme kopyası varsa o kopya geliştirmeden düşürülür; böylece birebir kopya iki tarafta birden durmaz.

Kilitli test, `results/test_tahminleri.csv` içindeki 147 yoldur. Sınıf destekleri yayınlanan sınıflandırma raporuyla aynıdır: Cardboard 65, Plastic 47, Metal 14, Paper 14, Glass 7. Geliştirme kümesi 830 görüntüdür: Cardboard 364, Plastic 266, Paper 82, Metal 76, Glass 42.

Orijinal `split.csv` yerelde `waste_project/split.csv` olarak vardır, ancak `.gitignore` nedeniyle git deposuna girmez. SVM ve Grad-CAM için 830 görüntünün 683/147 eğitim-doğrulama kesiti seed 42 ile yeniden üretilmiştir (`holdout_dev_split.csv`). Bu kesit orijinalden farklıdır: eğitimde 560/683, doğrulamada yalnız 27/147 görüntü ortaktır. Test listesi aynıdır. Çapraz doğrulama bu 683/147 kesiti kullanmaz; 830 görüntüyü kendi içinde beş parçaya böler.

## 6. Ön işleme

Görüntüler 224×224 boyutuna çift doğrusal yeniden örneklenir ve 0–1 aralığına bölünür. Mimarinin beklediği ikinci ölçekleme modelin içindedir:

| Model | Girdi ölçeği | Kaynak |
|---|---|---|
| MobileNetV2 | 0–1 değerleri [-1, 1] aralığına çekilir | Keras MobileNetV2 |
| ResNet50, VGG16 | 0–255, RGB'den BGR'ye, ImageNet caffe ortalaması çıkarılır | Keras ResNet50 / VGG16 |
| EfficientNetB0 | 0–255; Keras EfficientNet kendi normalizasyonunu uygular | Keras EfficientNetB0 |

Ölçekleme eğitim, doğrulama ve test için aynıdır. Artırma ve sınıf ağırlığı aşağıda tariflere bağlıdır.

## 7. Özellik çıkarımı

İki kullanım vardır.

CNN sınıflandırıcısı, dondurulmuş gövdenin üzerine global ortalama havuzlama, dropout ve beş sınıflı softmax koyar. Havuzlama, konum ızgarasını tek vektöre indirger.

SVM karşılaştırması aynı gövdeyi fine-tuning yapmadan kullanır. `include_top=False` karşılığı havuzlama vektörü kaydedilir. StandardScaler yalnızca SVM'in eğitim parçasına oturtulur; doğrulama ve test bu ölçekle dönüştürülür. Test vektörleri C seçimine girmez.

## 8. Klasik makine öğrenmesi

Birincil klasik model doğrusal SVM'dir (`LinearSVC`, `class_weight="balanced"`). C adayları 0,01, 0,1, 1, 10 ve 100'dür. Seçim ölçütü doğrulama macro F1'dir. RBF çekirdeği ikincil bir kontrol olarak, C ∈ {0,1, 1, 10} ve gamma ∈ {scale, 0,01} ızgarasıyla yine doğrulamada seçilir. Çekirdek, test skoruna bakılarak seçilmez. Doğrusal model önceden belirlenmiş birincil karşılaştırmadır.

## 9. Derin öğrenme mimarileri

Dört ağ da ImageNet ağırlığıyla başlar. İki aşama vardır. Birinci aşamada gövde donduruludur ve yalnız yeni baş eğitilir. İkinci aşamada gövdenin son katmanları düşük öğrenme hızıyla açılır. Batch normalization, gövde çağrısında `training=False` olduğu için koşu istatistiğini güncellemez. Optimize edici Adam'dır (Kingma ve Ba, 2015). Erken durdurma doğrulama kaybına bakar ve en iyi ağırlığı geri yükler. Öğrenme hızı, doğrulama kaybı iki epoch iyileşmezse yarıya iner.

Tarifler bilinçli olarak birleştirilmemiştir.

| | MobileNetV2 | ResNet50, VGG16, EfficientNetB0 |
|---|---|---|
| Kaynak | Notebook 01 | Notebook 02'de EfficientNetB0 üzerinde seçilip üç modele uygulanan ayar |
| Öğrenme hızı | 10⁻³, sonra 10⁻⁵ | 10⁻³, sonra 10⁻⁵ |
| Batch | 32 | 16 |
| Dropout | 0,3 | 0,5 |
| Erken durdurma sabrı | 5 | 3 |
| Artırma | Yatay ve dikey çevirme, 0,1 döndürme, 0,1 zoom, 0,1 kontrast | Kapalı. Arama bunu seçti |
| Açılan son katman | 30 | ResNet50 ve EfficientNetB0: 30. VGG16: 4 |
| Fine-tuning'de BN | Notebook 01 BN'yi ayrıca dondurmaz | BN katmanları dondurulur |
| Aşama 2 kötüleşirse | Ayrı geri yükleme yok; ancak iki aşama aynı ModelCheckpoint dosyasını kullandığı ve aşama 2 doğrulama doğruluğunu geçemediği için kaydedilen model fiilen aşama 1 modelidir (kayıtlı modelin gövdesi ImageNet ağırlığıyla birebir aynı). Notebook 01'de kod düzeltildi; kayıtlı sonuçlar eski koşudandır | Doğrulama kaybı kötüleşirse aşama 1 ağırlığı geri yüklenir |
| Üst sınır | 15 + 10 epoch | 15 + 10 epoch |

Notebook 02'deki arama sekiz rastgele kombinasyon ve beş artırma ayarıdır; tam ızgara değildir. Seçilen ayar doğrulama macro F1'e göredir: öğrenme hızı 0,001, batch 16, dropout 0,5, sabır 3, artırma kapalı. Bu arama yalnız EfficientNetB0 ile yapılmış, sonra ResNet50 ve VGG16'ya aynen uygulanmıştır. MobileNetV2 bu aramanın dışındadır. Arama denemeleri 12 epoch ile sınırlıdır ve sekizi de 12. epoch'a ulaşmıştır; sabır değeri aramada fiilen sınanmamıştır. Seçimde enerji kullanılmamıştır.

MobileNetV2 notu: test edilen ve `.tflite`'a çevrilen MobileNetV2, ince ayar görmemiş birinci aşama modelidir. Bu yüzden MobileNetV2'nin test skoru ince ayarlı bir ağın skoru olarak okunmamalıdır.

Çapraz doğrulamada her fold ImageNet ağırlığından başlar. Önceki fold'un ağırlığı taşınmaz. Artırma varsa yalnız eğitim adımında etkindir. Sınıf ağırlığı yalnız o fold'un eğitim etiketlerinden, `balanced` kuralıyla hesaplanır.

ResNet50, VGG16 ve EfficientNetB0'ın birinci aşamasında gövde dondurulmuş ve artırma kapalı olduğu için baş, tek bir ileri geçişten elde edilen havuzlama vektörleri üzerinde eğitilir. Bu, aynı başın tam ağdaki karşılığıdır; ayrı bir mimari değildir. MobileNetV2 artırmalı olduğu için birinci aşaması görüntü üzerinde koşar. İkinci aşama dört modelde de görüntü üzerinde fine-tuning'dir.

## 10. Deney düzeneği

Yayınlanan eğitim Google Colab Tesla T4 üzerindedir. Bu makinede TensorFlow 2.22 yerel Windows üzerinde GPU kullanamaz (TensorFlow 2.11'den beri Windows'ta GPU desteği yoktur). Yeni eğitimler bu nedenle CPU'da yapılmıştır. `nvidia-smi` eğitim sırasında örneklenir; bu okuma dizüstü ekran GPU'sunun çektiği güçtür ve CPU eğitiminin enerji bedeli diye raporlanmaz.

Tekrar için:

```text
py -3 experiments/academic/prepare_data.py
py -3 experiments/academic/run_statistics.py
py -3 experiments/academic/run_carbon.py
py -3 experiments/academic/run_cv.py
py -3 experiments/academic/run_svm.py
py -3 experiments/academic/run_gradcam.py
```

Tohum 42'dir. Çapraz doğrulamada fold `f` için ağ başlatma tohumu `42 + f` dir.

## 11. Doğrulama

İki düzen vardır ve karıştırılmamalıdır.

Hold-out: yayınlanan 147 test görüntüsü. Model seçimi, orijinal çalışmada doğrulama kümesiyle yapılmıştır. Test skoru bir kez raporlanır.

Tabakalı 5-fold: yalnız 830 geliştirme görüntüsü. `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Her parçada beş sınıf da vardır. Fold doğrulama kümesi erken durdurma ve o fold'un skorudur. Erken durdurma, skoru yazılan aynı doğrulama parçasına baktığı için fold ortalaması hafif iyimser olabilir. İç içe çapraz doğrulama yapılmamıştır. Test görüntüleri fold'lara girmez.

SVM ve Grad-CAM, geliştirme kümesinin yeniden çizilmiş 683/147 kesitini kullanır. Test, C seçiminden ve erken durdurmadan sonra bir kez skorlanır.

## 12. Metrikler

Accuracy, macro precision, macro recall, macro F1 ve weighted F1. Macro ortalama sınıfları eşit sayar; Glass az olduğu için accuracy'den daha uygun birincil ölçüttür. Weighted F1, sınıf desteğiyle ağırlıklar. Karışıklık matrisleri fold bazında saklanır.

Ek ölçümler:

- Bootstrap: yayınlanan test tahminlerinde macro F1, 10 000 yeniden örnek, tohum 42, yüzdelik %95 aralık.
- McNemar: EfficientNetB0 ile diğer üç ağ, aynı test örnekleri, uyumsuz çiftlerde iki yanlı tam binom testi.
- ROC-AUC ve precision-recall: orijinal dosyalarda yalnız kazanan sınıfın güven skoru vardır. Beş sınıflı olasılık vektörü olmadığı için yayınlanan testten ROC-AUC hesaplanmamıştır. Çapraz doğrulama olasılıkları tamamsa one-vs-rest macro ve weighted ROC-AUC, geliştirme kümesinin out-of-fold tahminlerinden üretilir. Bu eğriler test sonucu değildir.

## 13. Deneysel sonuçlar

### 13.1 Yayınlanan hold-out (değiştirilmedi)

Test n = 147. Kaynak: `results/model_karsilastirma.csv`.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| EfficientNetB0 | 0,741 | 0,697 | 0,753 | 0,718 | 0,747 |
| ResNet50 | 0,721 | 0,636 | 0,680 | 0,651 | 0,727 |
| MobileNetV2 | 0,714 | 0,622 | 0,743 | 0,653 | 0,725 |
| VGG16 | 0,701 | 0,612 | 0,639 | 0,625 | 0,701 |

Sınıf bazında en kırılgan sonuçlar Metal ve Glass'tadır. Glass'ın test desteği 7'dir. EfficientNetB0 bu 7 görüntünün hepsini doğru bilmiştir; VGG16 3/7. Bu sınıf skoru ayrı bir genelleme iddiası taşımaz.

### 13.2 Bootstrap ve McNemar

Kaynak: `results/statistical_analysis/`. Yayınlanan sert tahminler yeniden skorlanmıştır; macro F1 değerleri tablodaki 0,718, 0,653, 0,651 ve 0,625 ile aynıdır.

| Model | Macro F1 | %95 aralık |
|---|---:|---|
| EfficientNetB0 | 0,718 | 0,628 – 0,791 |
| MobileNetV2 | 0,653 | 0,552 – 0,737 |
| ResNet50 | 0,651 | 0,540 – 0,739 |
| VGG16 | 0,625 | 0,514 – 0,715 |

Aralıklar örtüşür.

| Karşılaştırma | EfficientNet yanlış, diğeri doğru | EfficientNet doğru, diğeri yanlış | Uyumsuz çift | Tam p |
|---|---:|---:|---:|---:|
| MobileNetV2 | 17 | 21 | 38 | 0,63 |
| ResNet50 | 13 | 16 | 29 | 0,71 |
| VGG16 | 13 | 19 | 32 | 0,38 |

Hiçbir p değeri 0,05'in altında değildir. EfficientNetB0'ın daha yüksek nokta tahmini, bu test kümesinde istatistiksel olarak ayrışmış bir üstünlük değildir.

### 13.3 Çapraz doğrulama, SVM ve Grad-CAM

Test kümesi fold skorlarına ve C aramasına dahil edilmez.

Tabakalı 5-fold, 830 geliştirme görüntüsü (`results/academic_development/cross_validation/`), macro F1 ortalama ± standart sapma:

| Model | 5-fold macro F1 |
|---|---:|
| EfficientNetB0 | 0,746 ± 0,028 |
| ResNet50 | 0,685 ± 0,048 |
| MobileNetV2 | 0,647 ± 0,035 |
| VGG16 | 0,627 ± 0,041 |

`results/cross_validation/` altındaki ayrı betik koşusu ortalamada 0,746 / 0,672 / 0,660 / 0,605 verir; sıralamanın başı ve sonu aynıdır, ResNet50 ile MobileNetV2'nin ortası iki koşu arasında yakındır.

Doğrusal SVM, dondurulmuş havuzlama vektörü, kilitli test (C doğrulamada seçildi):

| Gövde | Test accuracy | Test macro F1 |
|---|---:|---:|
| EfficientNetB0 | 0,796 | 0,752 |
| ResNet50 | 0,803 | 0,745 |
| VGG16 | 0,728 | 0,653 |
| MobileNetV2 | 0,694 | 0,604 |

Dondurulmuş EfficientNetB0 ve ResNet50 vektörleri SVM ile ince ayarlı CNN'lerden yüksek skor verir. SVM test tahminleri sonradan, kayıtlı C ve özelliklerle yeniden oturtularak kaydedildi (`svm/svm_test_tahminleri.csv`; metrikler birebir aynı). Aynı 147 test görüntüsünde SVM ile ince ayarlı CNN arasındaki eşleştirilmiş McNemar p değerleri: EfficientNetB0 0,169 (17/9), ResNet50 0,050 (22/10), VGG16 0,557, MobileNetV2 0,749. Hiçbiri 0,05'in altında değildir; ResNet50 sınırdadır.

Grad-CAM, yeniden eğitilmiş bir EfficientNetB0 üzerinde nitel olarak gösterilir; sayısal sonuç üretmez.

Sınırlılık: MD5 yalnız birebir kopyayı yakalar. pHash ve özellik benzerliğiyle yapılan kontrolde aynı nesnenin farklı açıdan çekilmiş en az 7 fotoğraf çifti hem testte hem geliştirmede bulunmuştur. Test skorları bu yüzden bir miktar iyimser olabilir. Ayrım kilitli olduğu için değiştirilmemiştir.

## 14. Karbon

Orijinal ölçüm yalnız GPU enerjisidir. Toplam 17,95 Wh = 0,01795 kWh. Parça dökümü `results/egitim_suresi_ve_gpu.csv` ve `results/deney_kaynak_kullanimi.csv` dosyalarındadır: hiperparametre araması 11,61 Wh, VGG16 2,42 Wh, EfficientNetB0 final 1,52 Wh, ResNet50 1,48 Wh, MobileNetV2 0,92 Wh. CPU, RAM ve soğutma ölçülmemiştir ve eklenmemiştir.

Emisyon senaryosu varsayımsaldır. Katsayı, Ember aylık elektrik verisinde Türkiye toplam üretiminin Ocak–Ekim 2026 üretim ağırlıklı karbon yoğunluğudur: 111,759 MtCO₂e / 302,289 TWh = 369,709 gCO₂e/kWh. Dosya `release_generation_monthly_global.csv`, erişim 13 Aralık 2026. Ember yıllık serisinde kapanmış bir 2026 katsayısı yoktur; Kasım ve Aralık bu dosyada yer almaz, bu yüzden değer tam yıl değildir. Türkiye resmi raporlama katsayısı diye sunulmaz. Colab Tesla T4'ün Türkiye şebekesinden beslendiği iddia edilmez. Google veri merkezinin konumu bu depoda kayıtlı değildir.

Varsayımsal hesap: kg CO₂e = kWh × 369,709 / 1000.

| Aşama | Wh | kg CO₂e (varsayım) |
|---|---:|---:|
| Arama (EfficientNetB0, 13 deney) | 11,61 | 0,00429 |
| VGG16 final | 2,42 | 0,00089 |
| EfficientNetB0 final | 1,52 | 0,00056 |
| ResNet50 final | 1,48 | 0,00055 |
| MobileNetV2 final | 0,92 | 0,00034 |
| Toplam | 17,95 | 0,00664 |

Yeni çapraz doğrulama CPU'da koştuğu için bu tabloya eklenmez. Ayrı süre kaydı `results/cross_validation/` altındadır. GPU eğitim enerjisi bu yeni koşular için ölçülemez; ölçülmüş gibi yazılmaz.

CodeCarbon kullanılmamıştır. Mevcut GPU güç × süre hesabı, ölçtüğü sınır (yalnızca GPU, veri merkezi konumundan bağımsız joule) içinde yeterlidir. Eksik olan, işlemci ve soğutmanın ölçülmemesi ile elektriğin karbon katsayısının konumunun bilinmemesidir. Bunlar katsayı uydurarak kapatılmamıştır.

## 15. Model seçimi: başarı ve karbon

Seçilen model EfficientNetB0'dır. Seçim test skoruna bakılarak yapılmamıştır; test yalnız raporlama içindir.

| Model | Doğrulama macro F1 | 5-fold macro F1 | Test macro F1 | Final GPU Wh | kg CO₂e | Dosya |
|---|---:|---:|---:|---:|---:|---:|
| EfficientNetB0 | 0,729 | 0,746 ± 0,028 | 0,718 | 1,52 | 0,00056 | 29 MB |
| ResNet50 | 0,678 | 0,685 ± 0,048 | 0,651 | 1,48 | 0,00055 | 211 MB |
| MobileNetV2 | 0,572 | 0,647 ± 0,035 | 0,653 | 0,92 | 0,00034 | 10 MB |
| VGG16 | 0,688 | 0,627 ± 0,041 | 0,625 | 2,42 | 0,00089 | 116 MB |

1. Doğrulamada ve test dışındaki 5-fold'da en yüksek ve en kararlı skor EfficientNetB0'dadır.
2. Enerji maliyeti ek bir yük getirmez: ResNet50 ile neredeyse aynıdır, VGG16'dan %37 azdır. MobileNetV2'ye göre fazlası 0,60 Wh ≈ 0,22 g CO₂e'dir.
3. VGG16 hem en çok enerjiyi harcamış hem en düşük skoru almıştır. ResNet50 aynı enerjiyle daha düşük skor ve en büyük dosyayı verir.
4. MobileNetV2 en düşük enerjiyle 10 MB `.tflite` çıktısı verir; telefonda çalışacak sürüm gerekiyorsa tercih edilir. Test edilen sürümü ince ayarsızdır.
5. Toplam enerjinin %65'i (11,61 / 17,95 Wh) hiperparametre aramasındadır. Modeller arası final eğitim farkı 1,5 Wh'i geçmez. Karbon bu ölçekte birincil değil, başarıda farkı kesin olmayan modeller arasında ikinci ölçüttür.
6. Testte EfficientNetB0'ın üstünlüğü istatistiksel olarak anlamlı değildir (McNemar p 0,38–0,71, bootstrap aralıkları örtüşür). Seçim, doğrulama ve 5-fold'un aynı yönü göstermesine dayanır.

## 16. Sonuç ve sonraki iş

Küçük ve dengesiz bir saha kümesinde dört aktarım ağının test farkı, nokta tahmininde EfficientNetB0 lehinedir ve istatistiksel olarak kapanmamıştır. Glass ve Metal destekleri düşüktür. Artırma, seçilmiş üçlü tarifte kapalıdır; bu, aramanın küçük doğrulama kümesine uymasının sonucu olabilir ve artırılmış bir tarifin daha kötü genelleyeceği anlamına gelmez. MobileNetV2 ayrı bir tarifle eğitildiği için dört ağın farkı yalnız mimariye ait değildir.

Sonraki iş, iç içe doğrulama, olasılık vektörleri saklanmış tek bir hold-out tekrarı, tesis bandında yeni görüntüler ve ölçülmüş işlemci enerjisi olmalıdır. Test skoruna bakarak yeni hiperparametre seçilmemelidir.

## Kaynaklar

- Alves, J. M. de L. (2026). *Recyclable Waste Image Dataset* (Version 1). Mendeley Data. https://doi.org/10.17632/h5pxbsdz4m.1
- Buda, M., Maki, A., & Mazurowski, M. A. (2018). A systematic study of the class imbalance problem in convolutional neural networks. *Neural Networks, 106*, 249–259.
- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273–297.
- Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. In *CVPR*.
- Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation, 10*(7), 1895–1923.
- Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *The Annals of Statistics, 7*(1), 1–26.
- Ember. Monthly electricity data. Türkiye, total generation, January–October 2026, generation-weighted intensity 369.709 gCO₂e/kWh (111.759 MtCO₂e / 302.289 TWh). https://files.ember-energy.org/public-downloads/generation/outputs/release_generation_monthly_global.csv (erişim 13 Aralık 2026). Tam yıl değildir.
- Fotovvatikhah, F., Ahmedy, I., Noor, R. M., & Munir, M. U. (2025). A systematic review of AI-based techniques for automated waste classification. *Sensors, 25*(10), 3181. https://doi.org/10.3390/s25103181
- He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *CVPR*.
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *ICLR*.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika, 12*(2), 153–157.
- Pan, S. J., & Yang, Q. (2010). A survey on transfer learning. *IEEE Transactions on Knowledge and Data Engineering, 22*(10), 1345–1359.
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. In *CVPR*.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *ICCV*.
- Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data, 6*, 60.
- Simonyan, K., & Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. In *ICLR*.
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. In *ICML* (PMLR 97, pp. 6105–6114).
- Yang, M., & Thung, G. (2016). *Classification of trash for recyclability status* (CS229 project report). Stanford University.
- Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? In *NeurIPS*.
