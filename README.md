<div align="center">

# 🧠 Brain Tumor Segmentation — U-Net & ResU-Net

**Çok kanallı MRI görüntülerinde (FLAIR · T1 · T1ce · T2) derin öğrenme ile beyin tümörü segmentasyonu**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-BraTS%202019%20%2F%202020-6A5ACD)
![GPU](https://img.shields.io/badge/Kaggle-2×%20Tesla%20T4-20BEFF?logo=kaggle&logoColor=white)

[![RES-WC U-Net on Kaggle](https://img.shields.io/badge/Kaggle-RES--WC%20U--Net-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/livanurmenge/unet-jaccard)
[![ResU-Net on Kaggle](https://img.shields.io/badge/Kaggle-ResU--Net-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/code/livanurmenge/res-unet-modeli-4-kanall-flair-t1-t1ce-t2)

<img src="assets/resunet_predictions.png" width="820" alt="ResU-Net tahmin örnekleri: FLAIR, T1ce, gerçek maske ve model tahmini">

<sub>ResU-Net: giriş kanalları (FLAIR, T1ce), uzman etiketli gerçek maske ve model tahmini (doğrulama seti)</sub>

</div>

## 📌 Proje Hakkında

Beyin tümörlerinin MRI üzerinde elle bölütlenmesi, uzman radyologlar için saatler süren ve gözlemciler arasında farklılık gösteren bir iştir. Bu proje, **BraTS** veri setindeki dört MRI modalitesini birlikte kullanarak tümör bölgelerini otomatik olarak bölütleyen iki U-Net tabanlı model içerir:

| | Model | Görev | Veri |
|---|---|---|---|
| 1 | **RES-WC U-Net** | 3 alt bölge: ödem, nekrotik/aktif olmayan çekirdek, aktif (enhancing) tümör | BraTS 2020 |
| 2 | **ResU-Net** | Tüm tümör (ikili segmentasyon) | BraTS 2019 + 2020 |

Çalışma, TÜBİTAK 2209-A desteğiyle yürütülen *"Manyetik Rezonans Görüntüleme Tabanlı Beyin Tümörü Segmentasyonunda U-Net Mimarilerinin ve Derin Öğrenme Yaklaşımlarının Derinlemesine Analizi"* başlıklı araştırma projesinde geliştirdiğim U-Net ve ResU-Net deneylerini içerir.

> *English:* Brain tumor segmentation on multi-modal MRI (BraTS 2019/2020) with two TensorFlow/Keras models: a RES-WC U-Net (residual extended skips + wide-context dilated bridge) for 3-class sub-region segmentation, and a residual U-Net for whole-tumor segmentation. Trained on Kaggle with 2× Tesla T4 using `MirroredStrategy`.

## 📊 Sonuçlar

| Model | Görev | Dice (DSC) | Jaccard (IoU) | Loss |
|---|---|:---:|:---:|:---:|
| RES-WC U-Net | 3 alt bölge | **0.775** | **0.633** | 0.144 |
| ResU-Net | Tüm tümör | **0.951** | — | 0.098 |

<sub>Skorlar doğrulama setine aittir (verinin %20'si). İki model farklı görevleri çözdüğü için doğrudan karşılaştırılamaz: üç alt bölgeyi ayrı ayrı bölütlemek, tüm tümörü tek maske olarak bölütlemekten belirgin şekilde daha zordur.</sub>

## 🔬 Model 1 — RES-WC U-Net (Çok Sınıflı)

📓 [`notebooks/01_res_wc_unet_multiclass.ipynb`](notebooks/01_res_wc_unet_multiclass.ipynb)

Klasik U-Net'e iki modül eklenmiş bir mimari:

- **Wide Context (WC) bloğu:** Darboğazda dilatasyon oranları 1, 2 ve 3 olan paralel konvolüsyonlar. Modelin farklı büyüklükteki tümörleri görebilmesi için alıcı alanı (receptive field) genişletir.
- **Residual Extended Skip (RES):** Skip bağlantılarına eklenen residual bloklar. Encoder'dan decoder'a giden özellikleri, birleştirmeden önce zenginleştirir.

```
Giriş (128×128×4) ─► Conv×2 [64] ─► Pool ─► Conv×2 [128] ─► Pool ─► WC Bloğu [256]
                         │                     │                          │
                       RES [64]             RES [128]                     ▼
                         └──────► Concat ◄─────┴──────── Concat ◄──── UpConv
                                    │
                               Çıkış (128×128×3, sigmoid)
```

| Ayar | Değer |
|---|---|
| Kayıp fonksiyonu | **Focal Tversky** (α=0.7, β=0.3, γ=4/3) + Binary Cross-Entropy: küçük tümör bölgelerinin gözden kaçmasını azaltmak için |
| Ön işleme | Z-score normalizasyon (beyin dokusu üzerinde), 128×128'e yeniden boyutlandırma |
| Kesit seçimi | Her hastadan 4 aksiyel kesit (60, 75, 90, 105); tümör içermeyen kesitler atıldı (toplam 1.170 kesit) |
| Veri artırma | Yatay / dikey çevirme (yalnızca eğitim seti) |
| Eğitim | Adam (lr=1e-4), batch 64, EarlyStopping (15) + ReduceLROnPlateau, 94 epoch |

<p align="center"><img src="assets/res_wc_unet_training.png" width="820" alt="RES-WC U-Net eğitim eğrileri"></p>

## 🔬 Model 2 — ResU-Net (Tüm Tümör)

📓 [`notebooks/02_resunet_whole_tumor.ipynb`](notebooks/02_resunet_whole_tumor.ipynb)

U-Net'in her konvolüsyon bloğu, **pre-activation residual blok** (BN → ReLU → Conv, kısayol bağlantılı) ile değiştirildi. Residual bağlantılar gradyan akışını iyileştirir ve daha kararlı bir eğitim sağlar.

| Ayar | Değer |
|---|---|
| Mimari | Encoder 32 → 64 → 128, köprü 256, UpSampling + skip bağlantılı decoder |
| Kayıp fonksiyonu | Dice loss |
| Veri | BraTS 2019 + 2020, **hasta bazlı** 80/20 ayrım (563 eğitim / 141 doğrulama taraması) |
| Ön işleme | Kanal bazlı max normalizasyon; 50 pikselden fazla tümör içeren tüm aksiyel kesitler |
| Veri hattı | `tf.data` generator ile diskten akış (tüm hacmi RAM'e yüklemeden) |
| Eğitim | Adam (lr=1e-4 → 5e-5), batch 64, 50 epoch, 2× T4 `MirroredStrategy` |

<p align="center"><img src="assets/resunet_training.png" width="820" alt="ResU-Net eğitim analizi: loss, accuracy, Dice ve learning rate"></p>

## ▶️ Çalıştırma

**Kaggle'da (önerilen):** Yukarıdaki Kaggle rozetlerinden notebook'u açıp *Copy & Edit* deyin. Accelerator olarak **GPU T4 ×2** seçin ve şu veri setlerini ekleyin:

- [BraTS 2020 Training & Validation](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation)
- [BraTS 2019](https://www.kaggle.com/datasets/aryashah2k/brain-tumor-segmentation-brats-2019) (yalnızca ResU-Net için)

**Yerelde:**

```bash
git clone https://github.com/livamenges/brain-tumor-segmentation-unet.git
cd brain-tumor-segmentation-unet
pip install -r requirements.txt
jupyter notebook notebooks/
```

Notebook'lardaki veri yollarını (`/kaggle/input/...`) kendi BraTS klasörünüze göre güncelleyin. Veri seti lisansı gereği BraTS verisi bu repoda paylaşılmaz.

## ⚠️ Sınırlamalar ve Sonraki Adımlar

- Doğrulama seti model seçiminde (checkpoint / early stopping) de kullanıldı. Ayrı bir test seti henüz yok.
- RES-WC U-Net'te ayrım kesit bazlı yapıldı. Aynı hastanın kesitleri hem eğitim hem doğrulama setinde olabilir.
- BraTS 2020, BraTS 2019 vakalarının büyük kısmını içeriyor. İki sürümün birleştirildiği ResU-Net deneyinde aynı hasta iki sette birden yer alabilir, bu yüzden skor iyimser olabilir.
- Metrikler 2D kesitler üzerinde ve yalnızca tümör içeren kesitlerde hesaplandı. BraTS'in standart değerlendirmesi 3D hacim üzerinde bölge bazlı (WT / TC / ET) yapılır.

**Planlanan:** hasta bazlı ve tekrarsız veri ayrımı, ayrı test seti, bölge bazlı 3D Dice / Hausdorff95 değerlendirmesi, BraTS 2021 ve 3D mimarilerle (nnU-Net, Swin UNETR) karşılaştırma.

## 🛠️ Teknolojiler

**Python** · **TensorFlow / Keras** · **NiBabel** (NIfTI okuma) · **NumPy** · **OpenCV** · **scikit-learn** · **Matplotlib** · **Kaggle (2× Tesla T4)**

## 👩‍💻 Geliştirici

**Livanur Mengeş**, Bilgisayar Mühendisi · Yapay Zekâ, Derin Öğrenme ve Bilgisayarlı Görü
[Kaggle](https://www.kaggle.com/livanurmenge) · [GitHub](https://github.com/livamenges)
