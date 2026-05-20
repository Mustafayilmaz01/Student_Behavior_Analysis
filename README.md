# 🎓 ClassroomAI — Profesyonel Sınıf Analiz Sistemi

Yapay zeka destekli, gerçek zamanlı sınıf davranış analiz sistemi.

---

## 🚀 Özellikler

| Özellik | Açıklama |
|---|---|
| 😴 **Uyuma Tespiti** | EAR (Eye Aspect Ratio) + Baş açısı (pitch) ile uyuyan öğrenci tespiti |
| 🙋 **El Kaldırma** | MediaPipe Pose ile bilek-omuz konum analizi |
| 👀 **Farklı Yöne Bakma** | solvePnP ile 3D kafa yaw açısı hesabı |
| 📹 **Canlı Kamera** | Gerçek zamanlı webcam analizi |
| 🎬 **Demo Video** | MP4/AVI/MOV video yükleme ve işleme |
| 🖼️ **Demo Görüntü** | Tek fotoğraf analizi |
| 📊 **Arşiv** | Tüm sonuçlar, JSON istatistikler, indirme |

---

## 📁 Proje Yapısı

```
classroom_monitor/
├── app.py                          # Ana Streamlit uygulaması
├── requirements.txt                # Python bağımlılıkları
├── run.sh                          # Başlatma scripti
├── .streamlit/
│   └── config.toml                 # Streamlit tema ayarları
├── utils/
│   ├── __init__.py
│   └── detector.py                 # Ana AI tespit motoru
├── demo_processor/
│   ├── process_video.py            # CLI video işleyici
│   └── generate_demo.py            # Sentetik demo video üretici
└── outputs/
    └── demo_results/               # İşlenmiş çıktılar
```

---

## ⚙️ Kurulum & Çalıştırma

### 1. Gereksinimler
```bash
Python >= 3.9
pip install -r requirements.txt
```

### 2. Streamlit Arayüzü Başlat
```bash
bash run.sh
# veya
streamlit run app.py
```

### 3. CLI ile Video İşle
```bash
python demo_processor/process_video.py \
    --input sinif_video.mp4 \
    --output-dir outputs/demo_results
```

### 4. Demo Video Oluştur
```bash
python demo_processor/generate_demo.py
```

---

## 🧠 Algoritma Detayları

### Uyuma Tespiti
- **EAR (Eye Aspect Ratio)**: `(A + B) / (2 * C)` — göz landmarkları mesafe oranı
- **Eşik**: EAR < 0.22 **VE/VEYA** baş pitch açısı > 20°
- **Stabilizasyon**: 10 ardışık frame koşulu (yanlış pozitifi önler)

### El Kaldırma Tespiti  
- MediaPipe Pose: bilek (wrist) landmark'ı
- Koşul: `wrist.y < shoulder.y - ratio` (omuz üstünde)
- Dirsek pozisyonu doğrulaması ile hassasiyet artırma

### Farklı Yöne Bakma Tespiti
- **solvePnP**: 6 yüz noktasından 3D kafa orientasyonu
- **Yaw açısı** > 25° = farklı yöne bakıyor
- Hem sol hem sağ sapma tespit edilir

---

## 🎛️ Ayarlanabilir Parametreler

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| EAR Eşiği | 0.22 | Göz açıklık oranı — düşük = hassas |
| Baş Pitch | 20° | Öne eğim açısı |
| Baş Yaw | 25° | Yana dönme açısı |
| El Yükseklik | 0.35 | Omuz üstü oran |
| Frame Atlama | 3 | Demo video hız/kalite tradeoff |

---

## 📤 Çıktılar

- **Analiz Videosu**: Anotasyonlu MP4, HUD paneli
- **Özet Görüntüsü**: Grafik + istatistik kartlar
- **JSON Raporu**: Zaman serisi, tüm metrikler

---

## 🛠️ Teknoloji

- **MediaPipe** — Yüz mesh, pose, el tespiti
- **OpenCV** — Video işleme, görselleştirme
- **Streamlit** — Web arayüzü
- **NumPy** — Nümerik hesaplamalar

---

*ClassroomAI v2.0 — Eğitim teknolojisi için yapay zeka*
