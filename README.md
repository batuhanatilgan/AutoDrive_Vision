# AutoDrive Vision

Yapay zeka destekli sürüş destek sistemi simülasyonu. OpenCV ve YOLOv8 kullanarak gerçek zamanlı şerit tespiti ve nesne algılama yapar.

## Özellikler

- **Şerit Tespiti**: Canny edge detection ve Hough Transform ile şerit çizgilerini algılar
- **Şerit Takibi**: Temporal smoothing ile stabil şerit görüntüleme
- **Şeritten Sapma Uyarısı**: Araç şeritten çıktığında görsel uyarı
- **Nesne Algılama**: YOLOv8 ile araç, yaya ve bisiklet tespiti
- **Çarpışma Uyarısı**: Yaklaşan nesneler için mesafe tabanlı uyarı sistemi
- **HUD Dashboard**: FPS, mesafe, durum bilgileri

## Kurulum

```bash
# 1. Repoyu klonla
git clone https://github.com/KULLANICI_ADIN/AutoDrive_Vision.git
cd AutoDrive_Vision

# 2. Sanal ortam oluştur (önerilir)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Bağımlılıkları yükle
pip install -r requirements.txt
```

## Kullanım

```bash
python main.py
```

Video seçenekleri:
- `1` - Otoban sürüşü
- `2` - Şehir içi trafik

Çıkış için **ESC** tuşuna basın.

## Proje Yapısı

```
AutoDrive_Vision/
├── main.py                # Ana program
├── requirements.txt       # Python bağımlılıkları
├── yolov8n.pt            # YOLO model dosyası
├── src/
│   ├── lane_detector.py   # Şerit tespiti modülü
│   ├── object_detector.py # Nesne algılama (YOLO)
│   └── hud_display.py     # HUD arayüzü
└── assets/
    ├── highway_video.mp4  # Otoban test videosu
    └── city_video.mp4     # Şehir içi test videosu
```

## Teknolojiler

- Python 3.x
- OpenCV
- Ultralytics YOLOv8
- NumPy

## Lisans

MIT License
