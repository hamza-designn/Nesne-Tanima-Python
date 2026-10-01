import cv2
from ultralytics import YOLO

# 1. Modeli Yükle
model = YOLO("yolov8m.pt") 

# 2. Kamerayı Başlat
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

print("Kamera açılıyor... Çıkmak için 'q' tuşuna basın.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Kameradan görüntü alınamadı!")
        break

    # 3. YOLO ile Görüntü Üzerinde Tahmin Yap
    # conf=0.5: Sadece %30 ve üzeri emin olduğu nesneleri göster
    # imgsz değerini 320 yaparak optimizasyon sağlandı
    results = model(frame, conf=0.3, imgsz=320)

    annotated_frame = results[0].plot()

    # Ekranda o an kaç nesne bulunduğunu hesapla ve göster
    nesne_sayisi = len(results[0].boxes)
    cv2.putText(annotated_frame, f"Tespit Edilen Nesne: {nesne_sayisi}", (10, 50), 
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # 5. Sonucu Ekranda Göster
    cv2.imshow("YOLOv8 Gercek Zamanli Tanima", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()