# Nesne Algilama Modulu
# YOLOv8 ile arac, yaya ve bisiklet tespiti

from ultralytics import YOLO
import cv2


class ObjectDetector:
    """YOLOv8 tabanli nesne algilama ve carpma uyarisi"""
    
    def __init__(self):
        print("YOLO Modeli Yukleniyor...")
        self.model = YOLO("yolov8n.pt")
        
        # Algilanacak siniflar
        self.vehicle_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck
        self.pedestrian_classes = [0, 1]     # person, bicycle
        self.classNames = self.model.names
        
        # Durum degiskenleri
        self.collision_warning = False
        self.pedestrian_warning = False
        self.closest_distance = 999

    def detect(self, frame):
        """Nesne tespiti ve uyari sistemi"""
        self.collision_warning = False
        self.pedestrian_warning = False
        self.closest_distance = 999
        
        height, width = frame.shape[:2]
        mid_x = width / 2
        
        # YOLO ile nesne tespiti
        results = self.model(frame, stream=True, verbose=False, conf=0.20)
        
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                
                # Sadece ilgili siniflari isle
                if cls not in self.vehicle_classes and cls not in self.pedestrian_classes:
                    continue
                    
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                box_width = x2 - x1
                box_height = y2 - y1
                
                # Kaput filtresi - sadece gercek kaputu engelle
                if y2 > height * 0.95 and x1 < width * 0.1 and x2 > width * 0.9:
                    continue
                
                is_pedestrian = cls in self.pedestrian_classes
                
                # Mesafe hesabi - yaya icin yukseklik, arac icin genislik
                if is_pedestrian:
                    distance = int(500 / max(box_height, 1))
                else:
                    distance = int(1000 / max(box_width, 1))
                distance = max(2, min(distance, 100))
                
                # Serit kontrolu - nesne bizim seridimizde mi?
                obj_center = (x1 + x2) / 2
                lane_left = mid_x - width * 0.17
                lane_right = mid_x + width * 0.17
                in_our_lane = lane_left < obj_center < lane_right
                
                if in_our_lane and distance < self.closest_distance:
                    self.closest_distance = distance
                
                # Renk belirleme - tehlike seviyesine gore
                if is_pedestrian:
                    if in_our_lane and distance < 12:
                        color = (255, 0, 255)  # Mor - yaya tehlikesi
                        self.pedestrian_warning = True
                        self.collision_warning = True
                    else:
                        color = (255, 150, 50)  # Turuncu - yaya
                else:
                    if in_our_lane and distance < 10:
                        color = (0, 0, 255)    # Kirmizi - tehlike
                        self.collision_warning = True
                    elif in_our_lane and distance < 25:
                        color = (0, 165, 255)  # Turuncu - dikkat
                    else:
                        color = (0, 255, 0)    # Yesil - guvenli
                
                # Kutu ciz
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Etiket ekle
                if distance < 60:
                    if cls == 0:
                        name = "YAYA"
                    elif cls == 1:
                        name = "BISIKLET"
                    else:
                        name = self.classNames[cls]
                    
                    label = f'{name} {distance}m'
                    t_size = cv2.getTextSize(label, 0, 0.5, 1)[0]
                    cv2.rectangle(frame, (x1, y1 - t_size[1] - 6), 
                                  (x1 + t_size[0], y1), color, -1)
                    cv2.putText(frame, label, (x1, y1 - 3), 0, 0.5, 
                                (255, 255, 255), 1)
        
        return frame