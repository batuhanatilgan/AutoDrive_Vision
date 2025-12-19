# HUD Display Modulu
# Dashboard paneli ve uyari mesajlari

import cv2
import time


class HUDDisplay:
    """Ekran ustu bilgi paneli (Head-Up Display)"""
    
    def __init__(self):
        self.start_time = time.time()
        self.frame_count = 0
        self.fps = 0
        self.last_fps_time = time.time()

    def update_fps(self):
        """FPS hesapla"""
        self.frame_count += 1
        current_time = time.time()
        
        if current_time - self.last_fps_time >= 1.0:
            self.fps = self.frame_count
            self.frame_count = 0
            self.last_fps_time = current_time

    def draw_dashboard(self, frame, lane_detector, object_detector):
        """Ana dashboard panelini ciz"""
        self.update_fps()
        height, width = frame.shape[:2]
        
        # Panel arka plani
        overlay = frame.copy()
        cv2.rectangle(overlay, (20, 20), (270, 280), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Baslik
        cv2.putText(frame, "AUTODRIVE VISION", (30, 55), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 200, 255), 2)
        
        # FPS
        fps_color = (0, 255, 0) if self.fps > 20 else (0, 165, 255)
        cv2.putText(frame, f"FPS: {self.fps}", (30, 95), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2)
        
        # Serit durumu
        lane_status = "OK" if not lane_detector.lane_departure else "SAPMA!"
        lane_color = (0, 255, 0) if not lane_detector.lane_departure else (0, 0, 255)
        cv2.putText(frame, f"Serit: {lane_status}", (30, 125), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, lane_color, 2)
        
        # En yakin mesafe
        if object_detector.closest_distance < 999:
            dist_text = f"Mesafe: {object_detector.closest_distance}m"
            dist_color = (0, 255, 0) if object_detector.closest_distance > 15 else (0, 165, 255)
        else:
            dist_text = "Mesafe: --"
            dist_color = (150, 150, 150)
        cv2.putText(frame, dist_text, (30, 155), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, dist_color, 2)
        
        # Genel durum
        if object_detector.collision_warning:
            status = "TEHLIKE!"
            status_color = (0, 0, 255)
        else:
            status = "Guvenli"
            status_color = (0, 255, 0)
        cv2.putText(frame, f"Durum: {status}", (30, 195), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # Sure
        elapsed = int(time.time() - self.start_time)
        mins, secs = divmod(elapsed, 60)
        cv2.putText(frame, f"Sure: {mins:02d}:{secs:02d}", (30, 250), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        # Uyari mesajlari
        if object_detector.collision_warning:
            self.draw_warning(frame, "!! CARPMA TEHLIKESI !!")
        elif lane_detector.lane_departure:
            self.draw_warning(frame, "! SERITTEN SAPMA !")
        
        return frame

    def draw_warning(self, frame, text):
        """Buyuk uyari mesaji goster"""
        height, width = frame.shape[:2]
        
        # Yari saydam kirmizi arka plan
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 80), (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        
        # Uyari metni
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.2, 2)[0]
        text_x = (width - text_size[0]) // 2
        cv2.putText(frame, text, (text_x, 55), 
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)
