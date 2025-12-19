# Ana program - AutoDrive Vision sistemi
# Video secimi, modulleri baslat, ana donguyu calistir

import cv2
import os
from src.lane_detector import LaneDetector
from src.object_detector import ObjectDetector
from src.hud_display import HUDDisplay

# Video dosyalari
VIDEOS = {
    "1": "assets/highway_video.mp4",  # Otoban
    "2": "assets/city_video.mp4",     # Sehir ici
}

WINDOW_NAME = "AutoDrive"


def select_video():
    """Video secim menusu"""
    print("\n=== AutoDrive Vision ===")
    print("Video secin:")
    print("  1 - Otoban")
    print("  2 - Sehir ici")
    print("  Enter - Varsayilan (1)")
    
    choice = input("\nSeciminiz: ").strip()
    if choice == "":
        choice = "1"
    
    if choice in VIDEOS and os.path.exists(VIDEOS[choice]):
        return VIDEOS[choice]
    return VIDEOS["1"]


def main():
    """Ana program dongusu"""
    video_path = select_video()
    
    if not os.path.exists(video_path):
        print(f"HATA: Video bulunamadi -> {video_path}")
        return
    
    print(f"\nVideo: {video_path}")
    
    # Video ve modulleri baslat
    cap = cv2.VideoCapture(video_path)
    lane_detector = LaneDetector()
    object_detector = ObjectDetector()
    hud = HUDDisplay()
    
    print("AutoDrive Vision Baslatildi! (Cikis: ESC)")
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    
    # Ana islem dongusu
    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        
        # Sirayla tum islemleri uygula
        frame = lane_detector.process(frame)
        frame = object_detector.detect(frame)
        frame = hud.draw_dashboard(frame, lane_detector, object_detector)
        
        cv2.imshow(WINDOW_NAME, frame)
        
        if cv2.waitKey(1) & 0xFF == 27:
            break
    
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()