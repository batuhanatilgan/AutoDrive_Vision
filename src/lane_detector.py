# Serit Tespiti Modulu
# Canny edge detection ve Hough Transform ile serit cizgilerini algila

import cv2
import numpy as np


class LaneDetector:
    """Gercek zamanli serit tespiti ve takibi"""
    
    def __init__(self):
        self.prev_left = None   # Onceki sol cizgi (smoothing icin)
        self.prev_right = None  # Onceki sag cizgi
        self.lane_departure = False  # Seritten sapma uyarisi
        
    def preprocess(self, image):
        """Goruntu on-isleme: kontrast artirma ve kenar tespiti"""
        height, width = image.shape[:2]
        roi_top = int(height * 0.5)
        road = image[roi_top:, :]
        
        # Gri tonlama ve kontrast artirma (CLAHE)
        gray = cv2.cvtColor(road, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Bulaniklastirma ve kenar tespiti
        blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        
        # Tam boyutlu maske olustur
        full = np.zeros((height, width), dtype=np.uint8)
        full[roi_top:, :] = edges
        return full

    def region_of_interest(self, image):
        """Ilgi bolgesi (ROI) maskesi - sadece yol alani"""
        height, width = image.shape[:2]
        
        polygon = np.array([
            [(int(width * 0.2), height),
             (int(width * 0.45), int(height * 0.6)),
             (int(width * 0.55), int(height * 0.6)),
             (int(width * 0.82), height)]
        ])
        
        mask = np.zeros_like(image)
        cv2.fillPoly(mask, polygon, 255)
        return cv2.bitwise_and(image, mask)

    def find_lanes(self, image, edges):
        """Hough Transform ile serit cizgilerini bul"""
        height, width = image.shape[:2]
        
        lines = cv2.HoughLinesP(edges, 2, np.pi/180, 25, 
                                minLineLength=30, maxLineGap=200)
        
        left_pts = []
        right_pts = []
        
        if lines is None:
            return None, None
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 == x1:
                continue
            
            slope = (y2 - y1) / (x2 - x1)
            
            # Cok yatay veya cok dik cizgileri filtrele
            if abs(slope) < 0.4 or abs(slope) > 2.5:
                continue
            
            cx = (x1 + x2) / 2
            mid = width / 2
            
            # Sol ve sag cizgileri ayir
            if slope < -0.4 and cx < mid * 0.85:
                left_pts.extend([(x1, y1), (x2, y2)])
            elif slope > 0.4 and cx > mid * 1.15:
                right_pts.extend([(x1, y1), (x2, y2)])
        
        left = self.fit_line(left_pts, height, width, 'left')
        right = self.fit_line(right_pts, height, width, 'right')
        return left, right

    def fit_line(self, points, height, width, side):
        """Noktalardan cizgi olustur (polyfit)"""
        if len(points) < 4:
            return None
        
        pts = np.array(points)
        try:
            coeffs = np.polyfit(pts[:, 1], pts[:, 0], 1)
        except:
            return None
        
        y1 = height
        y2 = int(height * 0.6)
        x1 = int(np.polyval(coeffs, y1))
        x2 = int(np.polyval(coeffs, y2))
        
        # Konum kontrolu - cizgilerin dogru tarafta olmasini sagla
        if side == 'left':
            if x1 > width * 0.48 or x2 > width * 0.5:
                return None
        else:
            if x1 < width * 0.52 or x2 < width * 0.5:
                return None
        
        x1 = max(0, min(width-1, x1))
        x2 = max(0, min(width-1, x2))
        return np.array([x1, y1, x2, y2])

    def smooth(self, curr, prev, alpha=0.35):
        """Cizgi titremesini azalt (temporal smoothing)"""
        if prev is None:
            return curr
        if curr is None:
            return prev
        return (alpha * curr + (1 - alpha) * prev).astype(int)

    def draw(self, image, left, right):
        """Serit cizgilerini ve dolgu alanini ciz"""
        if left is not None and right is not None:
            if left[0] < right[0] and left[2] < right[2]:
                overlay = image.copy()
                pts = np.array([
                    [left[0], left[1]], [left[2], left[3]],
                    [right[2], right[3]], [right[0], right[1]]
                ], np.int32)
                color = (0, 100, 255) if self.lane_departure else (0, 150, 0)
                cv2.fillPoly(overlay, [pts], color)
                cv2.addWeighted(overlay, 0.2, image, 0.8, 0, image)
        
        line_color = (0, 0, 255) if self.lane_departure else (0, 255, 0)
        if left is not None:
            cv2.line(image, (left[0], left[1]), (left[2], left[3]), line_color, 4)
        if right is not None:
            cv2.line(image, (right[0], right[1]), (right[2], right[3]), line_color, 4)
        return image

    def check_departure(self, width, left, right):
        """Seritten sapma kontrolu"""
        if left is None or right is None:
            return False
        center = width // 2
        lane_center = (left[0] + right[0]) // 2
        return abs(center - lane_center) > width * 0.1

    def process(self, frame):
        """Ana islem - her frame icin calistir"""
        height, width = frame.shape[:2]
        
        edges = self.preprocess(frame)
        masked = self.region_of_interest(edges)
        left, right = self.find_lanes(frame, masked)
        
        # Smoothing uygula
        left = self.smooth(left, self.prev_left)
        right = self.smooth(right, self.prev_right)
        
        # Cizgilerin kesismedigini kontrol et
        if left is not None and right is not None:
            if left[0] >= right[0] or left[2] >= right[2]:
                left, right = self.prev_left, self.prev_right
        
        self.prev_left = left
        self.prev_right = right
        self.lane_departure = self.check_departure(width, left, right)
        
        return self.draw(frame, left, right)