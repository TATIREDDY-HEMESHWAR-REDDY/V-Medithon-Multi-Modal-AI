import mediapipe as mp
import numpy as np

class MediaPipeFaceDetector:
    def __init__(self, min_detection_confidence: float = 0.6):
        self.fd = mp.solutions.face_detection.FaceDetection(model_selection=0,
                                                            min_detection_confidence=min_detection_confidence)

    def detect(self, frame_bgr):
        # Returns a list of normalized bboxes [x1,y1,x2,y2] in pixel coordinates
        h, w = frame_bgr.shape[:2]
        results = self.fd.process(frame_bgr[:, :, ::-1])  # convert BGR->RGB internally by reversing channels
        boxes = []
        if results.detections:
            for d in results.detections:
                bb = d.location_data.relative_bounding_box
                x1 = int(max(0, bb.xmin) * w)
                y1 = int(max(0, bb.ymin) * h)
                x2 = int(min(1.0, bb.xmin + bb.width) * w)
                y2 = int(min(1.0, bb.ymin + bb.height) * h)
                # Add margin
                dx = int(0.15 * (x2 - x1))
                dy = int(0.20 * (y2 - y1))
                x1 = max(0, x1 - dx); y1 = max(0, y1 - dy)
                x2 = min(w, x2 + dx); y2 = min(h, y2 + dy)
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2, y2, float(d.score[0])))
        return boxes
