import cv2
import mediapipe as mp
import numpy as np

class FaceAligner:
    def __init__(self):
        self.mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=False,
                                                    max_num_faces=1,
                                                    refine_landmarks=True,
                                                    min_detection_confidence=0.6,
                                                    min_tracking_confidence=0.5)

    def align(self, frame_bgr, bbox):
        x1,y1,x2,y2,_ = bbox
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return frame_bgr, (x1,y1,x2,y2)
        h, w = frame_bgr.shape[:2]
        # Run FaceMesh on the whole frame to be robust to tight crops
        res = self.mesh.process(frame_bgr[:, :, ::-1])
        if not res.multi_face_landmarks:
            return frame_bgr, (x1,y1,x2,y2)
        # Use eyes landmarks to compute rotation
        lm = res.multi_face_landmarks[0]
        def pt(idx):
            return np.array([lm.landmark[idx].x * w, lm.landmark[idx].y * h], dtype=np.float32)
        # MP indices for eyes: roughly 33 (right eye), 263 (left eye)
        left = pt(263); right = pt(33)
        eye_vec = left - right
        angle = np.degrees(np.arctan2(eye_vec[1], eye_vec[0]))
        # Rotate image to make eyes horizontal
        center = ((x1+x2)//2, (y1+y2)//2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(frame_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        # Recompute crop from rotated
        rcrop = rotated[y1:y2, x1:x2]
        if rcrop.size == 0:
            rcrop = crop
        return rotated, (x1,y1,x2,y2)
