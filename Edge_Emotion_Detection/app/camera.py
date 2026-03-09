import cv2
import yaml
import time
from pathlib import Path
from app.detectors.mediapipe_detector import MediaPipeFaceDetector
from app.models.ferplus_onnx import EmotionFERPlusONNX
from app.utils.face_align import FaceAligner
from app.utils.scoring import compute_scalar_score, EMASmoother

def load_config(path="configs/config.yaml"):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def draw_bar(img, x, y, w, h, score):
    # simple HUD
    cv2.rectangle(img, (x, y), (x+w, y+h), (50,50,50), 2)
    filled = int(w * (score/10.0))
    cv2.rectangle(img, (x, y+h), (x+filled, y+h+18), (0,200,0), -1)
    cv2.putText(img, f"Score: {score:.2f}", (x, y+h+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)

def run_camera():
    cfg = load_config()
    cap = cv2.VideoCapture(cfg.get('camera_index', 0))
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera. Try a different index in configs/config.yaml")
    detector = MediaPipeFaceDetector(min_detection_confidence=cfg.get('confidence_threshold', 0.6))
    aligner = FaceAligner() if cfg.get('use_face_alignment', True) else None
    model = EmotionFERPlusONNX(model_path=cfg['model']['path'], provider=cfg.get('execution_provider','auto'))
    labels = cfg['model']['labels']
    weights = cfg['score']['weights']
    smoother = EMASmoother(alpha=cfg['score'].get('smoothing_alpha', 0.15))

    while True:
        ok, frame = cap.read()
        if not ok: break
        boxes = detector.detect(frame)
        if boxes:
            # take highest confidence face
            boxes.sort(key=lambda b: b[4], reverse=True)
            x1,y1,x2,y2,conf = boxes[0]
            proc_frame = frame
            if aligner:
                proc_frame, (x1,y1,x2,y2) = aligner.align(frame, boxes[0])
            face = proc_frame[y1:y2, x1:x2]
            if face.size != 0:
                probs = model.infer(face)
                # draw emotions top-3
                top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
                y0 = max(20, y1 - 10)
                for i,(lab,p) in enumerate(top):
                    cv2.putText(proc_frame, f"{lab}: {p*100:.1f}%", (x1, y0 - 18*i), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0,0,0), 3, cv2.LINE_AA)
                    cv2.putText(proc_frame, f"{lab}: {p*100:.1f}%", (x1, y0 - 18*i), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255,255,255), 1, cv2.LINE_AA)
                # scalar score
                scalar = compute_scalar_score(probs, weights)
                smooth_scalar = smoother.step(scalar)
                # draw box
                cv2.rectangle(proc_frame, (x1,y1), (x2,y2), (0,255,0), 2)
                # HUD bar
                draw_bar(proc_frame, x1, y2+8, max(120, (x2-x1)), 0, smooth_scalar)
                # display numeric
                cv2.putText(proc_frame, f"Facial_Expression_Score: {smooth_scalar:.9f}", (10, proc_frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 3, cv2.LINE_AA)
                cv2.putText(proc_frame, f"Facial_Expression_Score: {smooth_scalar:.9f}", (10, proc_frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,0), 2, cv2.LINE_AA)
            frame = proc_frame
        cv2.imshow('Facial Recognition Camera (Edge AI - FER+ ONNX)', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_camera()
