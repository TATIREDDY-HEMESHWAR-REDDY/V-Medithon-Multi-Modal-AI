from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn, yaml, io, cv2, numpy as np
from app.detectors.mediapipe_detector import MediaPipeFaceDetector
from app.models.ferplus_onnx import EmotionFERPlusONNX
from app.utils.face_align import FaceAligner
from app.utils.scoring import compute_scalar_score, EMASmoother

class InferenceConfig(BaseModel):
    return_topk: int = 3

def load_config(path="configs/config.yaml"):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

cfg = load_config()
detector = MediaPipeFaceDetector(min_detection_confidence=cfg.get('confidence_threshold', 0.6))
aligner = FaceAligner() if cfg.get('use_face_alignment', True) else None
model = EmotionFERPlusONNX(model_path=cfg['model']['path'], provider=cfg.get('execution_provider','auto'))
weights = cfg['score']['weights']
smoother = EMASmoother(alpha=cfg['score'].get('smoothing_alpha', 0.15))

app = FastAPI(title="Facial Recognition Camera - Expression API", version="1.0.0")

@app.post("/infer", response_class=JSONResponse)
async def infer(image: UploadFile = File(...), config: InferenceConfig = InferenceConfig()):
    data = await image.read()
    img_arr = np.frombuffer(data, np.uint8)
    frame = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
    boxes = detector.detect(frame)
    if not boxes:
        return JSONResponse({"error": "no_face_detected"}, status_code=200)
    boxes.sort(key=lambda b: b[4], reverse=True)
    x1,y1,x2,y2,_ = boxes[0]
    proc = frame
    if aligner:
        proc, (x1,y1,x2,y2) = aligner.align(frame, boxes[0])
    face = proc[y1:y2, x1:x2]
    probs = model.infer(face)
    scalar = compute_scalar_score(probs, weights)
    smooth = smoother.step(scalar)
    # build response
    topk = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:config.return_topk]
    return JSONResponse({
        "Facial_Expression_Score": round(smooth, 9),
        "emotions": {k: float(v) for k,v in probs.items()},
        "topk": [{"label": k, "prob": float(v)} for k,v in topk]
    })

if __name__ == "__main__":
    uvicorn.run(app, host=cfg['api']['host'], port=int(cfg['api']['port']))
