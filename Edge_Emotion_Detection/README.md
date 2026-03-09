# Best Edge AI Facial Recognition Camera (Facial Expressions, FER+ ONNX)

This is a **plug‑and‑play** project for **real‑time facial expression analysis** on the **edge**. It uses:
- **MediaPipe Face Detection** (fast, accurate on CPU) for face boxes.
- **FER+ (Emotion FERPlus) ONNX model** for expressions (8 classes) and converts them into a single **`Facial_Expression_Score` in [0,10]** for your LLM pipelines.
- Optional **face alignment** (via MediaPipe Face Mesh) for higher accuracy and stability.
- A **GUI webcam app** and a **FastAPI** server that returns clean JSON.

> You *do not* need to train anything. The setup script auto‑downloads the pre‑trained ONNX model and verifies its SHA256.

---

## 1) Quick Start

### A. Prerequisites
- **Python 3.10+**
- A webcam
- (Optional) **NVIDIA GPU** with CUDA — install `onnxruntime-gpu` instead of `onnxruntime` for extra speed.

### B. Install
```bash
# 1) Create a virtual environment (recommended)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2) Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3) Fetch the FER+ ONNX model (35 MB, SHA256 verified)
python scripts/setup_best_build.py
```

### C. Run the **webcam GUI**
```bash
python run_gui.py
```
- Press **`q`** to quit.
- The HUD shows the **top-3 emotions** and the **Facial_Expression_Score** (smoothed).

### D. Run the **HTTP API** (returns JSON)
```bash
python api/run_api.py
```
Send an image:
```bash
curl -X POST "http://127.0.0.1:8000/infer"      -F "image=@your_image.jpg"
```
Response:
```json
{
  "Facial_Expression_Score": 6.394205809,
  "emotions": {
    "neutral": 0.10, "happiness": 0.71, "surprise": 0.07,
    "sadness": 0.02, "anger": 0.02, "disgust": 0.01, "fear": 0.02, "contempt": 0.05
  },
  "topk": [
    {"label": "happiness", "prob": 0.71},
    {"label": "surprise", "prob": 0.07},
    {"label": "contempt", "prob": 0.05}
  ]
}
```

---

## 2) What makes this the **best build** (for accuracy on edge)?

- **FER+ ONNX** (official model zoo lineage): 8 emotions — `neutral, happiness, surprise, sadness, anger, disgust, fear, contempt`.
- **Smart pre‑processing**: grayscale + equalized histogram + (optional) **face alignment** via eye landmarks → boosts correctness on tilt/lighting.
- **Temporal smoothing** (EMA) → stable **`Facial_Expression_Score`** for streaming pipelines.
- **LLM-friendly**: returns a *single scalar* in `[0,10]` plus full emotion distribution.

If you have a GPU, set `execution_provider: "cuda"` in `configs/config.yaml` for more FPS.

---

## 3) Configuration (edit `configs/config.yaml`)

```yaml
camera_index: 0                  # which webcam to open
confidence_threshold: 0.6        # face detector confidence
use_face_alignment: true         # rotate faces level using eye landmarks
execution_provider: "auto"       # "auto" | "cuda" | "cpu"
model:
  kind: "ferplus_onnx"
  path: "models/emotion-ferplus-8.onnx"
  labels: ["neutral","happiness","surprise","sadness","anger","disgust","fear","contempt"]
score:
  weights: [5.0, 9.0, 8.0, 2.0, 1.5, 1.5, 1.2, 0.8]  # importance per class
  smoothing_alpha: 0.15          # EMA smoothing factor
api:
  host: "0.0.0.0"
  port: 8000
```

> You can tweak `score.weights` to calibrate how strongly each emotion affects the final scalar.
> The project clamps the final **`Facial_Expression_Score` to [0,10]** by design.

---

## 4) LLM pipeline integration

- Use the API’s JSON directly, or read the GUI’s printed score.
- The single field you asked for is present exactly as **`Facial_Expression_Score`** with full precision (9 decimals).
- You also get the full emotion distribution for richer prompting when needed.

**Example Prompt Stub**:
```
Given Facial_Expression_Score=<value> (0..10) and emotions=<dict>,
summarize the subject's mood in one sentence. If score>7, describe as highly positive;
if <3, describe as negative; otherwise neutral.
```

---

## 5) Troubleshooting

- **No camera found** → set `camera_index` in config (try 1, 2, ...).
- **Model not found** → run `python scripts/setup_best_build.py` again.
- **Slow FPS** → set `use_face_alignment: false`; switch `execution_provider: "cuda"` if you have an NVIDIA GPU.
- **M1/M2 Mac** → this build runs on CPU. For Metal acceleration, prefer `opencv-python-headless` + native ORT-MPS wheels (advanced).

---

## 6) Licenses & Attributions

- **FER+ model** © Microsoft Research, distributed via ONNX Model Zoo / Hugging Face.
- **ONNX Runtime** © Microsoft.
- **MediaPipe** © Google.
- See `licenses/NOTICE` for links.
