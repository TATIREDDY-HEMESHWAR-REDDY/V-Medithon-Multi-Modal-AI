Vocal_Tone_Stress - Full Demo Build (v2)
---------------------------------------

This package contains a synthesized demo dataset and the full pipeline.
On your machine, install required packages and run the scripts.

1) Create & activate venv
   python -m venv .venv
   .\.venv\Scripts\activate    # Windows
   source .venv/bin/activate     # macOS/Linux

2) Install dependencies
   pip install -r requirements.txt

3) Preprocess demo files (extract features)
   python scripts/preprocess.py

4) Train (optional) and produce ONNX
   python scripts/train.py

5) Evaluate
   python scripts/evaluate.py

6) Run inference on a file
   python infer.py --file data/raw/neutral_000.wav

7) Run live mic
   python run_mic.py

Notes:
- This environment (the builder) could not import librosa due to numpy version mismatch, so final dependencies are installed on your machine.
- The ONNX model included is a placeholder. Run training to create a real ONNX or download a pretrained model to app/models/model_best.onnx.
