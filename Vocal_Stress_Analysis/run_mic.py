import sounddevice as sd, numpy as np, onnxruntime as ort, librosa, time
sess = ort.InferenceSession('app/models/model_best.onnx', providers=['CPUExecutionProvider'])
inp = sess.get_inputs()[0].name; out = sess.get_outputs()[0].name
sr=16000; block=sr; hop=int(sr*0.25); buf=np.zeros(0)
def feats_from_y(y, sr=16000):
    feats = {}
    try:
        f0, _, _ = librosa.pyin(y, fmin=50, fmax=500, sr=sr)
        f0 = f0[~np.isnan(f0)]
    except Exception:
        f0 = np.array([])
    feats['f0_median'] = float(np.median(f0)) if f0.size>0 else 0.0
    feats['f0_iqr'] = float(np.percentile(f0,75)-np.percentile(f0,25)) if f0.size>2 else 0.0
    if f0.size>3:
        diffs = np.abs(np.diff(f0))
        feats['jitter_local'] = float(np.mean(diffs)/(np.mean(f0)+1e-9))
    else:
        feats['jitter_local'] = 0.0
    env = librosa.feature.rms(y=y, frame_length=512, hop_length=256)[0]
    feats['shimmer_local'] = float(np.mean(np.abs(np.diff(env))/(np.mean(env)+1e-9))) if len(env)>3 else 0.0
    feats['hnr_db'] = float(10*np.log10((np.max(np.abs(y))+1e-9) / (np.mean(np.abs(y - librosa.effects.harmonic(y)))+1e-9)))
    feats['zcr'] = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    feats['centroid'] = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    feats['mfcc1_mean'] = float(np.mean(mfcc[0]))
    feats['mfcc_delta_mean'] = float(np.mean(librosa.feature.delta(mfcc)[0]))
    feats['rms_mean'] = float(np.mean(env))
    feats['duration'] = float(len(y)/sr)
    return feats

buf = np.zeros((0,), dtype=np.float32)
def callback(indata, frames, time_info, status):
    global buf
    if status:
        print(status)
    buf = np.concatenate([buf, indata[:,0]])
    while len(buf) >= block:
        y = buf[:block]; buf = buf[hop:]
        feats = feats_from_y(y, sr)
        X = np.array([[feats[c] for c in ['f0_median','f0_iqr','jitter_local','shimmer_local','hnr_db','zcr','centroid','mfcc1_mean','mfcc_delta_mean','rms_mean','duration']]], dtype=np.float32)
        pred = float(sess.run([out], {inp:X})[0][0][0])
        print(f'Vocal_Tone_Stress: {pred:.3f}')
with sd.InputStream(samplerate=sr, channels=1, blocksize=hop, callback=callback):
    print('Running mic... Ctrl+C to stop')
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
