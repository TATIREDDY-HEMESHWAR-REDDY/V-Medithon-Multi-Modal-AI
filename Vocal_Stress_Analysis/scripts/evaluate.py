import pandas as pd, numpy as np, onnxruntime as ort
df = pd.read_csv('data/processed/features.csv')
X = df.drop(columns=['file','label']).values.astype('float32')
y = df['label'].values.astype('float32')
sess = ort.InferenceSession('app/models/model_best.onnx', providers=['CPUExecutionProvider'])
inp = sess.get_inputs()[0].name; out = sess.get_outputs()[0].name
preds = sess.run([out], {inp: X})[0].flatten()
mae = np.mean(np.abs(preds - y))
print('MAE:', mae, 'Correlation:', np.corrcoef(preds,y)[0,1])
