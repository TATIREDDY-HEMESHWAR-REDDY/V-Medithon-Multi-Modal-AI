import pandas as pd, joblib, os, numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

df = pd.read_csv('data/processed/features.csv')
X = df.drop(columns=['file','label']).values.astype('float32')
y = df['label'].values.astype('float32')
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = RandomForestRegressor(n_estimators=300, random_state=42)
model.fit(X_train,y_train)
print('Train R2', model.score(X_train,y_train), 'Test R2', model.score(X_test,y_test))
joblib.dump(model, 'app/models/rf_trained.pkl')
initial_type=[('float_input', FloatTensorType([None, X.shape[1]]))]
onx = convert_sklearn(model, initial_types=initial_type)
with open('app/models/model_best.onnx','wb') as f:
    f.write(onx.SerializeToString())
print('Saved ONNX model to app/models/model_best.onnx')
