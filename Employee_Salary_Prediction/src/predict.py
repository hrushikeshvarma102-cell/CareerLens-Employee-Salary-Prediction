import json
import joblib
import pandas as pd
import numpy as np
from src.common import MODELS
import keras
def load(): return (keras.models.load_model(MODELS/'salary_ann.keras',compile=False),joblib.load(MODELS/'preprocessor.joblib'),joblib.load(MODELS/'target_scaler.joblib'),json.loads((MODELS/'metadata.json').read_text()))
def predict(values,artifacts=None):
    model,prep,scaler,meta=artifacts or load(); x=pd.DataFrame([values],columns=meta['features']); pred=model.predict(prep.transform(x).astype('float32'),verbose=0); return float(scaler.inverse_transform(np.asarray(pred).reshape(-1,1))[0,0])
