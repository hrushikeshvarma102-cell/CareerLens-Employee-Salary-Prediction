"""Train preprocessing on train only, select model on validation, evaluate on held-out test."""
import json
import numpy as np
import pandas as pd
import joblib
from src.common import *
import keras
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def metrics(y,p):
    mse=mean_squared_error(y,p); return dict(MAE=float(mean_absolute_error(y,p)),MSE=float(mse),RMSE=float(mse**.5),R2=float(r2_score(y,p)))
def train():
    keras.utils.set_random_seed(42); d=pd.read_csv(DATA); features=[c for c in FEATURES+['experience_level','work_year','remote_ratio'] if c in d]; x=d[features]; y=d[TARGET].to_numpy(); xtr,xt,ytr,yt=train_test_split(x,y,test_size=.2,random_state=42); xtr,xv,ytr,yv=train_test_split(xtr,ytr,test_size=.2,random_state=42)
    nums=[c for c in NUM if c in features]; cats=[c for c in features if c not in nums]; trans=[('categories',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore',sparse_output=False)),cats)]
    if nums: trans.append(('numeric',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),nums))
    prep=ColumnTransformer(trans); a=prep.fit_transform(xtr).astype('float32'); b=prep.transform(xv).astype('float32'); c=prep.transform(xt).astype('float32'); target=StandardScaler().fit(ytr.reshape(-1,1)); scale=lambda z:target.transform(z.reshape(-1,1)).ravel().astype('float32'); inv=lambda z:target.inverse_transform(np.asarray(z).reshape(-1,1)).ravel()
    configs=[([32],.003,64,'adam'),([64,32],.002,64,'adam'),([64,32,16],.001,32,'rmsprop')]; results=[]; best=None
    for layers,lr,batch,opt in configs:
        model=keras.Sequential([keras.Input(shape=(a.shape[1],))]+[keras.layers.Dense(n,activation='relu') for n in layers]+[keras.layers.Dense(1,activation='linear')]); model.compile(optimizer=keras.optimizers.Adam(lr) if opt=='adam' else keras.optimizers.RMSprop(lr),loss='mse',metrics=['mae']); h=model.fit(a,scale(ytr),validation_data=(b,scale(yv)),epochs=35,batch_size=batch,verbose=0,callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=4,restore_best_weights=True)]); score=metrics(yv,inv(model.predict(b,verbose=0)))['MAE']; row=dict(layers=str(layers),learning_rate=lr,batch_size=batch,optimizer=opt,validation_MAE=score,epochs=len(h.history['loss'])); results.append(row); print(row,flush=True)
        if best is None or score<best[0]: best=(score,model,h.history,row)
    _,model,h,config=best; pred=inv(model.predict(c,verbose=0)); result=metrics(yt,pred); model.save(MODELS/'salary_ann.keras'); joblib.dump(prep,MODELS/'preprocessor.joblib'); joblib.dump(target,MODELS/'target_scaler.joblib'); meta=dict(features=features,source=str(d.source.iloc[0]),rows=len(d),train=len(ytr),validation=len(yv),test=len(yt),metrics=result,mean_baseline=metrics(yt,np.full(len(yt),np.mean(ytr))),best_config=config,backend=keras.backend.backend(),options={f:sorted(d[f].dropna().astype(str).unique().tolist()) for f in cats},ranges={f:[float(d[f].min()),float(d[f].max())] for f in nums}); (MODELS/'metadata.json').write_text(json.dumps(meta,indent=2)); pd.DataFrame(results).to_csv(MODELS/'tuning.csv',index=False); pd.DataFrame(h).to_csv(MODELS/'history.csv',index=False); pd.DataFrame({'actual':yt,'predicted':pred}).to_csv(MODELS/'test_predictions.csv',index=False)
    fig,ax=plt.subplots(); ax.plot(h['loss'],label='Training'); ax.plot(h['val_loss'],label='Validation'); ax.set(xlabel='Epoch',ylabel='Scaled target MSE',title='ANN learning curves'); ax.legend(); fig.tight_layout(); fig.savefig(GRAPHS/'training_loss.png',dpi=140); plt.close(fig); print(result)
if __name__=='__main__': train()
