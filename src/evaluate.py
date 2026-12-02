import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from tensorflow import keras
from .config import MODELS, RESULTS
from .dataset import load_arrays

def evaluate(task):
    labels=json.loads((MODELS/f'{task}_labels.json').read_text())
    model=keras.models.load_model(MODELS/f'{task}.keras')
    x,y=load_arrays(task,'test'); pred=model.predict(x,verbose=0).argmax(axis=1)
    report=classification_report(y,pred,labels=np.arange(len(labels)),target_names=labels,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(RESULTS/f'{task}_metricas.csv')
    fig,ax=plt.subplots(figsize=(8,6)); ConfusionMatrixDisplay.from_predictions(y,pred,labels=np.arange(len(labels)),display_labels=labels,ax=ax,xticks_rotation=35); fig.tight_layout(); fig.savefig(RESULTS/f'{task}_confusion.png'); plt.close(fig)
    h=pd.read_csv(RESULTS/f'{task}_historial.csv'); fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,k in zip(axes,['accuracy','loss']):
        ax.plot(h[k],label='Entrenamiento'); ax.plot(h['val_'+k],label='Validación'); ax.set_title(k); ax.set_xlabel('Época'); ax.legend()
    fig.tight_layout(); fig.savefig(RESULTS/f'{task}_curvas.png'); plt.close(fig)
    print(task,report['accuracy'])
if __name__=='__main__':
    for task in ['sonidos','hablantes']: evaluate(task)
