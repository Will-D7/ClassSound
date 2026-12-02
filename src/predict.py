import json
from tensorflow import keras
from .config import MODELS

def load(task):
    return keras.models.load_model(MODELS/f'{task}.keras'),json.loads((MODELS/f'{task}_labels.json').read_text())

def predict(model_labels,x):
    model,labels=model_labels
    scores=model.predict(x[None,...],verbose=0)[0]
    return sorted(zip(labels,map(float,scores)),key=lambda p:p[1],reverse=True)
