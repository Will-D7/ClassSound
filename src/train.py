import argparse, json
import pandas as pd
from tensorflow import keras
from .config import MODELS, RESULTS, PEOPLE, SOUNDS
from .dataset import load_arrays
from .modelo import crear_modelo

def train(task, epochs):
    keras.utils.set_random_seed(42)
    labels=SOUNDS if task=='sonidos' else PEOPLE
    x,y=load_arrays(task,'train'); xv,yv=load_arrays(task,'val')
    model=crear_modelo(len(labels))
    h=model.fit(x,y,validation_data=(xv,yv),epochs=epochs,batch_size=32,callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=5,restore_best_weights=True)])
    model.save(MODELS/f'{task}.keras')
    (MODELS/f'{task}_labels.json').write_text(json.dumps(labels))
    pd.DataFrame(h.history).to_csv(RESULTS/f'{task}_historial.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=50); p.add_argument('--task',choices=['sonidos','hablantes','ambos'],default='ambos'); a=p.parse_args()
    for task in (['sonidos','hablantes'] if a.task=='ambos' else [a.task]): train(task,a.epochs)
