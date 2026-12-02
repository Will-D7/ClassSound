"""Prueba de humo: genera audios sintéticos y recorre todo el flujo
(guardar -> entrenar -> evaluar -> predecir) en una carpeta temporal.
Los números NO son resultados reales; solo comprueban que el flujo funciona.

Uso:  python tests/smoke_test.py
"""
import io, os, sys, tempfile
from pathlib import Path

tmp = tempfile.mkdtemp(prefix='classsound_')
os.environ['CLASSSOUND_HOME'] = tmp
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
from src.config import PEOPLE, SOUNDS, SR
from src.dataset import save_audio
from src import train as T, evaluate as E
from src.preprocessing import features
from src.predict import load, predict

rng = np.random.default_rng(0)

def clip(sound, person):
    f0 = [110, 170, 230][person]
    t = np.arange(int(SR * rng.uniform(0.8, 2.2))) / SR
    if sound == 'PALABRA':
        y = sum(np.sin(2*np.pi*f0*k*t)/k for k in range(1, 12)) * (0.5 + 0.5*np.sin(2*np.pi*3*t))
    elif sound == 'RISA':
        y = np.sin(2*np.pi*(300+person*30)*t) * (np.sin(2*np.pi*6*t) > 0) + 0.2*rng.standard_normal(len(t))
    elif sound == 'APLAUSO':
        y = rng.standard_normal(len(t)) * (rng.random(len(t)) > 0.9)
    elif sound == 'SILBIDO':
        y = np.sin(2*np.pi*(2000+rng.uniform(-200, 200))*t)
    else:
        y = np.zeros(len(t)); y[:200] = rng.standard_normal(200)*np.exp(-np.arange(200)/30); y = y[:int(SR*.3)]
    return (0.5*y/np.max(np.abs(y)) + 0.01*rng.standard_normal(len(y))).astype('float32')

plan = {'train': ['s1', 's2', 's3', 's4'], 'val': ['s5'], 'test': ['s6']}
for split, sessions in plan.items():
    for s in sessions:
        for pi, p in enumerate(PEOPLE):
            for snd in SOUNDS:
                for _ in range(3):
                    b = io.BytesIO(); sf.write(b, clip(snd, pi), SR, format='WAV')
                    save_audio(b.getvalue(), p, snd, s, split)

for task in ('sonidos', 'hablantes'):
    T.train(task, 2)
    E.evaluate(task)

x = features(io.BytesIO((lambda b: (sf.write(b, clip('SILBIDO', 0), SR, format='WAV'), b.getvalue())[1])(io.BytesIO())))
print('Predicción de ejemplo:', predict(load('sonidos'), x)[:2])
print('OK: flujo completo funciona en', sys.platform, '- carpeta temporal:', tmp)
