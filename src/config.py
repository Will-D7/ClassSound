import os
from pathlib import Path

# Carpeta base del proyecto. Se puede cambiar con la variable CLASSSOUND_HOME
# (útil para pruebas o para guardar el dataset en otra unidad).
ROOT = Path(os.environ.get('CLASSSOUND_HOME') or Path(__file__).resolve().parents[1])
DATA = ROOT / 'dataset'
MODELS = ROOT / 'models'
RESULTS = ROOT / 'resultados'
SOUNDS = ['PALABRA', 'RISA', 'APLAUSO', 'SILBIDO', 'CHASQUIDO']
PEOPLE = ['PERSONA_1', 'PERSONA_2', 'PERSONA_3']
SR = 22050
SECONDS = 3
N_MELS = 128
SHAPE = (128, 130, 1)
for p in (DATA, MODELS, RESULTS):
    p.mkdir(parents=True, exist_ok=True)
