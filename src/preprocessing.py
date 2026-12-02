import librosa
import numpy as np
from .config import SR, SECONDS, N_MELS, SHAPE

def features(source):
    y, _ = librosa.load(source, sr=SR, mono=True)
    if not len(y) or not np.isfinite(y).all() or np.max(np.abs(y)) < 0.001:
        raise ValueError('Audio vacío, silencioso o inválido')
    y, _ = librosa.effects.trim(y, top_db=35, frame_length=512, hop_length=128)
    y = librosa.util.normalize(y)
    y = librosa.util.fix_length(y, size=SR*SECONDS)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=512, n_mels=N_MELS)
    db = librosa.power_to_db(mel, ref=np.max, top_db=80)
    x = np.clip((db+80)/80,0,1).astype('float32')[...,None]
    assert x.shape == SHAPE, x.shape
    return x
