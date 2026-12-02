import csv, io, uuid, re
import pandas as pd
import soundfile as sf
from .config import DATA, PEOPLE, SOUNDS
from .preprocessing import features
META = DATA/'metadata.csv'
FIELDS = ['path','person','sound','session','split']

def read_metadata():
    return pd.read_csv(META, dtype=str) if META.exists() else pd.DataFrame(columns=FIELDS)

def save_audio(raw, person, sound, session, split):
    if person not in PEOPLE or sound not in SOUNDS or split not in ('train','val','test') or not re.fullmatch(r'[A-Za-z0-9_-]+',session):
        raise ValueError('Etiquetas o sesión inválidas')
    df = read_metadata()
    existing = df[(df.person==person)&(df.session==session)]
    if not existing.empty and any(existing.split!=split):
        raise ValueError('Una sesión no puede pertenecer a dos conjuntos')
    audio,sr = sf.read(io.BytesIO(raw))
    if not 0.25 <= len(audio)/sr <= 3.5:
        raise ValueError('Usa clips individuales de 0.25 a 3.5 segundos')
    features(io.BytesIO(raw))
    folder = DATA/person/sound
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/f'{session}_{uuid.uuid4().hex[:12]}.wav'
    sf.write(path,audio,sr,subtype='PCM_16')
    with META.open('a',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        if f.tell()==0: w.writeheader()
        w.writerow(dict(path=path.relative_to(DATA).as_posix(),person=person,sound=sound,session=session,split=split))
    return path

def load_arrays(task, split):
    import numpy as np
    df=read_metadata()
    if df.empty: raise ValueError('Dataset vacío')
    if df.groupby(['person','session']).split.nunique().max()>1: raise ValueError('Fuga entre sesiones')
    df=df[df.split==split]
    labels=SOUNDS if task=='sonidos' else PEOPLE
    if task=='hablantes': df=df[df.sound=='PALABRA']
    col='sound' if task=='sonidos' else 'person'
    if set(df[col])!=set(labels): raise ValueError(f'Faltan clases en {task}/{split}')
    return np.stack([features(DATA/p) for p in df.path]), np.array([labels.index(v) for v in df[col]])
