import io
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.config import PEOPLE,SOUNDS,MODELS,RESULTS
from src.dataset import save_audio,read_metadata
from src.preprocessing import features
st.set_page_config(page_title='ClassSound',layout='wide')
st.title('ClassSound')
st.caption('Identificación de hablantes y reconocimiento de sonidos con CNN')
page=st.sidebar.radio('Módulos',['Dataset','Reconocimiento','Evaluación'])

def audio_input(key):
    mode=st.radio('Entrada',['Micrófono','Archivo WAV'],horizontal=True,key=key+'mode')
    return st.audio_input('Graba un sonido de hasta 3 segundos',key=key+'mic') if mode=='Micrófono' else st.file_uploader('Archivo WAV',type=['wav'],key=key+'file')

if page=='Dataset':
    st.header('Recopilación de grabaciones')
    person=st.selectbox('Participante',PEOPLE); sound=st.selectbox('Sonido',SOUNDS)
    session=st.text_input('Identificador de sesión','sesion_01')
    split=st.selectbox('Conjunto',['train','val','test'])
    consent=st.checkbox('El participante acepta el uso de esta grabación para el proyecto')
    audio=audio_input('data')
    if audio and st.button('Guardar grabación',disabled=not consent):
        try: st.success(str(save_audio(audio.getvalue(),person,sound,session,split).name))
        except Exception as e: st.error(str(e))
    df=read_metadata(); st.metric('Grabaciones',len(df))
    if not df.empty:
        st.dataframe(pd.crosstab([df.person,df.sound],df.split)); st.dataframe(df)
    st.info('Reserva sesiones independientes para validación y prueba. No reutilices audios entre conjuntos.')
elif page=='Reconocimiento':
    st.header('Analizar audio')
    known=st.checkbox('La grabación pertenece a uno de los tres participantes registrados y autorizados')
    audio=audio_input('predict')
    if audio and st.button('Analizar'):
        try:
            x=features(io.BytesIO(audio.getvalue())); st.audio(audio)
            fig,ax=plt.subplots(); ax.imshow(x[:,:,0],origin='lower',aspect='auto',cmap='magma',extent=[0,3,0,128]); ax.set(xlabel='Tiempo (s)',ylabel='Bandas Mel'); st.pyplot(fig); plt.close(fig)
            if not all((MODELS/f'{t}.keras').exists() for t in ['sonidos','hablantes']): st.warning('Primero entrena los modelos: python -m src.train')
            else:
                from src.predict import load,predict
                scores=predict(load('sonidos'),x); st.subheader('Sonido: '+scores[0][0]); st.bar_chart(pd.Series(dict(scores)))
                if scores[0][0]=='PALABRA':
                    if known:
                        speakers=predict(load('hablantes'),x); st.subheader('Hablante estimado: '+speakers[0][0]); st.bar_chart(pd.Series(dict(speakers)))
                    else: st.info('Identificación de hablante desactivada: confirma que pertenece al grupo registrado.')
                st.caption('Puntuaciones Softmax, no probabilidades calibradas. No reconoce categorías desconocidas de forma fiable.')
        except Exception as e: st.error(str(e))
else:
    st.header('Resultados experimentales')
    for task in ['sonidos','hablantes']:
        st.subheader(task.title())
        p=RESULTS/f'{task}_metricas.csv'
        if p.exists(): st.dataframe(pd.read_csv(p,index_col=0))
        for name in ['curvas','confusion']:
            p=RESULTS/f'{task}_{name}.png'
            if p.exists(): st.image(str(p))
        if not (RESULTS/f'{task}_metricas.csv').exists(): st.info('Ejecuta python -m src.evaluate después del entrenamiento.')
