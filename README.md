# ClassSound

Prototipo académico local de clasificación de cinco sonidos e identificación cerrada de tres hablantes voluntarios. Dos CNN 2D independientes sobre espectrogramas log-Mel (128 × 130 × 1):

- **Sonidos:** `PALABRA`, `RISA`, `APLAUSO`, `SILBIDO`, `CHASQUIDO`
- **Hablantes:** `PERSONA_1`, `PERSONA_2`, `PERSONA_3`

No es un sistema de autenticación ni reconoce desconocidos de forma fiable. Funciona en **Windows, Linux y macOS**.

## Requisitos

- Python **3.10 a 3.13**, 64 bits.
- Git (solo para clonar el repositorio).
- Micrófono (opcional; también se pueden cargar archivos WAV).

## Instalación

### Linux / macOS

```bash
git clone https://github.com/<TU_USUARIO>/ClassSound.git
cd ClassSound
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Windows (PowerShell)

```powershell
git clone https://github.com/<TU_USUARIO>/ClassSound.git
cd ClassSound
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Si PowerShell bloquea la activación, ejecuta una vez
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, o usa `.\.venv\Scripts\python.exe` en lugar de `python`.

Después de activar el entorno, todos los comandos de abajo son iguales en cualquier sistema operativo.

## Comprobar la instalación

```bash
python tests/smoke_test.py
```

Genera audios sintéticos en una carpeta temporal y recorre todo el flujo (guardar, entrenar, evaluar, predecir). Sus números **no son resultados reales**: solo confirman que el programa funciona en tu equipo.

## Recopilación

En **Dataset** selecciona participante, sonido, sesión y conjunto. Graba un clip individual de hasta 3 segundos o carga WAV. Obtén consentimiento. Usa por ejemplo diez sesiones independientes por participante, siete para train, una o dos para val y las restantes para test; con 20 sesiones usa 14/3/3. Cada sesión debe contener todas las categorías. Objetivo inicial: 100 clips por participante y categoría, 1500 en total, no un mínimo obligatorio. Varía frases, micrófonos y condiciones; todos deben decir algunas frases iguales. No copies clips ni dividas una grabación original entre conjuntos. Usa identificadores de sesión distintos para jornadas independientes. Guarda el dataset de forma privada (`dataset/` está en `.gitignore`).

## Entrenamiento

```bash
python -m src.train --epochs 50
python -m src.evaluate
```

Para comprobar el flujo con un dataset pequeño puedes usar `--epochs 2`. No interpretes esa prueba como evaluación definitiva. El entrenamiento exige las cinco clases y los tres hablantes en train y val; la evaluación exige lo mismo en test. Los modelos quedan en `models/` y las métricas reales en `resultados/`. No ajustes hiperparámetros usando test. Evalúa también el flujo completo con grabaciones nuevas, incluyendo ruido, silencio y sonidos desconocidos; registra errores y limitaciones.

Opciones útiles: `--task sonidos` o `--task hablantes` entrenan solo una de las dos redes.

## Uso

En **Reconocimiento** graba o carga WAV de hasta tres segundos, confirma si es un participante autorizado y presiona *Analizar*. La CNN de hablantes solo se ejecuta cuando la CNN de sonidos predice `PALABRA`. En **Evaluación** se muestran métricas y gráficas después de ejecutar `src.evaluate`. Los puntajes Softmax no son confianza calibrada. Los modelos se entrenan desde cero con datos del grupo; no se incluyen grabaciones ni pesos entrenados. Los resultados de las dos CNN se evalúan por separado, no equivalen a la exactitud del sistema combinado.

## Evidencias para el informe

Captura la tabla del dataset, espectrogramas reales, terminal de entrenamiento, curvas de accuracy/loss, matrices de confusión, reportes y predicciones sobre clips nuevos. No inventes cifras.

## Estructura

```
ClassSound/
├── app.py              interfaz Streamlit
├── requirements.txt
├── src/
│   ├── config.py       parámetros y rutas
│   ├── dataset.py      metadatos y carga
│   ├── preprocessing.py señal y espectrograma Mel
│   ├── modelo.py       arquitectura CNN
│   ├── train.py        entrenamiento
│   ├── evaluate.py     métricas y gráficas
│   └── predict.py      inferencia
└── tests/smoke_test.py prueba de humo multiplataforma
```

`CLASSSOUND_HOME` (variable de entorno, opcional) cambia la carpeta donde se guardan `dataset/`, `models/` y `resultados/`.

## Solución de problemas

- **Linux, el micrófono no aparece en el navegador:** el navegador exige `localhost` o HTTPS y permiso de micrófono. Como alternativa, carga archivos WAV.
- **Linux, error con `libsndfile`:** `sudo apt install libsndfile1`.
- **Mensajes de CUDA/oneDNN al iniciar TensorFlow:** son avisos; el proyecto corre en CPU.
- **Falla `pip install tensorflow`:** revisa que Python sea de 64 bits y esté entre 3.10 y 3.13.
