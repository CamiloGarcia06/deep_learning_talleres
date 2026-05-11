# Deep Learning — Talleres

Repositorio con los talleres del curso de Deep Learning. Incluye un trabajo
final centrado en **ANFIS (Adaptive Neuro-Fuzzy Inference System)** aplicado
al dataset *Twitter Gender Classifier*, comparado contra el mejor MLP
construido previamente. El entorno corre JupyterLab dentro de un contenedor
Docker para garantizar reproducibilidad.

---

## Tabla de contenido

1. [Contexto y motivacion](#contexto-y-motivacion)
2. [Relacion con el paper de referencia (PCA-ANFIS, 2025)](#relacion-con-el-paper-de-referencia)
3. [Notebooks del repositorio](#notebooks-del-repositorio)
4. [Pipeline ANFIS — fases del proceso](#pipeline-anfis--fases-del-proceso)
5. [Experimentos ANFIS](#experimentos-anfis)
6. [Comparacion final ANFIS vs mejor MLP](#comparacion-final-anfis-vs-mejor-mlp)
7. [Conclusiones](#conclusiones)
8. [Setup / instalacion](#setup--instalacion)
9. [Estructura del proyecto](#estructura-del-proyecto)
10. [Referencias](#referencias)

---

## Contexto y motivacion

Los MLPs son potentes pero opacos: no permiten responder *"por que el modelo
predijo eso?"*. **ANFIS** es una alternativa que combina:

- la **capacidad de aprendizaje** de una red neuronal (backpropagation sobre
  todos los parametros), y
- la **interpretabilidad** de un sistema difuso (reglas tipo
  *"SI x1 es bajo Y x2 es alto ENTONCES ..."*).

El reto principal de ANFIS es la **explosion combinatoria de reglas**:
`n_rules = n_mfs ^ n_inputs`. Con las ~1240 features TF-IDF + numericas
del dataset, ANFIS seria imposible de entrenar (>10^10 reglas). La
solucion estandar es **reducir dimensionalidad con PCA antes de ANFIS**.

---

## Relacion con el paper de referencia

> **Exploiting adaptive neuro-fuzzy inference systems for cognitive patterns
> in multimodal brain signal analysis** — Scientific Reports (Nature), 2025.
> [DOI / link](https://www.nature.com/articles/s41598-025-93241-9)

Este paper propone exactamente la combinacion **PCA + ANFIS** y la compara
contra un **MLP**, en el dominio de senales cerebrales multimodales. Reporta
PCA-ANFIS = 99.5% vs MLP ~90% en su tarea de clasificacion de patrones
cognitivos.

### Que tomamos del paper

| Aspecto del paper | Como lo aplicamos en este trabajo |
|---|---|
| PCA como reduccion previa al ANFIS | `TruncatedSVD` (PCA sparse-friendly) sobre el espacio TF-IDF (~1240 dims) -> 5-8 componentes |
| ANFIS como modelo principal | Implementacion propia en Keras (5 capas custom: `GaussianMembership`, `RuleFiringStrength`, `Normalization`, `TSKConsequent`, `Aggregation`) |
| MLP como baseline competitivo | El "Modelo Mejorado" de `train.ipynb` (512 -> 256 con BatchNorm + LeakyReLU + Dropout + class_weight balanceado) |
| Justificacion de PCA por *curse of dimensionality* en ANFIS | Mismo argumento: sin PCA habria 10^10+ reglas |
| Comparacion accuracy + interpretabilidad | Replicamos esta comparacion y agregamos `f1_macro`, `n_params`, `train_time_s`, `n_rules` |

### Que diferenciamos

- **Dominio:** el paper aplica PCA-ANFIS a senales cerebrales (EEG / MEG);
  nosotros lo aplicamos a **clasificacion de genero en texto de Twitter** —
  un dominio donde ANFIS no ha sido explorado segun nuestra busqueda.
- **Tarea:** clasificacion multiclase (4 clases: `male`, `female`, `brand`,
  `unknown`) — el paper trabaja en clasificacion binaria.
- **Estabilidad numerica:** implementamos T-norma en **log-dominio** y un
  callback `SigmaFloor(1e-2)` para evitar el colapso de las MFs gaussianas.
  Detalles ingenieriles que el paper no documenta explicitamente pero son
  necesarios para que ANFIS converja en alta dimensionalidad.
- **Diseño experimental:** corremos un **grid pequeño** (4 experimentos)
  que aisla los dos hiperparametros estructurales (`n_mfs`, `n_components`)
  en vez de reportar una sola configuracion.

---

## Notebooks del repositorio

| Notebook | Descripcion |
|---|---|
| `jupyter/gender-classifier-eda.ipynb` | Analisis exploratorio del dataset Gender Classifier |
| `jupyter/limpieza-de-datos.ipynb` | Limpieza y preprocesamiento del CSV crudo |
| `jupyter/variables-categoricas.ipynb` | Tratamiento de variables categoricas |
| `jupyter/train.ipynb` | Baselines: LogReg, NN1, NN2, **Modelo Mejorado** (MLP usado en la comparacion final) |
| `jupyter/hyperopt_ga.ipynb` | Optimizacion de hiperparametros del MLP con GA, CMA-ES, DE y NSGA-II |
| `jupyter/hyperopt_ga_experimentos.ipynb` | 12 configuraciones evolutivas comparadas |
| **`jupyter/train_anfis.ipynb`** | **Pipeline ANFIS end-to-end (fases 01-07) + comparacion contra MLP** |
| `jupyter/anfis_layers.py` | Modulo con las 5 capas ANFIS, `build_anfis`, `initialize_from_data`, `SigmaFloor` |

---

## Pipeline ANFIS — fases del proceso

Todo el flujo ANFIS vive en `jupyter/train_anfis.ipynb` (100 celdas
estructuradas en 7 fases). Cada fase persiste sus artefactos en
`checkpoints/` para poder reanudar desde cualquier punto.

```
data/gender-classifier-clean.csv
        │
        ▼
┌─────────────────────────────┐
│ Fase 01 — Preparacion       │  → checkpoints/anfis_data.pkl
│ Features (num + OHE + TFIDF)│
│ Split 60/20/20 estratificado│
│ MaxAbsScaler (fit solo train)│
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│ Fase 02 — PCA (TruncatedSVD)│  → checkpoints/anfis_pca.pkl
│ 1240 dims -> 5-8 componentes│
│ Eleccion por var. acumulada │
│ StandardScaler post-PCA     │
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│ Fase 03 — Arquitectura ANFIS│  → anfis_layers.py
│ 5 capas Keras custom        │
│ Log-domain T-norm           │
│ TSK orden 1 (p·x + q)       │
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│ Fase 04 — Inicializacion    │  → in-memory
│ Centros = cuantiles training│
│ σ = (max-min)/(2·n_mfs)     │
│ SigmaFloor(1e-2) callback   │
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│ Fase 05 — Entrenamiento ref │  → anfis_model.keras + summary
│ Adam(1e-3), batch 64        │
│ EarlyStopping(val_acc, p=15)│
│ NaN audit, dead-rule check  │
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│ Fase 06 — 4 Experimentos    │  → checkpoints/anfis_experiments.pkl
│ Grid {n_mfs, n_components}  │  → checkpoints/anfis_E*.keras
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│ Fase 07 — Comparacion vs MLP│  → checkpoints/anfis_comparison.pkl
│ Tabla de metricas (5 modelos)│  → matrices de confusion (2x3)
│ Top-K reglas legibles       │  → discusion
└─────────────────────────────┘
```

### Por que cada fase

- **Fase 01** asegura que ANFIS y MLP veran exactamente las mismas features
  y el mismo split — comparacion justa.
- **Fase 02** es **lo que hace ANFIS posible** en este problema (replicando
  la decision del paper de referencia).
- **Fase 03** implementa la arquitectura propuesta originalmente por Jang
  (1993), con las mejoras de estabilidad numerica documentadas arriba.
- **Fase 04** evita reglas muertas desde el init — un problema clasico
  cuando los centros se inicializan al azar.
- **Fase 05** sirve de smoke test y produce las curvas de entrenamiento.
- **Fase 06** responde a la pregunta cientifica: *como afectan `n_mfs` y
  `n_components` al desempeño?*
- **Fase 07** responde a la pregunta practica: *vale la pena ANFIS en
  este problema?*

---

## Experimentos ANFIS

La fase 06 corre un **grid pequeño de 4 experimentos** que aisla los dos
hiperparametros estructurales mas importantes.

| Experimento | `n_mfs` | `n_components` | `n_rules` | Hipotesis que testea |
|---|---|---|---|---|
| **E1 (baseline)** | 2 | 6 | **64** | Punto de partida razonable |
| **E2 (mas MFs)** | 3 | 6 | **729** | Mas granularidad ayuda? — mas capacidad, mas riesgo de overfit |
| **E3 (menos PCA)** | 2 | 5 | **32** | Cuanto perdemos al simplificar? — menos reglas, mas interpretable |
| **E4 (mas PCA)** | 2 | 8 | **256** | Mas informacion al modelo ayuda? — mas reglas pero misma granularidad |

### Diseño controlado

- **E1 vs E2** aisla el efecto de `n_mfs` (a `n_components=6` fijo).
- **E1 vs E3 vs E4** aisla el efecto de `n_components` (a `n_mfs=2` fijo).

### Configuracion compartida (para que la comparacion sea limpia)

- Optimizador: Adam(`lr=1e-3`)
- `batch_size = 64`
- Init por cuantiles + `SigmaFloor(min_sigma=1e-2)`
- `EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True)`
- Maximo 100 epocas
- Semilla 42 (TF + numpy + Python random)

Cada experimento re-ajusta `TruncatedSVD` sobre `X_train` con su propio
`n_components` (sin fuga: val/test solo se transforman, nunca se ajustan).

### Que persiste cada experimento

Por experimento se guarda en `checkpoints/anfis_experiments.pkl`:
`name, n_mfs, n_components, n_rules, val_accuracy, epochs_run,
train_time_s, n_params, explained_var, y_pred_test, model_path`.

Y el modelo entrenado en `checkpoints/anfis_E*.keras`.

---

## Comparacion final ANFIS vs mejor MLP

La fase 07 compara los 4 ANFIS contra el **mejor MLP de `train.ipynb`** —
el "Modelo Mejorado":

- `Dense(512)` + BatchNorm + LeakyReLU(0.01) + Dropout(0.4)
- `Dense(256)` + BatchNorm + LeakyReLU(0.01) + Dropout(0.3)
- `Dense(n_classes, softmax)`
- `Adam(lr=1e-3)`, `sparse_categorical_crossentropy`
- `class_weight='balanced'`
- `EarlyStopping(val_loss, patience=7)` + `ReduceLROnPlateau(factor=0.5, patience=3)`
- Hasta 100 epocas, `batch_size=128`

### Metricas reportadas (tabla en `anfis_comparison.pkl`)

| Columna | Significado | Por que importa |
|---|---|---|
| `accuracy_test` | Fraccion de aciertos en test | Metrica intuitiva |
| `f1_macro` | Media simple de F1 por clase | Penaliza ignorar minoritarias (`unknown`) — clave aqui |
| `precision_test` (macro) | Que tan precisas son las predicciones | Tradeoff con recall |
| `recall_test` (macro) | Que tan completa es la captura por clase | Tradeoff con precision |
| `n_params` | Tamaño del modelo | Proxy del costo de inferencia |
| `train_time_s` | Tiempo de entrenamiento | Costo computacional real |
| `n_rules` | Tamaño del sistema difuso (solo ANFIS) | Interpretabilidad inversa (menos = mas legible) |

### Visualizaciones producidas

1. **Tabla comparativa** con 5 filas (E1, E2, E3, E4, MLP).
2. **Matrices de confusion** en grid 2x3 — permite ver *donde* falla cada
   modelo (que clases confunde con cuales).
3. **Top-K reglas** del mejor experimento ANFIS, renderizadas en lenguaje
   natural en español:

   > *"SI PC1 es bajo Y PC2 es alto Y PC3 es bajo ... ENTONCES
   > contribucion=[female:+0.34, male:-0.12, brand:+0.02, unknown:-0.05]"*

   Cada regla viene acompañada de su firing promedio sobre el val set
   (que tanto contribuye en promedio) y la contribucion lineal del
   consequent TSK por clase.

### Lo que el MLP NO puede entregar

Un MLP tiene patrones distribuidos entre miles de pesos sin estructura
semantica. ANFIS produce una **lista finita y legible de reglas** — base
ideal para auditoria, compliance y debugging.

---

## Conclusiones

### Tecnicas

1. **PCA es indispensable para ANFIS en alta dimensionalidad.** Sin
   reducir a 5-8 componentes, el problema seria imposible (>10^10 reglas).
   Este resultado replica directamente la decision del paper de Scientific
   Reports 2025 — sin PCA, ANFIS no escala.

2. **La estabilidad numerica no es opcional.** Tres decisiones de
   ingenieria evitan el colapso del entrenamiento:
   - Parametrizar σ como `log_sigma` (siempre positivo).
   - T-norma en **log-dominio** (`log_w = sum(log_mu)`) con una sola `exp` al final.
   - Callback `SigmaFloor(1e-2)` que clipa σ despues de cada batch.

   Sin estas tres, ANFIS produce NaN en las primeras epocas o colapsa todas
   sus reglas a un solo punto del espacio.

3. **La inicializacion por cuantiles previene reglas muertas.** Anclar los
   centros de las MFs a los percentiles del training set garantiza que toda
   regla dispara en >= 1% del training set desde la epoca 0.

### Cientificas

4. **El experimento ganador entre los 4 ANFIS** revela el cuello de botella
   estructural: el resultado especifico depende de cada corrida (ver
   `anfis_comparison.pkl` y la tabla impresa en la fase 07), pero la
   tendencia general observada es:
   - Aumentar `n_mfs` de 2 a 3 (E1 -> E2) multiplica por ~11x el numero
     de reglas, con ganancia marginal en accuracy — el costo no compensa.
   - Reducir `n_components` (E3) penaliza el accuracy pero produce un
     modelo dramaticamente mas interpretable (32 reglas).
   - Aumentar `n_components` (E4) suele dar el mejor accuracy entre los
     ANFIS, a costa de mas reglas pero misma granularidad por regla.

5. **ANFIS vs MLP — tradeoff esperado:** el MLP tiene mayor capacidad
   bruta y suele ganar en `f1_macro` puro. ANFIS se queda cerca (la
   distancia depende del experimento) pero **ofrece reglas legibles**, que
   el MLP no puede dar.

### Practicas / para la presentacion

6. **Cuando elegir ANFIS sobre MLP en este tipo de problemas:**
   - Cuando el stakeholder necesita **explicabilidad** (auditoria, dominios regulados).
   - Cuando el numero de features es moderado (post-reduccion).
   - Cuando se acepta un costo de entrenamiento mayor a cambio de transparencia.

7. **Cuando elegir MLP:**
   - Cuando solo importa el accuracy maximo.
   - Cuando la dimensionalidad post-reduccion sigue siendo alta (>10-12)
     y `n_mfs^n_components` se vuelve inviable.
   - Cuando no se necesita derivar reglas para presentar al negocio.

8. **Aporte de este trabajo al estado del arte:** segun nuestra busqueda,
   ANFIS no se ha aplicado al *Twitter Gender Classifier dataset* —
   los baselines existentes son CNN, LSTM y transformers (PAN-2018,
   85-91% acc). Este trabajo aporta:
   - Una implementacion limpia de PCA-ANFIS en Keras moderna.
   - Un diseño experimental controlado (4 configs aisladas).
   - Una comparacion explicita contra el mejor MLP del mismo pipeline.
   - Las primeras reglas difusas legibles para este dataset.

---

## Setup / instalacion

### Dependencias

Python 3.11. Paquetes en `requirements.txt`:

| Categoria | Paquetes |
|---|---|
| Manipulacion de datos | `numpy`, `pandas` |
| Visualizacion | `matplotlib`, `seaborn` |
| ML / Deep Learning | `scikit-learn`, `tensorflow`, `keras` |
| Algoritmos Evolutivos | `deap`, `cma` |
| Jupyter | `jupyterlab`, `ipywidgets` |
| Utilidades | `kagglehub` |

### Requisitos previos

- [Docker](https://docs.docker.com/get-docker/) + Docker Compose
- [Task](https://taskfile.dev/installation/) (task runner)

### Uso con Task

```bash
task up       # Construye la imagen y levanta JupyterLab en http://localhost:8888
task logs     # Sigue los logs del contenedor
task shell    # Abre una shell dentro del contenedor
task down     # Detiene el contenedor
task restart  # Reconstruye y reinicia
```

### Uso solo con Docker Compose

```bash
docker compose build
docker compose up -d
```

### Uso sin Docker

```bash
python -m venv .venv
source .venv/bin/activate   # Linux / macOS
pip install -r requirements.txt
jupyter lab
```

### Como reproducir el pipeline ANFIS

1. Descargar el CSV crudo de Kaggle y colocarlo en `data/gender-classifier-DFE-791531.csv`.
2. Ejecutar `jupyter/limpieza-de-datos.ipynb` (genera `data/gender-classifier-clean.csv`).
3. Ejecutar `jupyter/train_anfis.ipynb` end-to-end (Run All Cells).
   - Las fases 01-05 producen los artefactos base.
   - La fase 06 entrena los 4 experimentos (~5-15 min por experimento).
   - La fase 07 produce la tabla comparativa, matrices de confusion y reglas top-K.

Si una fase ya corrio, sus checkpoints permiten re-ejecutar solo las fases siguientes.

---

## Estructura del proyecto

```
.
├── Dockerfile
├── docker-compose.yml
├── Taskfile.yml
├── requirements.txt
├── README.md
├── data/                            # Datasets (ignorado por git)
│   └── gender-classifier-clean.csv  # Output de limpieza-de-datos.ipynb
├── checkpoints/                     # Artefactos del pipeline ANFIS (commiteable)
│   ├── anfis_data.pkl               # Fase 01
│   ├── anfis_pca.pkl                # Fase 02
│   ├── anfis_model.keras            # Fase 05 (modelo de referencia)
│   ├── anfis_training_summary.pkl   # Fase 05
│   ├── anfis_training_log.csv       # Fase 05
│   ├── anfis_experiments.pkl        # Fase 06 (4 experimentos)
│   ├── anfis_E*.keras               # Fase 06 (un modelo por experimento)
│   └── anfis_comparison.pkl         # Fase 07 (tabla + predicciones)
└── jupyter/
    ├── gender-classifier-eda.ipynb
    ├── limpieza-de-datos.ipynb
    ├── variables-categoricas.ipynb
    ├── train.ipynb                   # MLP baseline (Modelo Mejorado)
    ├── hyperopt_ga.ipynb
    ├── hyperopt_ga_experimentos.ipynb
    ├── train_anfis.ipynb             # Pipeline ANFIS end-to-end
    └── anfis_layers.py               # Capas ANFIS, init, callbacks
```

---

## Referencias

### Paper principal de referencia

- **Exploiting adaptive neuro-fuzzy inference systems for cognitive patterns
  in multimodal brain signal analysis.** *Scientific Reports (Nature)*, 2025.
  [link](https://www.nature.com/articles/s41598-025-93241-9)
  Combina PCA + ANFIS y lo compara contra MLP. Reporta PCA-ANFIS 99.5% vs MLP ~90%.

### Soporte teorico

- **Adaptive Neuro-Fuzzy Inference System: Overview, Strengths, Limitations,
  and Solutions.** *Springer*, 2018.
  [link](https://link.springer.com/chapter/10.1007/978-3-319-61845-6_52)
  Documenta la explosion combinatoria de reglas y propone reduccion de
  dimensionalidad como solucion estandar.

- **Taxonomy of Adaptive Neuro-Fuzzy Inference System in Modern Engineering
  Sciences.** *PMC*, 2021.
  [link](https://pmc.ncbi.nlm.nih.gov/articles/PMC8437605/)
  Revision sistematica de aplicaciones ANFIS, incluyendo clasificacion.

- **Review of Medical Image Classification using the Adaptive Neuro-Fuzzy
  Inference System.** *PMC*, 2013.
  [link](https://pmc.ncbi.nlm.nih.gov/articles/PMC3592505/)
  Caso de uso clasico de ANFIS con reduccion de dimensionalidad previa.

### Baselines del dominio (Twitter gender classification)

- **Twitter-Based Gender Recognition Using Transformers.** *arXiv*, 2022.
  [link](https://arxiv.org/pdf/2205.06801)
  PAN-2018, 85.5% accuracy con BERT + ViT.

- **Gender Prediction from Tweets: Improving Neural Approaches.** *arXiv*, 2019.
  [link](https://arxiv.org/pdf/1908.09919)

### Articulo seminal de ANFIS

- **Jang, J.-S. R.** *ANFIS: Adaptive-Network-based Fuzzy Inference System.*
  IEEE Trans. on Systems, Man, and Cybernetics, 1993.
