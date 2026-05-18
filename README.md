# Proyecto Final - Clasificacion de Tumores Cerebrales en MRI

Sistema de clasificacion multiclase de imagenes de resonancia magnetica cerebral en 4 categorias (`glioma_tumor`, `meningioma_tumor`, `no_tumor`, `pituitary_tumor`) usando redes neuronales convolucionales entrenadas desde cero. Curso de Aprendizaje Profundo, Pontificia Universidad Javeriana.

**Resultado final:** modelo combinado **ResNet + CBAM + MixUp con test accuracy de 0.919** y reduccion del 79% en falsos negativos clinicos respecto al baseline.

## Estructura del proyecto

```
.
|-- Dockerfile / docker-compose.yml / Taskfile.yml
|-- requirements.txt
|-- data/
|   |-- brain-tumor-mri/   (Training/ y Testing/ del dataset Kaggle - ignorado por git)
|   |-- processed/         (splits.csv, class_mapping.json, class_weight.json)
|   `-- models/            (checkpoints .keras + metricas .json + matrices .npy)
`-- jupyter/
    |-- preprocessing.py                              # Modulo reutilizable
    |-- proyecto_brain_tumor_eda.ipynb                # 01 - EDA
    |-- proyecto_brain_tumor_preprocesamiento.ipynb   # 02 - Pipeline
    |-- proyecto_brain_tumor_cnn_baseline.ipynb       # 03 - Modelo clasico 1
    |-- proyecto_brain_tumor_cnn_inception.ipynb      # 04 - Modelo clasico 2
    `-- proyecto_brain_tumor_modelo_combinado.ipynb   # 05 - Modelo combinado
```

## Como correr el proyecto

### Requisitos

- Docker + Docker Compose
- GPU NVIDIA con driver instalado (recomendado: 8+ GB VRAM)
- `nvidia-container-toolkit` configurado en el host (para que la GPU sea visible al contenedor)

### Arranque

```bash
# Construir imagen y levantar JupyterLab
task up                    # o: docker compose up -d --build

# Verificar que TensorFlow ve la GPU
docker exec dl-talleres python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

JupyterLab queda disponible en `http://localhost:8888` (sin token).

### Orden de ejecucion de los notebooks

1. `proyecto_brain_tumor_eda.ipynb` (opcional, analisis exploratorio)
2. `proyecto_brain_tumor_preprocesamiento.ipynb` (**obligatorio antes de los modelos** - genera `splits.csv` y mapping)
3. `proyecto_brain_tumor_cnn_baseline.ipynb`
4. `proyecto_brain_tumor_cnn_inception.ipynb`
5. `proyecto_brain_tumor_modelo_combinado.ipynb`

Cada notebook de modelo guarda sus artefactos en `data/models/` y los notebooks de modelos posteriores leen los del baseline para comparacion automatica.

---

## 1. Dataset

**Fuente:** [Brain Tumor Classification MRI - sartajbhuvaji (Kaggle)](https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri)

**Composicion original:**

| Clase | Training | Testing | Total |
|---|---|---|---|
| glioma_tumor | 826 | 100 | 926 |
| meningioma_tumor | 822 | 115 | 937 |
| no_tumor | 395 | 105 | 500 |
| pituitary_tumor | 827 | 74 | 901 |
| **Total** | **2,870** | **394** | **3,264** |

**Caracteristicas:**

- Imagenes JPEG/PNG de tamano variable (resoluciones desde 200x200 hasta 700x700).
- Mezcla de planos anatomicos: axial, sagital, coronal.
- Mezcla de secuencias de MRI: T1, T2, FLAIR, e incluso algunas tomografias computarizadas (CT).
- Distintos pacientes y maquinas.

**Hallazgo importante:** las carpetas originales `Training/` y `Testing/` tienen **shift de distribucion fuerte** (distintos pacientes/escaneres). Un modelo que aprende bien sobre `Training/` puede obtener accuracy de 25-45% en `Testing/`. Esto motiva la decision de redistribuir los datos (ver seccion 3).

---

## 2. Analisis Exploratorio (Notebook 01)

El EDA siguio la estructura de la skill `explore-data` adaptada al dominio imagen:

### Acceso y estructura

- Inventario completo de imagenes con `class` y `split` (Training/Testing original).
- Verificacion de carga con PIL (`im.verify()`) - no se encontraron imagenes corruptas.
- 3,264 imagenes en total.

### Perfil de dimensionalidad

- **Resolucion**: variable, 28 resoluciones unicas. La mas comun: 512x512.
- **Canales**: mezcla de 1 canal (grayscale puro) y 3 canales (RGB con R=G=B).
- **Modos PIL**: `L` (grayscale) y `RGB`.

### Balance de clases

- Clases mayoritarias (~825 c/u en train): glioma, meningioma, pituitary.
- Clase minoritaria: `no_tumor` (~395 en train) - **2.1x menos muestras** que las demas.
- Ratio min/max en Training: 0.48.

### Calidad de datos

- Limpieza por **MD5**:
  - **237 imagenes duplicadas exactas** dentro del dataset.
  - **64 imagenes presentes en Training y Testing simultaneamente** (data leakage potencial).
- Tras limpieza: **2,963 imagenes unicas**.

### Estadisticas de intensidad

- Sobre muestra estratificada de 150 imagenes/clase, redimensionadas a 128x128:
  - Distribuciones de media e intensidad muy distintas entre secuencias (T1/T2/FLAIR/CT).
  - Histogramas promedio por clase muestran superposicion notable entre glioma y meningioma (mismas modas de intensidad).

### Visualizacion

- Muestras por clase confirmaron alta variabilidad anatomica y de secuencia.
- Las imagenes con apariencia de CT (craneo blanco brillante) destacan por intensidades fuera del rango tipico de MRI.

---

## 3. Pipeline de preprocesamiento (Notebook 02)

### Decisiones de diseno consolidadas

| Decision | Valor elegido | Justificacion |
|---|---|---|
| Resolucion de entrada | **150x150** | Compromiso detalle/costo. Dataset pequeno favorece overfit con 224x224. |
| Canales | **1 (grayscale)** | MRI son inherentemente monocromaticas. 3 canales triplican parametros sin aportar informacion. |
| Resize | **`tf.image.resize_with_pad`** | Preserva proporciones anatomicas. Padding negro coherente con fondo natural de MRI. |
| Normalizacion intra-imagen | **`per_image_standardization`** | Homogeniza distribuciones T1/T2/FLAIR/CT. Se aplica DENTRO del modelo, **despues** de la augmentacion. |
| Augmentacion | Flip horiz, rot +/-9, zoom +/-10%, trans +/-5%, brillo/contraste +/-8% | Anatomicamente validas. Flip vertical excluido (cerebro no es simetrico arriba-abajo). |
| Estandarizacion intermedia en el modelo | **GroupNormalization (groups=8)** | BatchNorm descalibraba sus medias moviles con augmentacion activa, val_loss explotaba. GroupNorm no depende del batch. |

### Split de datos

**Decision critica:** combinar `Training/` + `Testing/` y rehacer split estratificado **70/15/15**. Razon: el shift entre las carpetas originales hace que un modelo bien entrenado de 25% accuracy en el Testing original. Combinando y re-particionando, val y test viven en la misma distribucion y las metricas reflejan la capacidad real del modelo. Esta practica es estandar en la literatura sobre este dataset.

**Distribucion final tras limpieza:**

| Split | glioma | meningioma | no_tumor | pituitary | Total |
|---|---|---|---|---|---|
| train (70%) | ~635 | ~635 | ~210 | ~600 | ~2,074 |
| val (15%) | ~136 | ~136 | ~45 | ~127 | ~445 |
| test (15%) | 136 | 139 | 43 | 127 | 445 |

### Modulo `preprocessing.py`

Contiene la API reusada por los notebooks de modelos:

- `IMG_SIZE = 150`, `CHANNELS = 1`
- `make_datasets(batch_size)` -> `(train_ds, val_ds, test_ds, class_weight, class_mapping)`
- `build_augmentation()` -> capa Keras con las 6 augmentaciones (solo activa en `training=True`)
- `build_normalizer()` -> capa `PerImageStandardization` registrada con `@keras.saving.register_keras_serializable` para que los modelos se puedan guardar/cargar limpiamente

### Orden de operaciones en el modelo

```
Input(150,150,1) -> Augmentation -> PerImageStandardization -> [bloques] -> Dense(softmax)
```

La estandarizacion va **despues** de la augmentacion porque `RandomBrightness`/`RandomContrast` esperan rango `[0, 1]`. Aplicarlas sobre datos ya estandarizados (media 0, std 1) rompia la escala.

---

## 4. Los tres modelos

Los tres notebooks comparten el mismo pipeline `tf.data`, la misma augmentacion y las mismas metricas. Solo cambia la arquitectura. Esto hace que la comparacion sea justa: cualquier diferencia en metricas se debe al modelo, no al pre/post-procesamiento.

### 4.1 Modelo 1 - CNN Baseline (VGG-mini con GroupNorm)

**Notebook:** `proyecto_brain_tumor_cnn_baseline.ipynb`

**Arquitectura:** pila lineal estilo VGG.

```
Input -> Augmentation -> Standardization
4 bloques: [Conv-GN-ReLU - Conv-GN-ReLU - MaxPool - Dropout]
filtros: 32 -> 64 -> 128 -> 256
GlobalAveragePooling -> Dense(128, GN, ReLU, Dropout 0.5) -> Dense(4, softmax)
```

**Parametros:** ~1.2M.

**Entrenamiento:** Adam lr=1e-3, EarlyStopping patience=20, ReduceLROnPlateau, 120 epocas max, class_weight balanced.

**Resultado:** accuracy 0.796, F1 macro 0.704, recall macro 0.745. Meningioma queda como clase mas debil (64% recall).

### 4.2 Modelo 2 - CNN Inception-mini

**Notebook:** `proyecto_brain_tumor_cnn_inception.ipynb`

**Arquitectura:** stem + 3 bloques Inception (estructura paralela tipo GoogLeNet).

Cada bloque Inception procesa la entrada en **4 ramas paralelas** y concatena resultados:

- Rama 1x1 (filtros puntuales).
- Rama 1x1 -> 3x3 (bottleneck para reducir canales antes de la conv costosa).
- Rama 1x1 -> 5x5 (mayor receptive field, captura tumores grandes).
- Rama MaxPool 3x3 -> 1x1.

```
Stem: Conv 48 -> Conv 48 -> MaxPool
Inception bloque 1 (out 144) -> MaxPool
Inception bloque 2 (out 288) -> MaxPool
Inception bloque 3 (out 480) -> MaxPool
GAP -> Dense(256, GN, ReLU, Dropout 0.5) -> Dense(4, softmax float32)
```

**Parametros:** ~2.0M.

**Tecnica clave:** **mixed precision (float16)** para reducir consumo de memoria a la mitad y aprovechar Tensor Cores de la RTX 4060 Ti. La ultima Dense queda forzada a float32 para estabilidad del softmax.

**Resultado:** accuracy **0.870**, F1 macro 0.858, recall macro 0.869. Meningioma sube a **83% recall**: los filtros multi-escala capturan finalmente las diferencias entre glioma y meningioma cuando hay capacidad suficiente.

**Nota de iteracion:** una primera version (v1, ~470K params, filtros mitad de tamano) dio solo 0.715. La leccion fue que Inception sin capacidad suficiente sufre mas que VGG-mini por sus bottlenecks. Subir a 2M params (v2) fue decisivo.

### 4.3 Modelo 3 - Combinado: ResNet + CBAM + MixUp

**Notebook:** `proyecto_brain_tumor_modelo_combinado.ipynb`

**Tres tecnicas combinadas**, cada una justificada por una debilidad observada en los modelos clasicos:

#### Bloques residuales (ResNet)

Skip connections (`y = F(x) + x`) permiten redes mas profundas sin vanishing gradient. La informacion cruda fluye por el atajo mientras la red aprende residuos.

#### Atencion CBAM (Channel + Spatial Attention)

Modulo de atencion publicado por Woo et al. 2018. Cada bloque residual termina aplicando CBAM:

- **Channel attention**: GAP + GMP por canal -> MLP compartido -> sigmoid -> escala canales. Responde "que filtros importan?".
- **Spatial attention**: avg + max por canal -> Conv 7x7 -> sigmoid -> escala posiciones. Responde "que region del cerebro importa?".

#### MixUp

Durante entrenamiento, cada batch se mezcla con una version permutada de si mismo:

```
x' = lambda * x1 + (1-lambda) * x2
y' = lambda * y1 + (1-lambda) * y2   con lambda ~ Beta(alpha, alpha), alpha=0.2
```

Las labels se convierten en distribuciones blandas. Fuerza al modelo a aprender transiciones suaves entre clases y mejora la generalizacion. Compensa la mayor capacidad de la red.

#### Arquitectura completa

```
Input -> Augmentation -> Standardization
Stem: Conv 32 (kernel 7, stride 2) -> GN -> ReLU       (150 -> 75)
Stage 1: 2 x [Residual(64, CBAM)]                       (75)
Stage 2: 2 x [Residual(128, CBAM, stride 2 primer block)] (75 -> 38)
Stage 3: 2 x [Residual(256, CBAM, stride 2 primer block)] (38 -> 19)
Stage 4: 2 x [Residual(512, CBAM, stride 2 primer block)] (19 -> 10)
GAP -> Dropout 0.4 -> Dense(256, ReLU) -> Dropout 0.5 -> Dense(4, softmax float32)
```

**Parametros:** ~2.5M.

**Loss:** `categorical_crossentropy(label_smoothing=0.05)` (las labels ya son blandas por MixUp; label_smoothing anade un poco mas de regularizacion).

**Resultado:** accuracy **0.919**, F1 macro **0.905**, recall macro **0.894**, meningioma recall **91%**. Los falsos negativos clinicos (tumor predicho como `no_tumor`) caen de 14 a **solo 3** - reduccion del 79%.

---

## 5. Comparacion final

| Modelo | Params | Test acc | F1 macro | Recall macro | Meningioma recall | Tumor->no_tumor |
|---|---|---|---|---|---|---|
| CNN Baseline (VGG-mini) | ~1.2M | 0.796 | 0.704 | 0.745 | 64% | 14/402 (3.5%) |
| CNN Inception-mini v2 | ~2.0M | 0.870 | 0.858 | 0.869 | 83% | 13/402 (3.2%) |
| **Combinado ResNet+CBAM+MixUp** | **~2.5M** | **0.919** | **0.905** | **0.894** | **91%** | **3/402 (0.7%)** |

### Narrativa de la progresion

1. Una **CNN simple bien tuneada** (baseline) ya da 0.80, decente como referencia.
2. Cambiar la **estructura interna** a multi-escala (Inception) gana 7 puntos de accuracy y resuelve mayormente la confusion meningioma vs glioma.
3. Sumar **profundidad residual + atencion + MixUp** lleva otros 5 puntos y, lo mas importante en el contexto clinico, reduce los falsos negativos en un orden de magnitud.

### Eleccion de metrica principal

Para deteccion de tumores cerebrales, la **sensibilidad (recall)** prima sobre accuracy: un falso negativo (tumor no detectado, paciente sin tratamiento) es mucho mas costoso que un falso positivo (paciente sano que requiere examen adicional).

Por eso el dato mas relevante para el reporte clinico no es la accuracy sino los **3 casos de falsos negativos** del modelo combinado. El proyecto demuestra que con tecnicas adecuadas se puede llevar ese numero de 14 (baseline) a 3.

---

## 6. Stack tecnico

- **Python 3.11** + **TensorFlow 2.17 + Keras 3** sobre imagen `tensorflow/tensorflow:2.17.0-gpu-jupyter`.
- GPU **NVIDIA RTX 4060 Ti** (16 GB VRAM) via CDI (`docker compose` con `devices: nvidia.com/gpu=all`).
- Contenedor: bind-mount del repo en `/app`, JupyterLab expuesto en puerto 8888 sin token.
- Librerias principales: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `Pillow`.
- Tecnicas avanzadas usadas: GroupNormalization, mixed precision (float16), CBAM, MixUp, label smoothing.

---

## 7. Bugs encontrados y lecciones

Durante el desarrollo se documentaron y resolvieron varios problemas tecnicos que dejan lecciones generales:

1. **`RandomBrightness` con `value_range` por defecto (0,255) sobre datos en [0,1]** producia imagenes negras tras augmentacion. **Fix:** pasar `value_range=(0.0, 1.0)` explicito.

2. **Estandarizacion antes de la augmentacion** rompia los rangos esperados por `RandomBrightness/Contrast`. **Fix:** dejar en [0,1] hasta despues de augmentacion; estandarizar dentro del modelo.

3. **`tf.keras.layers.Lambda` no serializa funciones builtin** (`tf.image.per_image_standardization`). El modelo no se podia recargar. **Fix:** subclase `PerImageStandardization` registrada con `@keras.saving.register_keras_serializable`.

4. **`BatchNormalization` + augmentacion fuerte = colapso de prediccion a 1 clase**. Las medias moviles de BN no se calibran bien con la varianza inducida por la augmentacion (val_loss explotaba mientras train_loss bajaba). **Fix:** reemplazar por `GroupNormalization` (no depende del batch, no tiene "modo eval" descalibrable).

5. **Shift de distribucion train/test del dataset original** mascaraba el verdadero rendimiento. **Fix:** combinar y rehacer split estratificado 70/15/15.

6. **Docker Desktop oculta la GPU** (aparece como `Operating System: Docker Desktop` en `docker info`). **Fix:** `docker context use default` para usar el engine nativo de systemd.

7. **OOM persistente con multiples kernels Jupyter activos**: cada notebook abierto reserva VRAM. **Fix:** `TF_GPU_ALLOCATOR=cuda_malloc_async`, `set_memory_growth(True)`, y disciplina de cerrar kernels viejos antes de entrenar. Para modelos grandes, mixed precision (float16) tambien reduce memoria a la mitad.

8. **Inception subdimensionado (v1) rindio peor que el baseline**. Los bottlenecks 1x1 limitan capacidad si los filtros principales son chicos. **Leccion:** una arquitectura sofisticada necesita capacidad suficiente para superar a una simple bien hecha.

---

## 8. Roadmap de mejoras pendientes

Ordenadas por costo/beneficio. Estas mejoras no se implementaron por tiempo pero quedan documentadas como posibles extensiones:

- **Trivial:** cosine LR schedule, AdamW con weight_decay, test-time augmentation (TTA), ensemble de 3-5 corridas con seeds distintas.
- **Moderado:** subir resolucion a 224x224 (mas memoria, mas tiempo), focal loss para la clase `no_tumor`.
- **Estructural:** estrategias de Grad-CAM para visualizar atencion espacial y dar interpretabilidad clinica al modelo.

---

## 9. Comandos utiles

```bash
# Verificar GPU dentro del contenedor
docker exec dl-talleres nvidia-smi
docker exec dl-talleres python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Borrar checkpoint para re-entrenar limpio
docker exec dl-talleres rm /app/data/models/cnn_baseline.keras

# Liberar VRAM acumulada (cerrar kernels) desde JupyterLab:
# Kernel -> Shut Down All Kernels

# Reiniciar contenedor (libera toda la VRAM)
docker compose restart

# Ver tamano del dataset
docker exec dl-talleres du -sh /app/data/brain-tumor-mri/
```

---

**Autor:** Camilo Garcia  
**Curso:** Aprendizaje Profundo - Pontificia Universidad Javeriana  
**Profesor:** Ing. Julio Omar Palacio Nino, M.Sc.
