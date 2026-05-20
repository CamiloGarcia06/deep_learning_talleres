# Informe de Investigación — Fase 3
## Fine-Tuning de MobileNetV2 para clasificación de tumores cerebrales en MRI

**Curso:** Aprendizaje Profundo — Pontificia Universidad Javeriana
**Profesor:** Ing. Julio Omar Palacio Niño, M.Sc.
**Autor:** Camilo García, Anthonny Garcia
**Fecha:** mayo de 2026

---

## 1. Introducción

El proyecto principal evaluó dos arquitecturas CNN clásicas (Baseline y modelo "Combined" basado en bloques Inception) entrenadas *from scratch* sobre el dataset *Brain Tumor MRI Classification* (4 clases: glioma, meningioma, no_tumor, pituitary). Esta fase complementa esos resultados implementando un enfoque moderno basado en **Transfer Learning + Fine-Tuning** con una red preentrenada en ImageNet.

El objetivo es **evaluar el impacto del fine-tuning** en términos de:
1. **Rendimiento de clasificación** (accuracy, precisión, recall, F1).
2. **Costo computacional** (tiempo de entrenamiento, parámetros, épocas).
3. **Profundidad técnica y dificultad de implementación**.

La hipótesis es que aprovechar representaciones visuales aprendidas en un dataset masivo (ImageNet, ~1.4M imágenes) puede igualar o superar el rendimiento de redes especializadas entrenadas desde cero sobre un dataset relativamente pequeño (~5700 MRIs en train), reduciendo simultáneamente el costo computacional.

---

## 2. Metodología

### 2.1 Arquitectura

- **Backbone:** `MobileNetV2` preentrenada en ImageNet, sin la capa de clasificación original (`include_top=False`). MobileNetV2 fue seleccionada por ofrecer un buen balance entre capacidad representacional y eficiencia (~2.3M parámetros, ideal para entrenamiento en una única GPU).
- **Cabeza de clasificación:** `GlobalAveragePooling2D → Dropout(0.4) → Dense(4, softmax)`.
- **Augmentation:** versión conservadora (RandomFlip horizontal, rotación ±2.5%, zoom ±10%, traslación ±5%). Se eliminaron variaciones de brillo/contraste presentes en los clásicos para no interferir con la normalización ImageNet.

### 2.2 Pipeline de datos

Para garantizar comparación justa se reutilizaron los **mismos splits** que los modelos clásicos (artefactos `splits.csv`, `class_mapping.json`, `class_weight.json` generados por el notebook de preprocesamiento). Las únicas adaptaciones fueron:

- **Resize**: 150×150 (clásicos) → **224×224** (input esperado por MobileNetV2).
- **Canales**: 1 (grayscale) → **3** mediante `grayscale_to_rgb` (replicación del canal).
- **Normalización**: `preprocess_input` de `keras.applications.mobilenet_v2` (escala a [-1, 1]).

### 2.3 Estrategia de entrenamiento (dos fases)

| Fase | Backbone | LR | Épocas máx. | Propósito |
|---|---|---|---|---|
| **A — Feature extraction** | Congelado | 1e-3 | 12 | Estabilizar la cabeza nueva antes de tocar el backbone. |
| **B — Fine-tuning** | Descongelado desde la capa 50 (≈2 bloques inverted-residual); BatchNorm permanece congelada | 2e-5 | 30 | Refinar pesos del backbone sin destruir las representaciones de ImageNet. |

**Capas entrenables en Fase B:** 86/154 del backbone más la cabeza → **2.15M parámetros entrenables** sobre 2.26M totales.

**Callbacks comunes:** `EarlyStopping` (patience 5/8, `restore_best_weights=True`), `ReduceLROnPlateau` (factor 0.5), `ModelCheckpoint` para guardar el mejor estado. Se aplicó `class_weight` (los mismos pesos balanceados que los clásicos) para mitigar el desbalance — especialmente la clase `no_tumor` (peso 2.57).

### 2.4 Decisiones técnicas clave

1. **Mantener BatchNormalization en modo inferencia** durante la fase de fine-tuning. Sus estadísticas (media/varianza) fueron calculadas sobre ImageNet; recalcularlas con un batch pequeño de MRIs introduce ruido y degrada la convergencia.
2. **LR Fase B = 2e-5**. Un LR alto (ej. 1e-3) destruiría las representaciones preentrenadas en pocos pasos; un LR demasiado bajo (1e-6) no permite adaptación al dominio médico. El valor se ajustó tras un primer run con 1e-5 que mostró convergencia lenta.
3. **Reutilización exacta del split de test** para que la comparación con los clásicos sea estadísticamente válida.

---

## 3. Resultados

### 3.1 Tabla comparativa

| Modelo | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Params | Épocas | Tiempo (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CNN Combined** (mejor clásico) | **0.9191** | 0.9191 | 0.8942 | **0.9049** | 11.46M | 120 | 1488.4 |
| CNN Inception | 0.8697 | 0.8496 | 0.8694 | 0.8579 | 0.71M | 68 | 758.9 |
| **MobileNetV2 Fine-Tuned (este trabajo)** | **0.8607** | **0.8787** | 0.8475 | **0.8568** | **2.26M** | **23** | **90.4** |
| CNN Baseline | 0.7955 | 0.7865 | 0.7984 | 0.7852 | 1.21M | 97 | 673.9 |

### 3.2 Reporte por clase del modelo avanzado

| Clase | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| glioma_tumor | 0.8786 | 0.9044 | 0.8913 | 136 |
| meningioma_tumor | 0.8870 | 0.7338 | 0.8031 | 139 |
| no_tumor | 0.9429 | 0.7674 | 0.8462 | 43 |
| pituitary_tumor | 0.8065 | 0.9843 | 0.8865 | 127 |

### 3.3 Curvas de entrenamiento

Las curvas concatenan la fase A (épocas 0–7) y la fase B (épocas 8 en adelante, marcadas con línea roja). Se observa:

- En la fase A la val_loss queda estancada alrededor de 0.6 y val_accuracy en ~0.77: la cabeza sola no es suficiente para acercarse al rendimiento de los clásicos.
- Al iniciar la fase B (LR=2e-5, último bloque entrenable) se produce un **salto inmediato**: val_accuracy escala de ~0.77 a ~0.85 en las primeras 5 épocas.
- A partir de la época 15 aparece un **gap train/val de ~10 puntos** que evidencia overfitting moderado. El EarlyStopping disparó en la época 23 (mejor val_accuracy en la 20).

*(Insertar las dos gráficas exportadas del notebook: Pérdida y Precisión.)*

### 3.4 Matriz de confusión

*(Insertar matriz exportada del notebook.)*

El error principal del modelo avanzado es la **confusión meningioma_tumor → pituitary_tumor** (23/139 casos), lo que explica que el recall de meningioma se quede en 0.7338. La clase glioma y pituitary se predicen prácticamente sin error (recall 0.90 y 0.98 respectivamente).

---

## 4. Análisis y Conclusiones

### 4.1 ¿El modelo avanzado superó a los clásicos?

**Parcialmente.** El fine-tuning de MobileNetV2 superó a la CNN Baseline (+6.5 pp en accuracy) y quedó **estadísticamente al nivel del modelo Inception** (0.8607 vs 0.8697, diferencia 0.9 pp), pero **no superó al modelo Combined** (0.8607 vs 0.9191, -5.8 pp).

### 4.2 ¿Por qué no superó al CNN Combined?

Dos factores explican la brecha:

1. **Capacidad del backbone.** MobileNetV2 tiene 2.3M parámetros frente a los 11.5M del Combined. La diferencia es especialmente visible en la clase **meningioma_tumor**, cuyo recall (0.73) es idéntico al de un run anterior con menos capas descongeladas — esto sugiere que el problema no es de hiperparámetros sino de capacidad representacional. El modelo Combined, al tener bloques Inception paralelos, captura mejor las características multi-escala que distinguen un meningioma de un pituitary tumor.
2. **Brecha de dominio.** ImageNet contiene fotografías naturales (objetos, animales, escenas) muy distintas de imágenes médicas grayscale en planos anatómicos. Aunque las representaciones de bajo nivel (bordes, texturas) se transfieren bien, las características de alto nivel necesitan adaptación más profunda — solo descongelar 2 bloques resulta insuficiente.

### 4.3 La métrica que sí mejoró: eficiencia

El verdadero valor del fine-tuning aparece al normalizar por costo:

- **Tiempo:** 90 s vs 1488 s del Combined → **16.5× más rápido**.
- **Parámetros entrenables:** 2.15M vs 11.46M → **5.3× menos**.
- **Épocas:** 23 vs 120 → **5.2× menos**.

Es decir, el modelo avanzado alcanza el **93.6 % del accuracy del mejor clásico** consumiendo el **6 % de su tiempo de entrenamiento**. En un escenario de despliegue o re-entrenamiento frecuente, esta ratio costo/beneficio es muy favorable al fine-tuning.

### 4.4 Análisis de profundidad técnica

- **Dificultad de implementación (alta-media).** El reto no está en cargar la red preentrenada (Keras lo hace en una línea), sino en:
  - Adaptar el pipeline de datos (grayscale → RGB, resize, `preprocess_input`).
  - Decidir desde qué capa descongelar (probamos `UNFREEZE_FROM=100` y `UNFREEZE_FROM=50`).
  - Mantener BatchNormalization congelada — un detalle no obvio que de saltarse degrada notablemente la convergencia.
- **Costo computacional (bajo).** Una vez configurado, el entrenamiento es muy rápido por dos razones: (a) buena parte del backbone permanece congelado y (b) los gradientes solo fluyen por las últimas capas. En GPU consumer-grade, ambas fases terminan en ~90 segundos.
- **Ajuste de hiperparámetros (medio).** El LR de la fase B es el hiperparámetro crítico: un orden de magnitud por encima destruye los pesos preentrenados; un orden por debajo prolonga el entrenamiento sin ganancia. Los demás (dropout, augmentation) tienen impacto secundario.

### 4.5 Conclusión

El experimento demuestra que el fine-tuning de una red preentrenada **no garantiza superar a una arquitectura clásica bien diseñada**, pero ofrece un **trade-off costo/rendimiento extremadamente atractivo**. En el contexto de este dataset, la elección entre uno y otro depende del criterio operacional: si la prioridad es maximizar accuracy y se cuenta con recursos, el CNN Combined es preferible; si la prioridad es iterar rápido o desplegar en hardware modesto, MobileNetV2 fine-tuned es la mejor opción.

Como trabajo futuro se propone (a) probar backbones de mayor capacidad como **ResNet50** o **EfficientNetB0**, (b) descongelar más bloques con LR aún más bajo, y (c) explorar técnicas de regularización específicas para cerrar el gap train/val observado en la fase B.

---

## Anexo — Artefactos generados

| Archivo | Descripción |
|---|---|
| `data/models/cnn_finetune.keras` | Modelo entrenado con mejores pesos restaurados por EarlyStopping. |
| `data/models/cnn_finetune_metrics.json` | Métricas finales en el set de test. |
| `data/models/cnn_finetune_history.json` | Historial de pérdida/accuracy por época (fases A y B). |
| `data/models/cnn_finetune_confusion.npy` | Matriz de confusión 4×4. |
| `data/models/comparativa_finetune.csv` | Tabla comparativa con los tres modelos clásicos. |
| `jupyter/proyecto_brain_tumor_finetuning.ipynb` | Notebook reproducible con la implementación. |
