# Deep Learning - Talleres

Repositorio con los talleres del curso de Deep Learning. El entorno corre JupyterLab dentro de un contenedor Docker para garantizar reproducibilidad.

## Contenido

| Notebook | Descripcion |
|----------|-------------|
| `jupyter/gender-classifier-eda.ipynb` | Analisis exploratorio del dataset Gender Classifier |
| `jupyter/limpieza-de-datos.ipynb` | Limpieza y preprocesamiento de datos |
| `jupyter/variables-categoricas.ipynb` | Tratamiento de variables categoricas |
| `jupyter/train.ipynb` | Entrenamiento del modelo |
| `jupyter/hyperopt_ga.ipynb` | Optimizacion de hiperparametros con GA, CMA-ES, DE y NSGA-II |
| `jupyter/hyperopt_ga_experimentos.ipynb` | 3 experimentos por algoritmo evolutivo (12 configuraciones comparadas) |

## Dependencias

El proyecto usa **Python 3.11** y las siguientes librerias (definidas en `requirements.txt`):

| Categoria | Paquetes |
|-----------|----------|
| Manipulacion de datos | `numpy`, `pandas` |
| Visualizacion | `matplotlib`, `seaborn` |
| ML / Deep Learning | `scikit-learn`, `tensorflow`, `keras` |
| Algoritmos Evolutivos | `deap`, `cma` |
| Jupyter | `jupyterlab`, `ipywidgets` |
| Utilidades | `kagglehub` |

## Requisitos previos

- [Docker](https://docs.docker.com/get-docker/) y Docker Compose
- [Task](https://taskfile.dev/installation/) (task runner)

## Uso con Task

```bash
# Construir la imagen y levantar JupyterLab
task up

# Ver los logs del contenedor
task logs

# Abrir una shell dentro del contenedor
task shell

# Detener el contenedor
task down

# Reconstruir y reiniciar
task restart
```

Una vez ejecutado `task up`, JupyterLab estara disponible en [http://localhost:8888](http://localhost:8888).

## Uso solo con Docker Compose

Si no tienes Task instalado, puedes usar Docker Compose directamente:

```bash
docker compose build
docker compose up -d
```

## Uso sin Docker (local)

Si prefieres no usar Docker, necesitas instalar las dependencias directamente en tu maquina.

### Requisitos

- [Python 3.11+](https://www.python.org/downloads/)
- `pip` (incluido con Python)
- (Recomendado) un entorno virtual para aislar las dependencias

### Instalacion

```bash
# Crear y activar un entorno virtual
python -m venv .venv
source .venv/bin/activate   # Linux / macOS
# .venv\Scripts\activate    # Windows

# Instalar las dependencias
pip install -r requirements.txt
```

### Ejecutar JupyterLab

```bash
jupyter lab
```

JupyterLab se abrira automaticamente en el navegador. Si no, accede a [http://localhost:8888](http://localhost:8888).

## Estructura del proyecto

```
.
├── Dockerfile
├── docker-compose.yml
├── Taskfile.yml
├── requirements.txt
├── data/                  # Datasets (ignorado por git)
└── jupyter/               # Notebooks de los talleres
```
