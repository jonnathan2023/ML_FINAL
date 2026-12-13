<p align="center">
  <img src="expo/logo.png" alt="Escudo UNALM" width="140">
</p>

<h1 align="center">Evaluación Continua 2 · Machine Learning</h1>

<p align="center">
  <b>Reglas de asociación, detección de fraude y regresión regularizada</b><br>
  Universidad Nacional Agraria La Molina · Facultad de Economía y Planificación<br>
  Departamento Académico de Estadística e Informática · 2026
</p>

---

**Grupo 2**

| Integrantes |
|---|
| Ccorahua Madera, Leonardo |
| Encinas Álvarez, Miguel Ángel |
| Fuentes Bueno, Fiorella |
| Pedraza Laboriano, Jonnathan Jesús |
| Pizarro de la Torre, Brisa |

**Docente:** Carlos López De Castilla Vásquez

## Presentables

| Material | Enlace |
|---|---|
| Resumen ejecutivo (PDF, 4 páginas) | [`resumen_ejecutivo.pdf`](modelos/informe/resumen_ejecutivo.pdf) |
| Presentación para la exposición | [Abrir en el navegador](https://jonnathan2023.github.io/ML_FINAL/expo/presentacion.html) · [archivo `presentacion.html`](expo/presentacion.html) |
| Informe completo (PDF) | [`informe.pdf`](modelos/informe/informe.pdf) |

## Resultados

| Caso | Algoritmo | Métrica principal | Modelo elegido | Resultado |
|---|---|---|---|---|
| 1. Recomendación de películas | Reglas de Asociación (Apriori) | Lift | Soporte 0.05, reglas de hasta 3 películas, confianza ≥ 0.5 | 1 760 reglas útiles; Lift máximo de 10.6 (*Kill Bill*); ninguna regla con Lift < 1 |
| 2. Fraude con tarjetas | Ensamble y Stacking | Average Precision (PR-AUC) | XGBoost | AP de 0.859 en validación cruzada y 0.824 en el test; detecta 73 de 95 fraudes con 2 falsas alarmas |
| 3. Precio de viviendas | Ridge, Lasso y Elastic Net | RMSE sobre log(precio) | Lasso | RMSE log de 0.126 en validación cruzada y 0.127 en el test; **0.12504 en Kaggle** |

En los tres casos, todo lo que se estima con datos (imputación, escalado, balanceo, filtro de outliers) va dentro de un `Pipeline`, los hiperparámetros se eligen con `GridSearchCV` y el test se usa una sola vez. El detalle de cada caso está en el informe (`modelos/informe/informe.pdf`), el resumen ejecutivo (`modelos/informe/resumen_ejecutivo.pdf`) y la presentación (`expo/presentacion.html`).

## Cómo se cubre la rúbrica

La rúbrica está en `rules/Maq_Apr_ec2_2026_2_Practica.pdf`. Cada punto se responde en estas secciones de los notebooks:

**Caso 1. Recomendación de películas** (`caso1_reglas_asociacion.ipynb`)

| Punto de la rúbrica | Dónde se responde |
|---|---|
| a. Filtrado de datos: solo calificaciones altas (4 o 5 estrellas) | Sección 4 (se comparan `rating >= 4` y la lectura literal 4 y 5) |
| b. Extraer las reglas de asociación | Secciones 6 a 8 y 10 |
| b. ¿Hay reglas con Lift < 1? ¿Qué implicaría? | Sección 9, con el contraste de `ratings_small` en la sección 12 |
| c. ¿Bastan las reglas para un recomendador en producción? Al menos una limitación | Secciones 13 (evaluación fuera de muestra) y 14 |

**Caso 2. Detección de fraude** (`caso2_fraude.ipynb`)

| Punto de la rúbrica | Dónde se responde |
|---|---|
| a. Preprocesamiento y transformación de datos | Secciones 1 a 3 (duplicados, partición estratificada, RobustScaler, balanceo, EDA solo con train) |
| b. Modelado con clasificadores (3) | Secciones 4 a 6: Random Forest + SMOTE, XGBoost y Stacking (XGBoost + Random Forest + MLP) |
| c. Búsqueda de hiperparámetros | Sección 6 (`GridSearchCV` por propuesta) |
| d. Evaluación y comparación | Sección 7 (test, curvas PR y ROC, matrices de confusión, umbral out-of-fold) y sección 8 |

**Caso 3. Precio de viviendas** (`caso3_regularizacion.ipynb`)

| Punto de la rúbrica | Dónde se responde |
|---|---|
| a. Preprocesamiento y transformación de datos | Secciones 2 a 7 (partición, EDA, faltantes, outliers, pipeline y comparación de variantes) |
| b. Modelado con regularización (3) | Sección 8: Ridge, Lasso y Elastic Net, con OLS como base |
| c. Búsqueda de hiperparámetros | Secciones 7 y 8 (`GridSearchCV` con las grillas de clase) |
| d. Evaluación y comparación | Secciones 9 a 11 (validación cruzada, test y Kaggle) |

**Lineamientos generales**

- **Algoritmos obligatorios:** Reglas de Asociación (caso 1), Ensamble y Stacking (caso 2), Ridge, Lasso y Elastic Net (caso 3).
- **Entregables:** resumen ejecutivo (`modelos/informe/resumen_ejecutivo.pdf`, portada y 3 páginas) y un notebook por dataset.
- **Código de clase y hasta 20 % de código diferente:** los notebooks parten de los de `rules/Códigos de referencia`. Lo que va más allá se sustenta en el notebook, en el Anexo A del informe y en la presentación:

| Caso | Extensión al código de clase | Por qué |
|---|---|---|
| 1 | Codificación con poda previa por el principio Apriori | `TransactionEncoder` no cabe en memoria con 265 000 usuarios; el resultado es idéntico |
| 1 | Comparación Apriori vs. FP-Growth | Los apuntes presentan FP-Growth como alternativa eficiente |
| 1 | Contraste con `ratings_small` | Muestra que las reglas con Lift < 1 de la muestra pequeña son ruido |
| 1 | Evaluación fuera de muestra como recomendador | Mide con evidencia si las reglas bastan para recomendar |
| 2 | XGBoost con `scale_pos_weight` | Boosting con regularización y balanceo sin filas sintéticas |
| 2 | Umbral de decisión con predicciones out-of-fold | El corte en 0.5 supone costos iguales para ambos errores |
| 3 | Precio en logaritmo (`TransformedTargetRegressor`) | Precio asimétrico; es la métrica de Kaggle |
| 3 | Filtro de outliers solo al entrenar (`FunctionSampler`) | Evita *data leakage* y permite probar el filtro como un hiperparámetro |
| 3 | Stacking de los tres modelos y envío a Kaggle | Contraste del ensamble y verificación externa |

## Estructura

```
ML_FINAL/
├── data/                         # Datos de Kaggle (no se suben al repositorio, ver abajo)
│   ├── caso1_peliculas/
│   ├── caso2_fraude/
│   └── caso3_viviendas/
├── modelos/
│   ├── caso1_peliculas/
│   │   ├── caso1_reglas_asociacion.ipynb
│   │   └── resultados/           # Tablas (CSV) y gráficos (PNG) que genera el notebook
│   ├── caso2_fraude/
│   │   ├── caso2_fraude.ipynb
│   │   └── resultados/
│   ├── caso3_viviendas/
│   │   ├── caso3_regularizacion.ipynb
│   │   └── resultados/           # Incluye submission.csv y la captura de Kaggle
│   ├── informe/
│   │   ├── informe.qmd           # Informe completo (fuente) → informe.pdf
│   │   ├── resumen_ejecutivo.qmd # Resumen de 4 páginas (fuente) → resumen_ejecutivo.pdf
│   │   ├── preambulo.tex, portada_body.tex, logo.png
│   └── requirements.txt
├── expo/                         # Presentación (presentacion.html) y logo
└── rules/                        # Rúbrica y apuntes del curso
```

## Datos

Los archivos de datos pesan más de 1 GB (por ejemplo, `ratings.csv` tiene 710 MB) y superan el límite de 100 MB por archivo de GitHub, así que no se incluyen. Para reproducir, descárguelos de Kaggle y colóquelos en estas carpetas:

| Carpeta | Dataset de Kaggle | Archivos usados |
|---|---|---|
| `data/caso1_peliculas/` | [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset) | `ratings.csv`, `ratings_small.csv`, `links.csv`, `movies_metadata.csv` |
| `data/caso2_fraude/` | [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | `creditcard.csv` |
| `data/caso3_viviendas/` | [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) | `train.csv`, `test.csv`, `data_description.txt` |

## Cómo reproducir

**1. Entorno de Python (3.12)**

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r modelos/requirements.txt jupyter
```

**2. Notebooks.** Abra cada notebook de `modelos/` con el kernel del entorno `.venv` y ejecútelo completo. Tiempos aproximados: caso 1, 5 minutos; caso 3, 20 minutos. El notebook del caso 2 descarga los datos directamente con `kagglehub` (requiere una cuenta de Kaggle configurada). Todos los procesos aleatorios usan `random_state = 42`.

**3. Informe y resumen ejecutivo.** Abra `modelos/informe/informe.qmd` o `resumen_ejecutivo.qmd` en RStudio y pulse **Render**. Requiere R con los paquetes `readr`, `knitr` y `kableExtra`, y una instalación de LaTeX (por ejemplo, TinyTeX). Los documentos no reentrenan modelos: leen las tablas y gráficos de cada carpeta `resultados/`, así que compilan en menos de un minuto y se actualizan solos si se vuelve a ejecutar un notebook.
