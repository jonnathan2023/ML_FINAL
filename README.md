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

## Resultados

| Caso | Algoritmo | Métrica principal | Modelo elegido | Resultado |
|---|---|---|---|---|
| 1. Recomendación de películas | Reglas de Asociación (Apriori) | Lift | Soporte 0.05, reglas de hasta 3 películas, confianza ≥ 0.5 | 1 760 reglas útiles; Lift máximo de 10.6 (*Kill Bill*); ninguna regla con Lift < 1 |
| 2. Fraude con tarjetas | Ensamble y Stacking | Average Precision (PR-AUC) | XGBoost | AP de 0.859 en validación cruzada y 0.824 en el test; detecta 73 de 95 fraudes con 2 falsas alarmas |
| 3. Precio de viviendas | Ridge, Lasso y Elastic Net | RMSE sobre log(precio) | Lasso | RMSE log de 0.126 en validación cruzada y 0.127 en el test; **0.12504 en Kaggle** |

En los tres casos, todo lo que se estima con datos (imputación, escalado, balanceo, filtro de outliers) va dentro de un `Pipeline`, los hiperparámetros se eligen con `GridSearchCV` y el test se usa una sola vez. Los aportes que van más allá del código de clase están marcados con **[NUEVO]** en los notebooks.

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
├── expo/                         # Material de la exposición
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
