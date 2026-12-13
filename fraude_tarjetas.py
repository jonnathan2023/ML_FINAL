# ==============================================================
# Detección de Fraude: Importaciones generales y preparación
# Dataset: Kaggle - mlg-ulb/creditcardfraud (creditcard.csv)
# ==============================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import VotingClassifier, StackingClassifier
import warnings
warnings.filterwarnings("ignore")

# 1. Cargar datos
data = pd.read_csv("creditcard.csv")
print("Dimensiones:", data.shape)
print("Valores nulos:", data.isnull().sum().sum())
print("Duplicados:", data.duplicated().sum())
print(data["Class"].value_counts())

data = data.drop_duplicates()
X = data.drop(columns = "Class")
y = data["Class"]

# 2. Train / Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.3, random_state = 42, stratify = y
)

# 2.1 Balanceo del train (submuestreo 1:10). El test se deja con la proporción real.
train = pd.concat([X_train, y_train], axis = 1)
fraudes = train[train["Class"] == 1]
normales = train[train["Class"] == 0].sample(n = len(fraudes) * 10, random_state = 42)
train_bal = pd.concat([fraudes, normales]).sample(frac = 1, random_state = 42)
X_train = train_bal.drop(columns = "Class")
y_train = train_bal["Class"]
print("Train balanceado:", X_train.shape, "| fraudes:", y_train.sum())

# 3. Función para evaluar e imprimir resultados
resultados = []

def evaluar_modelo_clasificacion(modelo, nombre_modelo, X_test, y_test):
    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]
    print(f"\n--- Resultados: {nombre_modelo} ---")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall (fraudes detectados):", recall_score(y_test, y_pred))
    print("F1:", f1_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))
    print("PR-AUC:", average_precision_score(y_test, y_prob))
    print("Matriz de confusión [[TN FP] [FN TP]]:\n", confusion_matrix(y_test, y_pred))
    if hasattr(modelo, "steps"):
        nombre_paso = modelo.steps[-1][0]
        coeficientes = modelo.named_steps[nombre_paso].coef_[0]
        print(f"\nCoeficientes distintos de cero: {np.sum(coeficientes != 0)} de {len(coeficientes)}")
    resultados.append({"Modelo": nombre_modelo,
                       "Precision": precision_score(y_test, y_pred),
                       "Recall": recall_score(y_test, y_pred),
                       "F1": f1_score(y_test, y_pred),
                       "ROC-AUC": roc_auc_score(y_test, y_prob),
                       "PR-AUC": average_precision_score(y_test, y_prob)})

# ==============================================================
# 4. Modelo 1: Ridge (Regresión logística con penalización L2)
# ==============================================================
pipe_ridge = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", LogisticRegression(penalty = "elasticnet", l1_ratio = 0, solver = "saga", max_iter = 5000))
])
param_ridge = {"ridge__C": [0.001, 0.01, 0.1, 1, 10]}
grid_ridge = GridSearchCV(pipe_ridge, param_ridge, cv = 5, scoring = "f1")
grid_ridge.fit(X_train, y_train)
print("\nMejor C Ridge:", grid_ridge.best_params_)
evaluar_modelo_clasificacion(grid_ridge.best_estimator_, "Ridge", X_test, y_test)

# ==============================================================
# 5. Modelo 2: Lasso (Regresión logística con penalización L1)
# ==============================================================
pipe_lasso = Pipeline([
    ("scaler", StandardScaler()),
    ("lasso", LogisticRegression(penalty = "elasticnet", l1_ratio = 1, solver = "saga", max_iter = 5000))
])
param_lasso = {"lasso__C": [0.001, 0.01, 0.1, 1, 10]}
grid_lasso = GridSearchCV(pipe_lasso, param_lasso, cv = 5, scoring = "f1")
grid_lasso.fit(X_train, y_train)
print("\nMejor C Lasso:", grid_lasso.best_params_)
evaluar_modelo_clasificacion(grid_lasso.best_estimator_, "Lasso", X_test, y_test)

# ==============================================================
# 6. Modelo 3: Elastic Net (mezcla L1 + L2)
# ==============================================================
pipe_enet = Pipeline([
    ("scaler", StandardScaler()),
    ("enet", LogisticRegression(penalty = "elasticnet", solver = "saga", max_iter = 5000))
])
param_enet = {"enet__C": [0.001, 0.01, 0.1, 1, 10],
              "enet__l1_ratio": [0.2, 0.5, 0.8]}
grid_enet = GridSearchCV(pipe_enet, param_enet, cv = 5, scoring = "f1")
grid_enet.fit(X_train, y_train)
print("\nMejores parámetros Elastic Net:", grid_enet.best_params_)
evaluar_modelo_clasificacion(grid_enet.best_estimator_, "Elastic Net", X_test, y_test)

# ==============================================================
# 7. Ensamble: Voting (promedia las probabilidades de los 3 modelos)
# ==============================================================
estimadores = [("ridge", grid_ridge.best_estimator_),
               ("lasso", grid_lasso.best_estimator_),
               ("enet", grid_enet.best_estimator_)]
voting = VotingClassifier(estimators = estimadores, voting = "soft")
voting.fit(X_train, y_train)
evaluar_modelo_clasificacion(voting, "Voting", X_test, y_test)

# ==============================================================
# 8. Stacking (un modelo final combina los 3 modelos)
# ==============================================================
stacking = StackingClassifier(estimators = estimadores,
                              final_estimator = LogisticRegression(max_iter = 1000), cv = 5)
stacking.fit(X_train, y_train)
evaluar_modelo_clasificacion(stacking, "Stacking", X_test, y_test)

# ==============================================================
# 9. Comparación de modelos
# ==============================================================
tabla = pd.DataFrame(resultados).set_index("Modelo").round(4).sort_values("F1", ascending = False)
print("\n===== COMPARACIÓN DE MODELOS =====")
print(tabla)

tabla[["Precision", "Recall", "F1", "PR-AUC"]].plot(kind = "bar", figsize = (10, 5))
plt.title("Comparación de modelos - Detección de fraude")
plt.ylabel("Valor de la métrica")
plt.xticks(rotation = 0)
plt.tight_layout()
plt.show()

# Variables eliminadas por Lasso (coeficiente = 0)
coef_lasso = pd.Series(grid_lasso.best_estimator_.named_steps["lasso"].coef_[0], index = X.columns)
print("\nVariables eliminadas por Lasso:", list(coef_lasso[coef_lasso == 0].index))
