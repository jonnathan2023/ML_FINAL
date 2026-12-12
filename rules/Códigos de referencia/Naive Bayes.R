# Cargar librerías
library(naivebayes)
library(caret)
library(readxl)

# ============================================================
# 1. Importar el dataset
# ============================================================

# Establecer el tipo correcto para las variables
df$ingreso <- as.double(df$ingreso)
df$fuma <- as.factor(df$fuma) # Binaria como factor (o dejar como 0/1)
df$nivel_educativo <- as.factor(df$nivel_educativo) # Categórica como factor
df$num_visitas <- as.integer(df$num_visitas)
df$clase <- as.factor(df$clase)

print(paste("Dimensiones del dataset:", paste(dim(df), collapse = " x ")))
print("Distribución de clases:")
print(prop.table(table(df$clase)))
print("Primeras Observaciones:")
print(head(df))

# ============================================================
# 2. Train / Test
# ============================================================

set.seed(123)
train_index <- createDataPartition(df$clase, p = 0.7, list = FALSE)
train <- df[train_index, ]
test  <- df[-train_index, ]

print(paste("Train:", nrow(train), " | Test:", nrow(test)))

# ============================================================
# 3. Entrenamiento del modelo
#    naive_bayes detecta automáticamente:
#    - 'ingreso' (dbl) -> Gaussian
#    - 'fuma' (factor con 2 niveles) -> Bernoulli/Categorical
#    - 'nivel_educativo' (factor) -> Categorical
#    - 'num_visitas' (int) -> Poisson (si usepoisson = TRUE)
# ============================================================

modelo <- naive_bayes(clase ~ ., data = train, usepoisson = TRUE, laplace = 1)

# Ver qué distribución se asignó a cada variable
print("Distribuciones detectadas por variable:")
print(get_cond_dist(modelo))
modelo

# ============================================================
# 4. Predicción y Evaluación
# ============================================================

pred <- predict(modelo, newdata = test[, names(test) != "clase"], type = "class")

# Matriz de confusión y accuracy
cm <- confusionMatrix(pred, test$clase)
print(cm)

# Probabilidades posteriores (opcional)
probs <- predict(modelo, newdata = test[, names(test) != "clase"], type = "prob")
print("Primeras 5 filas de probabilidades posteriores:")
print(head(probs))

# ============================================================
# 5. Validación Cruzada (usando caret)
# ============================================================

ctrl <- trainControl(method = "cv", number = 5, savePredictions = "final")

# Separar las variables predictoras y la variable respuesta
x_train <- train[, names(train) != "clase"]
y_train <- train$clase

# Entrenar con validación cruzada usando la interfaz x, y
set.seed(123)
modelo_cv <- train(
  x = x_train,
  y = y_train,
  method = "naive_bayes",
  trControl = ctrl,
  tuneGrid = expand.grid(
    laplace = c(0.5, 1, 2),
    usekernel = FALSE,
    adjust = 1
  ),
  usepoisson = TRUE
)

# Verificar que las distribuciones se asignaron correctamente
print(modelo_cv)
print(modelo_cv$finalModel)

# Predicción en test (caret reentrena con el mejor laplace en todo train)
pred_caret <- predict(modelo_cv, newdata = test)
cm_caret <- confusionMatrix(pred_caret, test$clase)
print(cm_caret)
