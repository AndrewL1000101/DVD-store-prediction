# Predicción de la duración de alquiler de DVD

Proyecto de aprendizaje automático para estimar cuántos días conservará un cliente un DVD alquilado. La predicción podría ayudar a planificar el inventario de una tienda de alquiler.

El análisis y el entrenamiento están documentados en [`notebook.ipynb`](notebook.ipynb), con los datos de [`rental_info.csv`](rental_info.csv).

## Objetivo

Predecir `rental_length_days`, calculado como la diferencia en días entre las fechas de devolución y alquiler. El enunciado original propone como meta un error cuadrático medio (MSE) de 3 o menos en el conjunto de prueba.

## Datos

El archivo `rental_info.csv` contiene fechas de alquiler y devolución, precio, tarifa, año de estreno, duración de la película, coste de reemplazo, características especiales y variables indicadoras para las clasificaciones NC-17, PG, PG-13 y R. También incluye variables cuadráticas precalculadas para algunos campos numéricos.

Durante el preprocesamiento, el notebook crea estas variables:

- `rental_length_days`: variable objetivo, derivada de las fechas de alquiler y devolución.
- `deleted_scenes` y `behind_the_scenes`: indicadores de esas características especiales.

Las fechas, la variable de texto `special_features` y el objetivo se excluyen de las variables predictoras.

## Metodología

El notebook:

1. Divide los datos en entrenamiento y prueba, reservando el 20 % para prueba (`random_state=9`).
2. Escala las variables y utiliza Lasso para seleccionar características.
3. Compara regresión lineal, árbol de decisión, bosque aleatorio, K vecinos y Lasso mediante validación cruzada de 3 particiones.
4. Ajusta un `DecisionTreeRegressor` mediante búsqueda aleatoria de hiperparámetros.
5. Calcula el MSE sobre el conjunto de prueba.

## Resultado registrado

La búsqueda del árbol de decisión seleccionó estos hiperparámetros:

- `max_depth`: 10
- `min_samples_split`: 15
- `min_samples_leaf`: 4

El mejor puntaje de validación cruzada registrado es **0.6508** (el puntaje predeterminado de regresión de scikit-learn, R²). El notebook calcula el MSE de prueba, pero no imprime ni guarda ese valor; por ello, el archivo no permite confirmar si se alcanzó la meta de MSE ≤ 3.

## Requisitos

- Python 3
- pandas
- NumPy
- scikit-learn
- Jupyter Notebook

Instala las dependencias con:

```bash
pip install pandas numpy scikit-learn jupyter
```

## Cómo ejecutar

Clona o descarga el repositorio y, desde su carpeta, inicia Jupyter:

```bash
jupyter notebook notebook.ipynb
```

Ejecuta las celdas en orden. El notebook espera encontrar `rental_info.csv` en la misma carpeta.

## Licencia

Este proyecto se distribuye bajo la licencia MIT. Consulta el archivo [`LICENSE`](LICENSE).
