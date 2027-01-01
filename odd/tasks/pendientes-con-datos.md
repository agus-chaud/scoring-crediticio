# Pendientes que necesitan `02_datos/`

Estado: pendiente. Nada de esto se aplicó. Los números vienen de una copia pública del mismo dataset
(`ds4bjorge/caso_riesgos`, con las mismas primeras filas que el notebook 01), con otra partición
train/validación. Hay que repetirlos con los datos locales antes de decidir.

## 1. Confirmar que la validación externa tiene préstamos repetidos

El README cuenta 41.895 `id_cliente` de validación que también están en train. El notebook 01 parte los datos
sin semilla, así que si se ejecuta dos veces y queda un archivo de cada ejecución, se repite cerca del 70% de la
validación (unos 42.000 de 60.000). En la copia pública pasa lo mismo: 42.073 repetidos, y son filas idénticas.

- [ ] Comprobarlo:
  ```python
  t = pd.read_pickle("02_datos/03_Entrenamiento/train.pkl").set_index("id_cliente")
  v = pd.read_pickle("02_datos/02_Validacion/validacion.pkl").set_index("id_cliente")
  ids = t.index.intersection(v.index)
  print(len(ids), t.loc[ids].equals(v.loc[ids]))   # True = son los mismos préstamos
  ```
- [ ] Si da `True`: agregar `random_state=42` al `sample` del notebook 01, regenerar los dos archivos y volver a
  ejecutar los notebooks 02 a 08, el reentrenamiento y la validación externa.

Efecto medido en la copia pública (AUC de PD):

| Modelo | Validación completa | Solo préstamos no vistos |
| --- | --- | --- |
| Logística con splines | 0,7105 | 0,7033 |
| `HistGradientBoostingClassifier` sin ajustar | 0,7305 | 0,7013 |

Esto explicaría la discrepancia abierta entre DEC-013 y DEC-015: la ventaja del boosting viene de préstamos que ya vio.

## 2. Repetir la prueba del signo de `tipo_interes`

Efecto de un punto más de tasa (log-odds), regresión logística lineal:

| Target | Con `rating` y tasa | Sin `rating` |
| --- | --- | --- |
| Préstamos en curso contados como buenos (versión vieja) | −0,113 | +0,070 |
| Solo préstamos terminados (versión actual) | +0,041 | +0,097 |

- [ ] Repetir la tabla con los datos locales.
- [ ] Decidir si se saca `rating` o `tipo_interes`. En la copia, AUC en préstamos no vistos: los dos 0,7033;
  sin `rating` 0,7029; sin `tipo_interes` 0,7023; sin ninguno 0,6931.

## 3. EAD y LGD: no pasar a `absolute_error` sin revisar el promedio

DEC-011 propone llevar a producción los modelos con `loss='absolute_error'`. Ese error apunta a la mediana, y la
pérdida esperada necesita el promedio. En la copia, el EAD promedio real es 0,686: producción predice 0,693 y la
versión con error absoluto 0,727.

- [ ] Comparar predicción media contra valor real medio antes de cambiar el artefacto.
- [ ] Evaluar LGD constante (el promedio de train): el modelo actual casi no la mejora.

## 4. Elegir el umbral de corte

- [ ] Calcular el umbral con el método que se elija, sobre préstamos no vistos.
