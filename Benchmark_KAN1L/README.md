# TFM · Fase 2: selección de arquitecturas DeepHit-KAN 1L

## Objetivo y alcance

Comparar **32 configuraciones fijas** de la clase original `Model_DeepHit` KAN 1L, utilizando las 15 particiones interiores exactas de `Benchmark_Nested/outputs/nested_v1` (5 outer × 3 inner). No se repite la fase 1, no se hace ningún refit exterior ni se evalúa el holdout de 397 pacientes. El conjunto de desarrollo es el mismo de 1.584 pacientes. Estos resultados son puntuaciones de selección, no resultados de test independientes. Las 15 validaciones están correlacionadas; no deben tratarse como 15 réplicas independientes.

La fase 1 ya completó 505 trabajos. Se reutilizan sus 120 fits interiores KAN 1L, con comprobación de archivos y recomputación de Ctd. Se ejecutan 360 fits nuevos. Total de selección: 480. Los cinco refits exteriores KAN 1L de fase 1 permanecen intactos y no se usan para seleccionar las nuevas arquitecturas. Las arquitecturas históricas se incluyen por su interés previo, no se reutilizan sus puntuaciones o checkpoints antiguos (particiones incompatibles).

## Panel de candidatos

| IDs (0-based) | Nº | Procedencia | Fits nuevos |
|---|---:|---|---:|
| 00–07 | 8 | Panel fijo KAN1L de nested_v1 | 0 (120 reutilizados) |
| 08–15 | 8 | Mismo hiperparámetro que 00–07 excepto k=1↔3 | 120 |
| 16–20 | 5 | Ganadores históricos O0_RS04, O1_RS07, O2_RS07, O3_RS08, O4_RS01 | 75 |
| 21–25 | 5 | Contrapartes k=1↔3 de 16–20 | 75 |
| 26–31 | 6 | Variantes de anchura aditiva y nodos multiplicativos shared de 02,04,06 | 90 |
| Total | 32 | 13 pares de k y 6 contrastes adicionales | 360 |

Los ganadores históricos se han leído del commit `da8f722e5fa5635d38f942385e8e866a898aae0b`, ruta `DeepHit-KAN/DeepHit/METABRIC/results_KAN1L_CTD/itr_*/hyperparameters_log.json`, y de `compare_KAN1L_architectures.py` para sus identificadores. Se comprueba también contra los JSON históricos locales cuando existen. El panel se congela antes de ejecutar la fase 2. Los hiperparámetros permanecen dentro del espacio de búsqueda original. Los contrastes de multiplicación mantienen el número de nodos aditivos y cambian el número de multiplicativos, por lo que también cambia la anchura total; no son una ablación a igual número de parámetros. Cambiar k también cambia el número de coeficientes. No se pretende una búsqueda exhaustiva ni una optimización de todos los factores de forma independiente.

## Qué se conserva

Se llama directamente a `Benchmark_Nested/benchmark.py:execute`, que a su vez ejecuta el mismo `fit_worker.py` y `metrics.py` de fase 1, y las clases originales de `DeepHit-KAN/DeepHit`. No se copia ni modifica ninguna red o función de pérdida. Se mantienen los hiperparámetros fijos (alpha=beta=1, gamma=0, Adam, lr=1e-4, minibatch=32, keep_prob=.6), el horizonte 11061, normalización por train, máscaras originales, actualizaciones de grid (hasta 4000 pasos, cada 400; 256 muestras), 8000 pasos máximos, validación cada 200, paciencia 5 y Ctd histórico estricto (ties=0), con variante half-ties complementaria. Las semillas, hilos y batch de predicción se leen del manifiesto de fase 1. Los hashes de la versión realmente ejecutada y del CSV de 505 trabajos se fijan en el código; si algo no coincide, se detiene sin cambiar archivos. No se usa Docker ni se necesitan nuevas dependencias.

## Instalación Windows (CMD)

Descomprimir el ZIP en `C:\Users\ernes\Desktop\UPM\TFM` (no dentro de Benchmark_Nested). Deben existir las dos carpetas hermanas `Benchmark_Nested` y `Benchmark_KAN1L`. Conservar todos los archivos originales, incluidos `Benchmark_Nested/outputs/nested_v1/jobs/` y `benchmark.py` ya corregido. No recrear el benchmark de fase 1 ni editar sus CSV/JSON.

```cmd
cd /d "C:\Users\ernes\Desktop\UPM\TFM\Benchmark_KAN1L"
py -3.13 -B test_architecture.py
py -3.13 -B -u architecture.py prepare
py -3.13 -B -u architecture.py smoke
```

`prepare` no entrena. Comprueba los 120 registros originales, hashes de artefactos, solicitudes exactas, inputs (incluyendo etiquetas), normalizadores, predicciones y concordancia recalculada. Puede tardar más que la preparación de fase 1 debido a leer muchos archivos. Debe acabar con `PREPARED; no training`, 120/480 registrados, 8 candidatos completos, y espacio libre. Recomendación: disponer de al menos 15 GiB de espacio libre, preferiblemente 20 GiB; el espacio necesario exacto depende de la compresión y el tamaño de las redes.

`smoke` usa dos candidatos nuevos, uno k=1 y otro k=3, en outer 0 / inner 0, con solo 2 iteraciones. Verifica los artefactos y Ctd. Termina con `SMOKE PASSED 2/2; no scientific results; separate directory`. No incorporar las puntuaciones de smoke a la memoria.

Tras superar todo lo anterior:

```cmd
py -3.13 -B -u architecture.py run > kan1l_selection_run.log 2>&1
```

Para ver la salida en directo, otra ventana CMD:

```cmd
cd /d "C:\Users\ernes\Desktop\UPM\TFM\Benchmark_KAN1L"
powershell -Command "Get-Content kan1l_selection_run.log -Wait -Tail 30"
```

Estado desde otra terminal:

```cmd
py -3.13 -B architecture.py status
```

El estado solo cuenta registros; la auditoría profunda la hace `verify`. La ejecución guarda los resultados de cada trabajo de forma atómica; un trabajo incompleto no cuenta. Para continuar tras una interrupción controlada (Ctrl+C), usar el mismo comando, añadiendo al log en vez de sobrescribirlo:

```cmd
py -3.13 -B -u architecture.py run >> kan1l_selection_run.log 2>&1
```

Opcionalmente, para comprobar un entrenamiento completo y después continuar:

```cmd
py -3.13 -B -u architecture.py run --max-new-jobs 1
```

No borrar archivos ni abrir otro `run` concurrente. Si una interrupción abrupta deja `RUNNING.lock`, comprobar primero que no hay ningún proceso de esta fase o worker activo; solo entonces retirar ese archivo de bloqueo. No borrar `jobs/` ni el ledger. Los intentos incompletos quedan guardados y se inicia uno nuevo. No hay reanudación a mitad de entrenamiento.

## Resultados

En `Benchmark_KAN1L/outputs/kan1l_selection_v1/`:

- `manifest.json`: versión, fuentes, protocolo, panel, pares, particiones y hashes de fase 1.
- `splits.json`: exactamente las particiones de fase 1.
- `candidate_panels.json`: los 32 candidatos, incluyendo origen y configuración completa.
- `matched_pairs.json`: 19 contrastes a un solo hiperparámetro.
- `reuse_ledger.json`: referencias, firmas y hashes de los 120 trabajos originales; no se copian ni borran sus pesos.
- `all_completed.csv`: 480 registros al acabar, con origen `reused` o `new` y ruta de trabajo.
- `architecture_summary_PARTIAL.csv` / `architecture_summary_FINAL.csv`: ranking únicamente de candidatos con las 15 validaciones completas. Ctd medio, dispersión, mínimo, máximo, métricas de empates, parámetros, tiempo y pasos.
- `paired_contrasts_FINAL.csv`: comparación emparejada de los 19 pares, con k=3 menos k=1 para splines y variante menos ancla para los demás. Solo descriptiva.
- `paired_contrasts_by_fold_FINAL.csv`: las 285 diferencias de validación emparejadas.
- `shortlist_FINAL.json`: top 3 por media Ctd, mejor k=1, mejor k=3, mejor configuración puramente aditiva, y contraparte k del líder si está en el diseño. Se eliminan duplicados. Es una lista provisional para decidir análisis posteriores, no una selección basada en test.
- `jobs/kan1l/...`: nuevas solicitudes, pesos, normalizadores, PMF, historial, logs, hashes y datos de cada trabajo. Las referencias de los trabajos reutilizados apuntan a su ubicación original.

`architecture_summary_FINAL.csv` aparece únicamente cuando los 480 trabajos están completos. El ranking usa la media aritmética de los 15 mejores Ctd de validación, desempate por menor desviación típica muestral y luego ID. No se usa test para elegir. También se ofrece Ctd agregado ponderado por pares dentro de fold (sin comparar pacientes de diferentes modelos/folds); es descriptivo y no el criterio de selección.

## Auditoría final

```cmd
py -3.13 -B -u architecture.py verify > kan1l_verify.log 2>&1
```

Debe acabar con `VERIFIED all 480 records, artifacts, inputs, normalizers and recomputed Ctd; not a new test evaluation`. Verifica hashes y recalcula Ctd de las predicciones guardadas (no vuelve a entrenar ni genera predicciones desde los pesos). El worker original ya restaura sus pesos y genera esas predicciones durante el entrenamiento. Para revisión, enviar los JSON/CSV de resumen, el log principal y el log de verificación, no los checkpoints masivos inicialmente.

## Siguiente fase (no incluida)

Tras revisar estos resultados, decidir y congelar arquitecturas finalistas, el presupuesto de refit y el protocolo estadístico antes de evaluar el holdout. No tratar los resultados de selección como estimaciones de generalización, ni elegir candidatos según su Ctd exterior previo. El holdout pertenece a METABRIC, históricamente explorado; no es una cohorte externa independiente. Los scripts previos de continuidad, estabilidad, representatividad y reconstrucción permanecen disponibles; deberán adaptarse a los checkpoints finalmente seleccionados. No modificar esos scripts en esta fase.

## Validación realizada al preparar el paquete

Ocho tests automatizados con los CSV/JSON reales enviados por el usuario y el código exacto de Benchmark_Nested (incluida la corrección de rutas). Pruebas de panel, particiones, ranking original, pares, rechazo de contaminación, integridad/recálculo con artefactos sintéticos, simulación de 360 trabajos y reanudación. No se ha ejecutado un entrenamiento real nuevo en el entorno de creación del paquete: los dos smoke tests y la verificación de los artefactos reales se ejecutan en el ordenador del usuario.
