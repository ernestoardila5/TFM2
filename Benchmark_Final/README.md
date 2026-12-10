# Benchmark_Final — fase 3 del TFM

## Objetivo
Cerrar la evaluación predictiva sin nuevas búsquedas. El plan `frozen_plan.json` se construyó a partir de los CSV y manifiestos auditados de las fases 1 y 2, antes de evaluar el holdout interno. C14 es el modelo principal; MLP C01 es el comparador principal. C06, C04 y C10 son finalistas interpretativas; Cox, DeepSurv y KAN multicapa son comparadores secundarios. No se cambiará el modelo principal según los resultados del holdout.

| Modelo | Pasos fijos (mediana de los mejores pasos interiores) |
|---|---:|
| KAN1L_C14 | 7800 |
| KAN1L_C06 | 7600 |
| KAN1L_C04 | 4800 |
| KAN1L_C10 | 1800 |
| MLP_C01 | 1600 |
| DeepSurv_C02 | 200 épocas |
| KANMulti_C05 | 400 |
| Cox | Ajuste unpenalized original |

Comparadores neuronales seleccionados por media de los 15 Ctd interiores (desempate por menor SD, después ID). Semilla única fija 9501; 1584 pacientes de desarrollo para ajuste; 397 reservados para evaluación. Los workers no reciben tiempos ni eventos de evaluación. Se conservan las clases, optimizadores, pérdidas, normalización por entrenamiento y actualización de grids de las fases anteriores. Para todos los DeepHit finales se aplica de forma uniforme la enmienda de PMF de fase 2: error absoluto de suma <= 1e-4 en float64, sin renormalizar ni cambiar el Ctd principal. Los ocho modelos son nuevos refits; los 865 ajustes anteriores permanecen intactos.

## Instalación Windows CMD
Descomprimir en `C:\Users\ernes\Desktop\UPM\TFM` de modo que quede `TFM\Benchmark_Final\final.py` y las dos carpetas Benchmark anteriores como hermanas. No sobrescribir ningún archivo anterior. Abrir Docker Desktop (se utiliza la imagen histórica DeepSurv, comprobada por ID). Usar el Python 3.13 ya instalado. No instalar nuevas dependencias.

```cmd
cd /d "C:\Users\ernes\Desktop\UPM\TFM\Benchmark_Final"
py -3.13 -B test_final.py
py -3.13 -B -u final.py prepare
py -3.13 -B -u final.py smoke > final_smoke.log 2>&1
powershell -Command "Get-Content final_smoke.log -Tail 10"
```

`prepare` comprueba hashes de los resultados anteriores, fuentes y versiones exactas, vuelve a derivar los ganadores y las medianas de pasos y guarda el manifiesto definitivo. No entrena ni evalúa. `smoke` usa exclusivamente outer 0 / inner 0 del desarrollo, con dos pasos/épocas neuronales y ajuste Cox completo; prueba las ocho rutas y la evaluación, 100 réplicas bootstrap. No son resultados científicos. Esperar `SMOKE PASSED`.

```cmd
py -3.13 -B -u final.py fit > final_fit.log 2>&1
py -3.13 -B final.py status
```

Esperar `Fitted records 8/8 (not integrity check); evaluation: False`. Se guardan los pesos, normalizadores y predicciones, sin evaluar métricas de los 397 pacientes. Si un ajuste falla, conservar logs y reenviar `final_fit.log`; una reanudación con el mismo comando (usar `>>` para conservar log) verifica/reutiliza los trabajos completos. No cambiar semillas, hiperparámetros ni tolerancias para hacer que un resultado sea favorable. Si un lock permanece tras una caída, comprobar que no existe proceso ni contenedor activo antes de eliminar exclusivamente el lock. No modificar código ni manifiesto de un experimento preparado.

```cmd
py -3.13 -B -u final.py evaluate > final_evaluate.log 2>&1
py -3.13 -B -u final.py verify > final_verify.log 2>&1
powershell -Command "Get-Content final_verify.log -Tail 10"
```

`evaluate` comprueba los 8 ajustes y solo entonces utiliza los tiempos/eventos de evaluación para las métricas. `verify` comprueba hashes, entradas, predicciones, normalizadores neuronales, pasos, resultados y recalcula los intervalos. No reentrena. `status` solo cuenta registros. No ejecutar dos operaciones simultáneamente sobre el mismo directorio.

## Estadística
- `nested_paired_descriptive.csv`: diferencias de Ctd exterior de KAN1L frente a cada familia (5 folds). No se consideran independientes.
- `architecture_paired_descriptive.csv`: C14 frente a C06, C04 y C10 en los 15 folds interiores, descriptivos, no test.
- Métrica principal holdout: Ctd estricto histórico, sin medio crédito por empates; versión con medio crédito adicional. Se usa el mismo `metrics.py` original. IPCW a horizonte fijo y Brier integrado secundarios con el mismo intervalo de soporte del entrenamiento. Si el Brier original rechaza supervivencia fuera de su tolerancia, se indica explícitamente y no se reporta esa métrica, sin cambiar el Ctd.
- Bootstrap emparejado ordinario por pacientes (5000 réplicas, semilla 20261209). Los mismos índices remuestreados para todos los modelos. El cálculo usa multiplicidades enteras para contar pares comparables y concordantes, equivalente a duplicar filas. Intervalo percentil bilateral del 95% de Ctd y de C14 menos cada comparador. No remuestreo de pares como si fueran independientes. Contraste principal predefinido C14 menos MLP C01; los otros seis son exploratorios y sus intervalos no ajustan multiplicidad. La incertidumbre es condicional a los modelos ajustados y a la población representada por esta muestra; no incluye variación de inicialización ni entrenamiento. Un intervalo que incluye cero no demuestra equivalencia.
- Sensibilidad PMF del holdout: Ctd con acumulación float32 original, acumulación float64 sin normalizar, y float64 normalizada. No sustituye el resultado principal.
- Opcional, sensibilidad de los 480 ajustes interiores guardados (sin fit y sin consultar outcomes del holdout):

```cmd
py -3.13 -B -u final.py sensitivity > selection_sensitivity.log 2>&1
```

Lee hashes y predicciones anteriores, por lo que puede tardar por disco. No usa los resultados para reabrir el ranking.

## Resultados para revisar
En `outputs\holdout_v1\` enviar `manifest.json`, `evaluation.json`, `evaluation_hashes.json`, `holdout_scores_FINAL.csv`, `holdout_paired_FINAL.csv`, `pmf_sensitivity_FINAL.csv`; en la carpeta principal `final_smoke.log`, `final_fit.log`, `final_evaluate.log`, `final_verify.log`. Si ejecutó sensibilidad, enviar también `outputs\selection_sensitivity_v1\selection_pmf_summary.csv` y `selection_pmf_sensitivity.csv`. No enviar `jobs/` salvo que sea necesario diagnosticar un problema. Conservar pesos locales para interpretación futura.

## Limitaciones
METABRIC fue explorado antes de este protocolo, por lo que el holdout es interno, no externo ni necesariamente virgen históricamente. La ampliación del panel KAN1L se decidió después de la fase 1: su comparación final no es una búsqueda con igual presupuesto. El refit usa pasos congelados en lugar de early stopping sobre holdout. Una semilla no mide estabilidad de entrenamiento; eso se estudia posteriormente sobre desarrollo. No afirmar superioridad estadística de los resultados interiores, equivalencia ni validez clínica. El código se ha probado con datos sintéticos, incluyendo remuestreo explícito y simulación de evaluación/auditoría, pero el smoke real y los entrenamientos deben realizarse en el entorno local original.
