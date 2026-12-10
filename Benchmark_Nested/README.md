# Benchmark Nested CV — TFM METABRIC (fase 1)

**Referencia original: `ernestoardila5/TFM2`, commit `da8f722e5fa5635d38f942385e8e866a898aae0b`.**

Este paquete es una capa de coordinación experimental nueva. No sustituye, borra ni modifica los modelos, scripts, resultados, checkpoints, bibliotecas o experimentos originales. No ejecuta scripts antiguos con código de nivel superior. Importa sus clases y las funciones de construcción de red, normalización, máscaras, pérdidas y actualización de grids. El proceso de cada ajuste tiene su propio directorio de trabajo. Los scripts de interpretabilidad y selección avanzada de KAN 1L quedan para la fase posterior.

## Decisiones congeladas de este protocolo

- METABRIC exclusivamente; las mismas 79 variables del CSV histórico, con los mismos tiempos y etiquetas. Los CSV de KAN y MLP deben coincidir. Verificación de las fuentes contra el commit de referencia y hashes de archivos, configuración, dependencias, imagen Docker y particiones.
- 20% estratificado por indicador de evento reservado para la evaluación posterior. No se evalúa ni se utiliza para elegir modelos en este paquete. Se trata de un holdout de este nuevo protocolo, no una cohorte externa ni un dataset que nunca se haya explorado antes.
- Nested CV de 5 folds exteriores y 3 interiores sobre el otro 80%. Los tests exteriores son disjuntos dentro de esta ronda. Los conjuntos de entrenamiento se solapan: no se consideran réplicas independientes.
- Semillas de partición, panel y ajuste registradas. Mismos índices de pacientes para los cinco modelos en cada fold. Las semillas de inicialización no son nuevas réplicas estadísticas independientes.
- 8 configuraciones fijas por familia neuronal, iguales a lo largo de los folds exteriores. Los espacios históricos de MLP y KAN se mantienen. En KAN se emparejan los hiperparámetros distintos de la profundidad entre 1L y multicapa; las profundidades multi son 3/5 por subred. Panel DeepSurv: configuración histórica y siete nuevas variantes predefinidas de anchura, profundidad, activación, learning rate, dropout y L2. Cox PH sin penalización, QR y eliminación de constantes solo con train. El presupuesto es un benchmark de búsqueda limitado, no una búsqueda global exhaustiva.
- DeepHit: CPU, Adam, batch 32, LR 1e-4, keep_prob .6, alpha=beta=1, gamma=0, máximo 8000, validación cada 200, paciencia 5. KAN: actualizaciones originales del grid cada 400 pasos hasta el paso 4000, con hasta 256 pacientes de train. Se conserva el calendario al reentrenar con menos pasos. Las máscaras se construyen por minibatch con las funciones originales para evitar reservar matrices enormes; el resultado es equivalente a construirlas antes y seleccionarlas por índice.
- Horizonte discreto congelado: 11061 categorías, igual a la dimensión histórica int(9218*1.2) derivada del METABRIC ya estudiado. No se recalcula por test ni se recortan tiempos. Precheck aborta si los tiempos no son enteros o no caben con una categoría posterior para censura. El horizonte NO debe interpretarse en meses sin verificar la unidad del CSV. Los tiempos se manejan en las unidades nativas.
- DeepSurv utiliza la clase Theano/Lasagne original, en la imagen histórica `deepsurv-metabric`. El worker llama a sus funciones originales de pérdida y construcción de optimizador, no reimplementa la red en PyTorch. Máximo 500 epochs, validación cada 100 por Ctd común, en lugar de la selección histórica por pérdida. Se mantiene la tasa de aprendizaje efectiva constante de su rutina histórica (la variable Python de decay se reasigna pero no cambia el shared scalar del grafo). La pérdida histórica asume ausencia de empates temporales; es una limitación conservada, no se oculta. Cox se ajusta con lifelines del entorno moderno, no con el binario histórico; si hay advertencia de convergencia, se detiene sin introducir una penalización silenciosa.
- Selección por media de los tres Ctd de validación (desempate: menor SD muestral y luego ID); checkpoint elegido por Ctd de ese fold. Refit desde cero en todo el desarrollo exterior usando la mediana de los pasos óptimos interiores. Las etiquetas del test no se pasan al worker del refit; se evalúan posteriormente en el coordinador. La normalización se ajusta solo con train; para el refit, con desarrollo exterior.
- Métrica principal: convención histórica de Antolini/DeepHit: evento observado de i, t_i < t_j, comparar CIF_i(t_i)>CIF_j(t_i), empates de predicción cuentan cero. Para Cox/DeepSurv se usa el orden de log-riesgo equivalente cuando la hazard basal de Breslow es positiva; antes del primer evento de train todos son empates. También se reporta la versión con 0.5 por empate. No confundir estos números con Harrell sin verificar sus convenciones.
- Secundarias de test: IPCW C a horizonte fijo tau (riesgo a tau) y Brier integrado IPCW. Intervalo Q10–Q80 de tiempos de train restringido a G>0.1, común a todos los modelos dentro del mismo outer. KM de censura ajustado exclusivamente con train, G(t-) para eventos y G(t) para supervivientes. Cox/DeepSurv: supervivencia con hazard basal de Breslow estimada con train; DeepHit: 1-CIF. No es el weighted C-index histórico de tres horizontes; nombres distintos para evitar mezclarlos. Se informa explícitamente si falta soporte. La integración usa hasta 101 puntos enteros. No se ejecutan tests estadísticos definitivos ni se seleccionan nuevas arquitecturas 1L con el test.
- Coste: 5 ajustes Cox + 4*(5*8*3 + 5)=505 ajustes totales, 25 evaluaciones exteriores. Al reservar 20%, cada inner train contiene aproximadamente 42,7% del total, cada validación interior 21,3%, cada refit exterior 64% y cada test exterior 16%; son porcentajes diferentes al benchmark histórico de 64/16/20. Las cifras se interpretan dentro de este nuevo diseño, no se mezclan directamente con las anteriores.

## Instalación (CMD, Windows)

1. Descomprimir `Benchmark_Nested.zip` en la raíz del TFM, sin sobrescribir las carpetas existentes. Debe quedar `TFM\Benchmark_Nested\benchmark.py`. Opcionalmente crear una rama nueva antes de descomprimir:

```cmd
cd /d "C:\Users\ernes\Desktop\UPM\TFM"
git status
git switch -c tfm-nested-cv
```

Si la rama ya existe, `git switch tfm-nested-cv`. No ejecutar `git reset`, `git clean`, `git push --force` ni borrar resultados antiguos.

2. Usar el intérprete Python que ya funciona con DeepHit-KAN y DeepHit-MLP. Comprobar:

```cmd
cd /d "C:\Users\ernes\Desktop\UPM\TFM\Benchmark_Nested"
python --version
python -c "import torch,numpy,pandas,scipy,sklearn,lifelines,matplotlib,sympy,yaml,tqdm,h5py; print(torch.__version__)"
docker image inspect deepsurv-metabric --format "{{.Id}}"
```

No se debe actualizar automáticamente el entorno histórico. Si no funciona, usar un entorno nuevo aislado (puede instalar versiones distintas y debe pasar smoke):

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements-modern.txt
```

Si la imagen Docker no existe, abrir Docker Desktop y probar el comando histórico (no reconstruir si ya existe):

```cmd
cd /d "C:\Users\ernes\Desktop\UPM\TFM\DeepSurv\experiments"
docker build -t deepsurv-metabric -f deepsurv\Dockerfile.metabric deepsurv
cd /d "C:\Users\ernes\Desktop\UPM\TFM\Benchmark_Nested"
```

La imagen y dependencias antiguas pueden no estar disponibles para reconstrucción; si falla, conservar el entorno actual y revisar la salida. El coordinador monta el código DeepSurv en modo lectura y ejecuta la imagen mediante su ID congelado. No instala ni modifica el código histórico.

3. Pruebas automáticas y preparación sin entrenamiento:

```cmd
python test_protocol.py
python -u benchmark.py prepare
```

`prepare` comprueba el commit, archivos originales y CSV, dependencias, Docker y genera manifest/splits/paneles. Si una fuente no coincide con el commit, se detiene sin restaurarla. No editar el código o entorno después de generar el manifest; cualquier cambio exige un protocolo nuevo o conservar y renombrar la salida completa para evitar mezclar experimentos.

4. Prueba de integración corta (1 outer, 1 inner, 1 configuración por familia neuronal, 2 pasos de ajuste y refit; Cox fit real; 9 ajustes). No son resultados científicos:

```cmd
python -u benchmark.py smoke
```

Salida separada: `outputs\smoke_v1`. Puede ejecutarse por familia con `--family cox`, `--family deepsurv`, `--family mlp`, `--family kan1l`, `--family kanmulti`. La preparación de la ejecución completa está separada; el smoke no modifica su manifest ni resultados.

5. Solo después de que pasen los cinco modelos, iniciar la ejecución completa (sin añadir nuevos scripts):

```cmd
python -u benchmark.py run
```

Es posible ejecutar por familia, outer o limitar nuevos trabajos:

```cmd
python -u benchmark.py run --family cox
python -u benchmark.py run --family deepsurv
python -u benchmark.py run --family mlp
python -u benchmark.py run --family kan1l
python -u benchmark.py run --family kanmulti
python -u benchmark.py run --family kan1l --outer 0 --max-new-jobs 1
python benchmark.py status
```

Estos comandos alternativos **no** hacen falta si se usa `run` completo. Todos reutilizan el mismo manifest. `--threads` (4) y `--predict-batch` (32) son parte del manifest; si se cambian, hacerlo antes de `prepare` y usar los mismos valores en todos los comandos de esa ejecución. No ejecutar dos coordinadores simultáneamente. `--max-new-jobs` permite parar tras ajustes completos. Si se interrumpe dentro de un ajuste, se conserva su carpeta de intento y se vuelve a entrenar desde cero ese ajuste, no desde un punto parcial. Los ajustes completos se reutilizan tras verificar hashes; no se mezclan smoke y full. En caso de apagado abrupto, si queda `RUNNING.lock`, comprobar primero que no hay Python ni contenedor `tfm-nested-*` activos antes de borrar únicamente ese lock. Nunca eliminar carpetas de intentos para solucionar errores.

6. Guardar únicamente los nuevos scripts en Git, si se desea:

```cmd
cd /d "C:\Users\ernes\Desktop\UPM\TFM"
git add Benchmark_Nested
git diff --cached --stat
git commit -m "Nested CV METABRIC - benchmark de cinco familias"
git push -u origin tfm-nested-cv
```

El `.gitignore` local excluye `outputs/` y `.venv/`. Los outputs incluyen matrices y predicciones individuales de pacientes, normalizadores y pesos; no publicarlos en un repositorio público sin comprobar los términos de uso y la privacidad. El paquete no sube ni ejecuta nada automáticamente.

## Salidas

- `outputs/nested_v1/manifest.json`, `splits.json`, `candidate_panels.json`: protocolo, hashes, particiones exactas y candidatos.
- `jobs/<family>/outer_<n>/candidate_<n>/inner_<n>/attempt_<n>/`: request, entrada local, log, pesos, normalizador, predicción, curva de validación en worker_result, configuración, tiempos, hashes en completed.json. Refits en `outer_refit`. Para Cox también coeficientes y baseline; para PH, Breslow de train en refit.
- `jobs/<family>/outer_<n>/selection.json`: resultados y ranking completo de candidatos y configuración seleccionada.
- `all_completed.csv`: puntuaciones de trabajos completos, incluyendo validaciones.
- `outer_scores_partial.csv`: resultados disponibles del test exterior. No usar para ajustar el protocolo a medida que se ejecuta.
- `outer_scores_FINAL.csv` y `model_summary_FINAL.csv`: solo se publican si existen los 25 refits esperados; media, SD muestral, mediana, mínimos, máximos, IPCW, IBS, parámetros, tiempos, número de métricas válidas. Las métricas secundarias tienen horizontes dependientes de train, que quedan registrados; la media es un resumen descriptivo.

## Límites de la validación del paquete

Se verificó sintaxis Python y se ejecutaron ocho tests automáticos con datos sintéticos, incluyendo Ctd y empates, particiones nested, paneles, KM/Breslow, IPCW/IBS e integridad de checkpoints. Se realizó una prueba mecánica MLP con dos pasos usando las clases originales adjuntas, datos sintéticos, horizonte pequeño y un stub de una importación de lifelines que no se utilizó en esa prueba. No se han ejecutado entrenamientos reales de METABRIC, ni se ha podido probar KAN, lifelines o el contenedor histórico en este entorno. Por eso `prepare` y `smoke` en el equipo del TFM son requisitos de integración antes del benchmark completo. Los tests no garantizan ausencia de problemas numéricos en todos los candidatos.

## Próxima fase (fuera de este paquete)

Una vez cerrado el benchmark, utilizar exclusivamente el desarrollo para ampliar la selección de arquitecturas de KAN 1L y compararla con la referencia MLP. El script histórico `compare_KAN1L_architectures.py` permanece intacto: se deberá adaptar para usar las nuevas particiones reservadas, no ejecutarlo tal cual con otra partición. Congelar las decisiones finales, reentrenar los modelos seleccionados y evaluar una sola vez en el holdout de este nuevo protocolo. Los cinco folds exteriores no son independientes (se solapan sus entrenamientos), por lo que su estadística es exploratoria. No hay conclusión de superioridad general fuera de METABRIC.
