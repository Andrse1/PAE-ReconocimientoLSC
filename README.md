# Reconocimiento de Lengua de Señas Colombiana (LSC70) — seis arquitecturas

Comparación controlada de seis arquitecturas de reconocimiento de señas sobre el
dataset **LSC70**, usando las variantes `LSC70AN` (cuerpo completo, 640×480) y
`LSC70ANH` (recorte de manos, 120×120).

Los seis modelos comparten **exactamente** el mismo indexado, los mismos pliegues
de validación cruzada, el mismo aumento de datos y las mismas métricas, de modo
que las diferencias que se observen son atribuibles a la arquitectura y no al
montaje experimental.

El proyecto tiene **dos variantes**, en carpetas hermanas, que solo se
diferencian en el **backbone de los modelos 1–4**:

Todo lo que no indique un backbone concreto aplica a las dos. Ver
[Historial de cambios y diferencias entre carpetas](#historial-de-cambios-y-diferencias-entre-carpetas).

---

## Archivos

| Archivo | Contenido |
|---|---|
| `datos_comun.py` | **Tratamiento general de los datos** + maquinaria compartida: indexado, aumento de datos, dimensionamiento, validación cruzada agrupada, métricas, early stopping, bucle de entrenamiento y gráficas. |
| `01_cnn_lstm.py` | Backbone 2D¹ (ImageNet) por frame + **LSTM** unidireccional. |
| `02_cnn_bilstm.py` | Backbone 2D¹ por frame + **BiLSTM** + atención multi-cabeza. |
| `03_cnn_gnn.py` | Backbone 2D¹ por frame + **GNN** espacio-temporal (ST-GCN con adyacencia adaptativa). |
| `04_corrnet_plus.py` | **CorrNet+** (Hu et al., arXiv:2404.11111), configuración de mejor desempeño del artículo. Con VGG-16¹ cambia el backbone, así que ya no es la configuración exacta. |
| `05_swin_transformer.py` | **Swin Transformer-Tiny** según *Sensors* 2026, 26, 524. |
| `06_vision_mamba.py` | **Vision Mamba / VMamba** (bloques VSS + SS2D) según el mismo artículo. |
| `comparar_modelos.py` | Tabla y gráficas comparativas a partir de los resultados ya generados. |
| `_test_rapido.py` | Pruebas de humo: corrección del escaneo selectivo + forward/backward de los seis. |
| `_bench.py` | Velocidad y memoria por paso; estima la duración de una validación cruzada. |
| `_bench_datos.py` | Rendimiento de la carga de datos (decodificación + aumento). |
| `_a_cuadernos.py` | Regenera los `.ipynb` a partir de los `.py`. |

Cada archivo existe en **dos formatos**: `.py` y `.ipynb`. Los cuadernos son una
segmentación mecánica de los scripts, con el **código idéntico instrucción por
instrucción** (verificado comparando los árboles sintácticos). Lo único que
cambia es la presentación: el docstring del módulo y los títulos de sección
pasan a celdas markdown, y cada `def`/`class` va en su propia celda.

---

## Cómo se usa

```bash
# Verificar el entorno (no entrena nada)
python datos_comun.py          # indexa, valida los pliegues, dibuja la distribución
python _test_rapido.py         # comprueba que los seis modelos corren
python _bench.py               # mide velocidad y memoria

# Entrenar un modelo (validación cruzada completa de 5 pliegues)
python 01_cnn_lstm.py
python 04_corrnet_plus.py

# Variantes
python 05_swin_transformer.py --modalidad AN     # solo cuerpo  (LSC70AN)
python 05_swin_transformer.py --modalidad ANH    # solo manos   (LSC70ANH)
python 05_swin_transformer.py --modalidad dual   # ambos (por defecto)
python 02_cnn_bilstm.py --rapido                 # prueba de humo: 2 pliegues, 2 épocas
python 01_cnn_lstm.py --gpu 1                    # entrenar en la GPU 1

# Comparar lo ya entrenado
python comparar_modelos.py
```

Opciones comunes a los seis modelos: `--modalidad`, `--gpu`, `--epocas`, `--lote`, `--lr`,
`--paciencia`, `--pliegues`, `--workers`, `--semilla`, `--sin-amp`, `--rapido`.

## Decisiones de diseño que conviene conocer

### La unidad de muestra es la secuencia, no el frame

Cada carpeta `PerXX/<clase>/` contiene **6 frames de la misma seña ejecutada por
la misma persona**. Tratarlos como 6 muestras independientes —como se hizo en
trabajos previos de este proyecto— produce fuga de información (frames casi
idénticos repartidos entre entrenamiento y validación) y destruye la dimensión
temporal que LSTM, BiLSTM, GNN y CorrNet+ precisamente modelan.

Aquí cada muestra es un tensor `[T=6, 3, H, W]` con una sola etiqueta:
**2.584 secuencias, 37 clases, 70 personas**.

### Validación cruzada agrupada por persona

5 pliegues con `StratifiedGroupKFold` usando la persona como grupo. Dentro del
conjunto de entrenamiento de cada pliegue se apartan ~15 % de las *personas* como
partición de validación, que es la única que gobierna el early stopping. El
pliegue de prueba nunca influye en la selección del modelo.

```
Pliegue k:  train 48 personas | val 8 personas | test 14 personas
```

El script verifica con un `assert` que ninguna persona aparece en dos particiones.

### Aumento de datos con coherencia temporal

Los 6 frames de una secuencia reciben **los mismos parámetros** de transformación
geométrica y fotométrica. `torchvision.transforms.v2` muestrea los parámetros una
sola vez por llamada, así que al pasar un tensor `[T,3,H,W]` esto se cumple de
forma natural. Transformar cada frame por separado inyectaría un movimiento
artificial que destruiría la trayectoria corporal.

**No se aplica volteo horizontal.** En lengua de señas puede cambiar el
significado o producir una mano dominante antinatural. Las rotaciones se limitan
a ±7°, siguiendo la advertencia del artículo de *Sensors* de que rotaciones
grandes alteran la orientación de la mano y con ella la etiqueta.

### Regularización elegida

1. **AdamW** (weight decay desacoplado, 0.05) — el regularizador principal
2. **Label smoothing** 0.1 — evita sobreconfianza con 37 clases
3. **Dropout** 0.3 en las cabezas temporales
4. **DropPath** (profundidad estocástica) 0.1 en los bloques profundos
5. **Aumento de datos**, incluido `RandomErasing`
6. **Early stopping** con restauración de los mejores pesos
7. **Recorte de norma de gradiente** a 5.0

Con 2.584 muestras y 37 clases el riesgo dominante es el sobreajuste a la
identidad del señante, no la falta de capacidad. Se descartan **Mixup y CutMix**:
mezclar dos glosses produce una imagen sin significado y una etiqueta blanda
engañosa.

---

## Sobre el WER — léase antes de interpretar los resultados

El WER se calcula con la **distancia de Levenshtein completa**,
`WER = (S + I + D) / N`, con una frase por muestra.

Pero en reconocimiento **aislado** cada muestra contiene exactamente un gloss, así
que hipótesis y referencia tienen siempre la misma longitud: no hay inserciones ni
borrados, y el WER **degenera matemáticamente en la tasa de sustitución**, es
decir `WER = 1 − Accuracy`.

> Se probó también a agrupar las predicciones por persona en pseudo-frases, y se
> **descartó**. El alineamiento de Levenshtein busca el coste mínimo, y a veces
> un borrado más una inserción salen más baratos que varias sustituciones
> (`ref=[A,B,C]`, `hip=[X,A,B]`: 3 errores por sustitución, 2 por alineamiento).
> Como el orden de esa pseudo-frase es arbitrario —es el orden en que se
> recorren las clases, no una frase real— eso rebajaba el WER de forma
> artificial y siempre a favor del modelo. Medido: 0.9318 frente a
> `1 − Accuracy = 0.9334`.

Se implementa de forma correcta (no como `1 - acc`) para que sea reutilizable si
se pasa a reconocimiento continuo, y se reporta porque es la métrica estándar del
área y la que usan los resultados previos de este proyecto. **Pero no aporta
información adicional al Accuracy en este montaje.** Las tres métricas realmente
independientes aquí son Accuracy y Recall macro; la diferencia entre ambas sí es
informativa, porque mide cuánto se degrada el modelo en las clases minoritarias.

---

## Coste computacional medido (RTX A5000, modalidad `dual`)

Medido el **2026-11-20** con la configuración actual de cada archivo (cuerpo a
**480 px**, manos a **120 px**), con tensores sintéticos y bfloat16, en una sola
GPU. Es solo el cómputo del modelo (forward + backward + optimizador), sin la
carga de datos:

| Modelo | Backbone | Parámetros | Lote | ms/paso | VRAM pico | min/época (GPU) | Épocas | h / 5 pliegues* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CNN + LSTM | ResNet-18 | 27.1 M | 16 | 220 | 5.9 GiB | 0.41 | 60 | 2.1 |
| CNN + LSTM | VGG-16 | 34.2 M | 16 | 1567 | 19.4 GiB | 2.90 | 60 | 14.5 |
| CNN + BiLSTM | ResNet-18 | 37.7 M | 16 | 223 | 6.1 GiB | 0.41 | 60 | 2.1 |
| CNN + BiLSTM | VGG-16 | 44.7 M | 16 | 1522 | 19.6 GiB | 2.81 | 60 | 14.0 |
| CNN + GNN | ResNet-18 | 24.3 M | 16 | 229 | 6.0 GiB | 0.42 | 60 | 2.1 |
| CNN + GNN | VGG-16 | 31.4 M | 16 | 1542 | 19.5 GiB | 2.85 | 60 | 14.3 |
| CorrNet+ | ResNet-18 | 80.3 M | 8 | 225 | 5.9 GiB | 0.83 | 80 | 5.5 |
| CorrNet+ | VGG-16 | 90.5 M | 8 | 659 | 14.2 GiB | 2.43 | 80 | 16.2 |
| Swin-T | propio | — | 8 | 550 | 17.9 GiB | 2.03 | 50 | 8.5 |
| Vision Mamba | sin preentrenar | — | 6 | — | **no cabe** (~107 GiB) | — | 50 | — |

\* Cota superior, suponiendo que se agotan todas las épocas. El early stopping
normalmente recorta bastante. Con `--modalidad AN` o `ANH` los tiempos se reducen
aproximadamente a la mitad. Vision Mamba a 480 px no cabe en 24 GB: ver la
limitación 3 más abajo.

**El cuello de botella depende del backbone:**

- **ResNet-18:** en los modelos ligeros la carga de datos puede pesar tanto como
  la GPU (se midieron ~0.5 min/época adicionales en modo `dual` con 8
  trabajadores con `_bench_datos.py`, con la resolución anterior).
- **VGG-16:** el límite es la GPU. Los modelos 1–3 ocupan ~19.5 GiB: solo cabe
  uno por GPU y no conviene subir `--lote`.

Por el peso de la carga de datos, el módulo común incorpora estas optimizaciones
medidas, documentadas en `datos_comun.py`:

- `Image.draft` decodifica los JPEG de 640×480 a 320×240 directamente desde los
  coeficientes DCT: **2.40 → 1.04 ms/imagen**.
- `RandomResizedCrop` va primero y sustituye al par `Resize`+`Crop`: una sola
  interpolación en lugar de dos.
- Los trabajadores devuelven **uint8** y la normalización ImageNet se hace en la
  GPU: 1.1 MB por secuencia dual a través de IPC en vez de 4.5 MB.
- `torch.set_num_threads(1)` en cada trabajador, sin lo cual los 8 procesos
  lanzan cientos de hilos que se estorban y el cargador no escala.

---

## Tres limitaciones que afectan a la comparación

1. **Vision Mamba entrena desde cero.** No existe un checkpoint de VMamba-Tiny en
   torchvision, y la implementación oficial depende del kernel CUDA
   `selective_scan_cuda` (paquete `mamba-ssm`), que exige compilar extensiones.
   `06_vision_mamba.py` implementa el escaneo selectivo solo con PyTorch, y por
   tanto parte de pesos aleatorios mientras que los otros cinco modelos parten de
   ImageNet. **Es su principal desventaja en esta comparación y hay que decirlo
   al interpretar los resultados**: el artículo de *Sensors* lo reporta como el
   mejor de los tres, pero allí sí estaba preentrenado. La constante `RUTA_PESOS`
   permite cargar un checkpoint compatible si se dispone de uno.

2. **CorrNet+ está adaptado de reconocimiento continuo a aislado.** El artículo
   resuelve CSLR con pérdida CTC sobre vídeos de 150–300 frames. Aquí hay 6
   frames y un solo gloss, así que se usa entropía cruzada, se omiten las
   pérdidas auxiliares VE/VA/TLP (específicas de la alineación CTC), el 1D CNN
   conserva `{K5, P2, K5}` en vez de `{K5, P2, K5, P2}` (que con T=6 dejaría la
   secuencia en longitud 1) y `L = [2, 6, 10]` se recorta a `[2, 6, 6]` porque L
   no puede superar el número de frames. Todo está documentado en la cabecera del
   archivo. **En `Very-New-trials` además el backbone es VGG-16, no la ResNet-18
   del artículo.**

3. **Vision Mamba no cabe en la GPU con `tam_cuerpo=480`** (problema abierto,
   sin corregir). Se diseñó para 128 px (cabecera de `06_vision_mamba.py`). Al
   subir la resolución a 480 px, como en los demás modelos, la primera etapa pasa
   de (128/4)² = 1.024 a (480/4)² = 14.400 parches. Como el escaneo selectivo
   está en PyTorch puro (sin el kernel `mamba-ssm`) y guarda todos los estados
   intermedios para el backward, la memoria crece en la misma proporción. El
   entrenamiento falla con `torch.OutOfMemoryError` en `escaneo_selectivo`.
   Medido en una RTX A5000 en modo `dual`:

   | Cuerpo | Lote | VRAM | min/época | 50 épocas × 5 pliegues |
   |---|---:|---:|---:|---:|
   | 480 px | 6 (actual) | ~107 GiB → OOM | — | — |
   | 480 px | 2 | OOM | — | — |
   | 480 px | 1 | 18.0 GiB | 45.9 | ~190 h |
   | 320 px | 4 | OOM | — | — |
   | 320 px | 2 | 17.2 GiB | 14.0 | ~58 h |
   | 224 px | 6 | OOM | — | — |
   | 128 px | 6 | 13.9 GiB | 2.6 | ~11 h |

---

## Referencias

- Hu, L.; Feng, W.; Gao, L.; Liu, Z.; Wan, L. *CorrNet+: Sign Language
  Recognition and Translation via Spatial-Temporal Correlation.* arXiv:2404.11111,
  2024. → `codigos/corrnetplus.pdf`
- Yayla, R.; Üçgün, H.; Abbas, M. *Pose-Based Static Sign Language Recognition
  with Deep Learning for Turkish, Arabic, and American Sign Languages.*
  Sensors 2026, 26, 524. → `codigos/sensors-26-00524.pdf`
- Liu, Z. et al. *Swin Transformer: Hierarchical Vision Transformer using Shifted
  Windows.* ICCV 2021.
- Liu, Y. et al. *VMamba: Visual State Space Model.* 2024.
- Gu, A.; Dao, T. *Mamba: Linear-Time Sequence Modeling with Selective State
  Spaces.* 2023.
- Yan, S.; Xiong, Y.; Lin, D. *Spatial Temporal Graph Convolutional Networks for
  Skeleton-Based Action Recognition.* AAAI 2018.
- Shi, L. et al. *Two-Stream Adaptive Graph Convolutional Networks for
  Skeleton-Based Action Recognition.* CVPR 2019.
