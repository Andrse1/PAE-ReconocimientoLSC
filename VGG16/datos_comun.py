# -*- coding: utf-8 -*-
"""
================================================================================
 MODULO COMUN DE TRATAMIENTO DE DATOS - LSC70 (Lengua de Senas Colombiana)
================================================================================

Este es el septimo archivo del conjunto (`datos_comun.py`, sin prefijo numerico
porque Python no permite importar modulos cuyo nombre empiece por digito):
centraliza TODO el tratamiento de datos y la maquinaria de evaluacion que
comparten los seis modelos:

    01_cnn_lstm.py         CNN + LSTM
    02_cnn_bilstm.py       CNN + BiLSTM
    03_cnn_gnn.py          CNN + Red Neuronal por Grafos (ST-GCN)
    04_corrnet_plus.py     CorrNet+ (Hu et al., 2024)
    05_swin_transformer.py Swin Transformer (Sensors 2026, 26, 524)
    06_vision_mamba.py     Vision Mamba / VMamba (Sensors 2026, 26, 524)

Al compartir el indexado, los pliegues, el aumento de datos, las metricas y el
bucle de entrenamiento, los seis modelos quedan evaluados EXACTAMENTE sobre las
mismas particiones, por lo que sus resultados son directamente comparables.

--------------------------------------------------------------------------------
1. DATOS DE PARTIDA
--------------------------------------------------------------------------------
Estructura real en disco (verificada):

    LSC70/
      LSC70AN/   <- cuerpo completo, 640x480 px
        Per01/ ... Per70/
          <clase>/            37 clases: 1 4 5 6 7 8 9 10 A..Z MIL MILLON NN
            Per01_<clase>_0.jpg ... Per01_<clase>_5.jpg   (6 frames)
      LSC70ANH/  <- recorte de manos, 120x120 px
        (misma jerarquia; los 15.504 nombres de archivo coinciden 1:1 con AN)

    70 personas x 37 clases = 2.590 secuencias teoricas
    - 6 faltantes (MIL y MILLON no existen para 3 personas) -> 2.584 secuencias
    - 2.584 x 6 frames = 15.504 imagenes por variante

--------------------------------------------------------------------------------
2. DECISION CLAVE: LA UNIDAD DE MUESTRA ES LA SECUENCIA, NO EL FRAME
--------------------------------------------------------------------------------
Los 6 frames de una carpeta son la MISMA sena ejecutada por la MISMA persona.
Tratarlos como 6 muestras independientes tiene dos problemas:

  a) Fuga de informacion intra-secuencia: frames casi identicos pueden caer en
     entrenamiento y en validacion a la vez, inflando las metricas.
  b) Se destruye la dimension temporal, que es justamente lo que modelan LSTM,
     BiLSTM, GNN y CorrNet+.

Aqui cada muestra es un tensor [T, 3, H, W] con T = 6 y una sola etiqueta.
  -> 2.584 muestras, 37 clases.

--------------------------------------------------------------------------------
3. MODALIDADES (uso de LSC70AN y LSC70ANH)
--------------------------------------------------------------------------------
  'AN'    solo cuerpo  (640x480 -> 224x224 por defecto)
  'ANH'   solo manos   (120x120 -> 112x112 por defecto)
  'dual'  ambos flujos, fusionados tardiamente dentro de cada modelo (POR DEFECTO)

El modo 'dual' es el recomendado: el cuerpo aporta la trayectoria del brazo y la
posicion de la mano respecto al torso, mientras que el recorte de manos aporta la
configuracion fina de los dedos, que a 640x480 ocupa muy pocos pixeles.

--------------------------------------------------------------------------------
4. DIMENSIONAMIENTO Y AUMENTO DE DATOS
--------------------------------------------------------------------------------
IMPORTANTE: el aumento se aplica con LOS MISMOS PARAMETROS a los 6 frames de una
secuencia. torchvision.transforms.v2 muestrea los parametros aleatorios una sola
vez por llamada, de modo que al pasar un tensor [T,3,H,W] los 6 frames reciben
identica transformacion. Si cada frame se transformara por separado se inyectaria
un movimiento artificial que destruiria la trayectoria corporal.

Transformaciones de ENTRENAMIENTO (ver construir_transformaciones):
  - Redimensionado a (tam, tam)
  - RandomResizedCrop suave          escala 0.85-1.00  (encuadre / distancia)
  - RandomAffine                     rot +-7 deg, traslacion +-5%, escala +-5%
  - ColorJitter                      brillo/contraste/saturacion 0.25, tono 0.03
  - RandomGrayscale                  p=0.05
  - GaussianBlur leve                p=0.15
  - RandomErasing                    p=0.25 (oclusion -> regularizacion)
  - Remuestreo temporal              jitter de +-1 frame (ver indices_temporales)
  - Normalizacion ImageNet           YA EN LA GPU (ver normalizar_en_gpu)

Transformaciones de EVALUACION: redimensionado y nada mas.

Tres decisiones de rendimiento, todas medidas, porque con modelos pequenos el
aumento de datos es el cuello de botella real y no la GPU:
  a) `Image.draft` decodifica los JPEG de 640x480 a 320x240 directamente desde
     los coeficientes DCT: 2,40 -> 1,04 ms por imagen.
  b) RandomResizedCrop va primero y sustituye al par Resize+Crop: una sola
     interpolacion en vez de dos.
  c) Los trabajadores devuelven uint8 y la normalizacion se hace en la GPU; en
     float32 cada secuencia dual ocupa 4,5 MB de IPC frente a 1,1 MB.
Y en semilla_trabajador se fija torch.set_num_threads(1), sin lo cual los
trabajadores se estorban entre si y el cargador no escala.

NO SE APLICA VOLTEO HORIZONTAL. En lengua de senas el volteo puede cambiar el
significado (senas lateralizadas) o producir una mano dominante antinatural. El
articulo de Sensors 2026 si usa volteo, pero lo hace sobre landmarks de MediaPipe
en datasets de deletreo donde esa simetria es admisible; aqui no lo es. Queda
expuesto como bandera VOLTEO_HORIZONTAL por si se quiere estudiar su efecto.
Por la misma razon las rotaciones se limitan a +-7 grados: el mismo articulo
advierte que rotaciones grandes alteran la orientacion de la mano y con ella la
etiqueta.

--------------------------------------------------------------------------------
5. VALIDACION CRUZADA AGRUPADA POR PERSONA
--------------------------------------------------------------------------------
5 pliegues con StratifiedGroupKFold usando la PERSONA como grupo. Ninguna
persona aparece simultaneamente en entrenamiento y prueba. Dentro del conjunto
de entrenamiento de cada pliegue se reserva ~15% de las PERSONAS como particion
de validacion, que es la que gobierna el early-stopping. Asi el pliegue de
prueba nunca influye en la seleccion del modelo.

  Pliegue k -> [ entrenamiento (personas) | validacion (personas) ] + [ prueba ]
               ^-- ajusta pesos             ^-- early stopping        ^-- se reporta

--------------------------------------------------------------------------------
6. METRICAS
--------------------------------------------------------------------------------
  Accuracy          aciertos / total
  Recall (macro)    media por clase del recall -> insensible al desbalance
  WER               Word Error Rate = (S + I + D) / N, con distancia de
                    Levenshtein real, una frase por muestra.

  NOTA HONESTA SOBRE EL WER: en reconocimiento AISLADO cada muestra contiene
  exactamente un gloss, por lo que hipotesis y referencia tienen siempre la misma
  longitud. No hay inserciones ni borrados y el WER degenera matematicamente en
  la tasa de sustitucion, es decir WER = 1 - Accuracy. Se implementa con el
  algoritmo de Levenshtein completo (no como 1-acc) para que sea correcto y
  reutilizable si se pasa a reconocimiento continuo, y se reporta porque es la
  metrica estandar del area y la que usan los resultados previos de este
  proyecto. Pero NO aporta informacion adicional al Accuracy en este montaje.

  Se evaluo tambien agrupar las predicciones por persona en pseudo-frases, y se
  DESCARTO: el alineamiento de Levenshtein puede sustituir varios errores por un
  borrado mas una insercion y rebajar el WER de forma artificial, porque el orden
  de esa pseudo-frase no tiene ningun significado linguistico. Los detalles y la
  medicion estan en el docstring de tasa_error_palabra.

--------------------------------------------------------------------------------
7. REGULARIZACION ELEGIDA
--------------------------------------------------------------------------------
Combinacion deliberada, aplicada por igual a los seis modelos:

  1. AdamW (weight decay DESACOPLADO, 0.05)  <- regularizador principal
  2. Label smoothing 0.1                      <- evita sobreconfianza con 37 clases
  3. Dropout en las cabezas temporales (0.3)
  4. DropPath / profundidad estocastica (0.1) en los bloques profundos
  5. Aumento de datos (seccion 4), incluido RandomErasing
  6. Early stopping con restauracion de los mejores pesos
  7. Recorte de norma de gradiente a 5.0 (estabilidad en los recurrentes)

Motivo de la eleccion: con 2.584 muestras y 37 clases el riesgo dominante es el
sobreajuste a la identidad del senante, no la falta de capacidad. AdamW +
label smoothing + aumento fuerte ataca exactamente eso y, a diferencia de Mixup
o CutMix, no mezcla muestras de clases distintas (en senas, mezclar dos glosses
produce una imagen sin significado y una etiqueta blanda enganosa).
================================================================================
"""

from __future__ import annotations

import argparse
import json
import math
import os
# Limita los hilos de OpenBLAS/MKL/OMP ANTES de importar numpy/torch. Cada
# trabajador del DataLoader (spawn en Windows) reserva buffers por hilo; con 48
# hilos x 16 procesos se agota la memoria comprometida ("OpenBLAS error: Memory
# allocation still failed" / "DataLoader worker exited unexpectedly").
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import random
import re
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2


# ==============================================================================
# 1. CONFIGURACION GLOBAL
# ==============================================================================

try:                           # ejecutandose como script .py
    RAIZ_PROYECTO = Path(__file__).resolve().parent
except NameError:              # ejecutandose en un cuaderno: no existe __file__
    RAIZ_PROYECTO = Path.cwd()
RAIZ_LSC70 = Path(os.environ.get("LSC70_DIR", r"D:/signs/codigos/LSC70"))

VARIANTE_CUERPO = "LSC70AN"
VARIANTE_MANOS = "LSC70ANH"

DIR_RESULTADOS = RAIZ_PROYECTO / "resultados"
DIR_FIGURAS = DIR_RESULTADOS / "figuras"
DIR_PESOS = DIR_RESULTADOS / "pesos"

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

T_FRAMES = 6                 # frames por secuencia (el dataset tiene exactamente 6)
SEMILLA = 42

MEDIA_IMAGENET = (0.485, 0.456, 0.406)
DESV_IMAGENET = (0.229, 0.224, 0.225)

# En lengua de senas el volteo horizontal puede alterar el significado.
VOLTEO_HORIZONTAL = False


def _seleccionar_gpu_desde_argv(argv: Sequence[str]) -> None:
    """Aplica `--gpu N` antes de que CUDA se inicialice.

    CUDA_VISIBLE_DEVICES solo surte efecto si se fija antes de la primera
    llamada a CUDA (la linea de DISPOSITIVO, justo debajo), por eso se lee aqui
    directamente de sys.argv y no en parser_comun. El proceso vera solo esa GPU
    como `cuda:0`. Sin `--gpu` no se toca nada.
    """
    for i, a in enumerate(argv):
        valor = None
        if a == "--gpu" and i + 1 < len(argv):
            valor = argv[i + 1]
        elif a.startswith("--gpu="):
            valor = a.split("=", 1)[1]
        if valor is not None:
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"   # mismo orden que nvidia-smi
            os.environ["CUDA_VISIBLE_DEVICES"] = valor
            return


_seleccionar_gpu_desde_argv(sys.argv[1:])

DISPOSITIVO =torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class ConfigEntrenamiento:
    """Hiperparametros comunes. Cada archivo de modelo crea su propia instancia."""

    nombre: str = "modelo"
    modalidad: str = "dual"          # 'AN' | 'ANH' | 'dual'
    tam_cuerpo: int = 224
    tam_manos: int = 112

    epocas: int = 60
    tam_lote: int = 8
    lr: float = 1e-4
    lr_backbone: Optional[float] = None   # None -> mismo lr para todo
    weight_decay: float = 0.05
    label_smoothing: float = 0.1
    dropout: float = 0.3
    drop_path: float = 0.1
    recorte_gradiente: float = 5.0

    planificador: str = "coseno"     # 'coseno' | 'escalonado'
    epocas_calentamiento: int = 3
    hitos_escalonado: Tuple[float, ...] = (0.5, 0.75)
    factor_escalonado: float = 0.2

    # Early stopping
    paciencia: int = 12
    delta_minimo: float = 1e-4
    metrica_vigilada: str = "recall_macro"   # 'recall_macro' | 'accuracy' | 'wer'

    # Validacion cruzada
    n_pliegues: int = 5
    frac_validacion: float = 0.15    # fraccion de PERSONAS de train reservadas a val

    # Ejecucion
    num_workers: int = 8
    amp: bool = True                 # bfloat16 en Ampere (RTX A5000)
    semilla: int = SEMILLA
    guardar_pesos: bool = True

    def usa_cuerpo(self) -> bool:
        return self.modalidad in ("AN", "dual")

    def usa_manos(self) -> bool:
        return self.modalidad in ("ANH", "dual")


# ==============================================================================
# 2. REPRODUCIBILIDAD
# ==============================================================================

def fijar_semillas(semilla: int = SEMILLA) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    torch.cuda.manual_seed_all(semilla)
    # TF32 acelera mucho en Ampere sin perdida practica de precision.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def semilla_trabajador(worker_id: int) -> None:
    """Inicializacion de cada proceso trabajador del DataLoader.

    `set_num_threads(1)` es imprescindible: por defecto cada trabajador cree que
    dispone de las 48 CPUs y lanza ese numero de hilos intra-op para las
    operaciones de aumento de datos. Con 8 trabajadores eso son cientos de hilos
    peleandose por los mismos nucleos, y el rendimiento se estanca (medido: 1,5x
    con 8 trabajadores en lugar del ~6x esperado). Un hilo por trabajador deja
    que el paralelismo lo aporte el numero de procesos, que es lo que escala.
    """
    torch.set_num_threads(1)
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


# ==============================================================================
# 3. INDEXADO DEL DATASET
# ==============================================================================

def _clave_natural(texto: str):
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", texto)]


def indexar_dataset(raiz: Path = RAIZ_LSC70, verbose: bool = True
                    ) -> Tuple[pd.DataFrame, List[str]]:
    """Recorre LSC70AN / LSC70ANH y devuelve un indice de SECUENCIAS.

    Devuelve
    --------
    df : DataFrame con una fila por secuencia y columnas
         persona, clase, objetivo, n_frames, frames_cuerpo, frames_manos
         (las dos ultimas son listas de rutas absolutas ya ordenadas)
    clases : lista ordenada de nombres de clase
    """
    dir_cuerpo = raiz / VARIANTE_CUERPO
    dir_manos = raiz / VARIANTE_MANOS
    if not dir_cuerpo.is_dir():
        raise FileNotFoundError(f"No se encontro {dir_cuerpo}")
    if not dir_manos.is_dir():
        raise FileNotFoundError(f"No se encontro {dir_manos}")

    registros = []
    sin_pareja = 0

    personas = sorted([p for p in dir_cuerpo.iterdir() if p.is_dir()],
                      key=lambda p: _clave_natural(p.name))

    for dir_persona in personas:
        for dir_clase in sorted([c for c in dir_persona.iterdir() if c.is_dir()],
                                key=lambda c: _clave_natural(c.name)):
            frames_c = sorted([f for f in dir_clase.iterdir()
                               if f.suffix.lower() in EXTENSIONES],
                              key=lambda f: _clave_natural(f.name))
            if not frames_c:
                continue

            rel = dir_clase.relative_to(dir_cuerpo)
            dir_clase_manos = dir_manos / rel
            frames_m: List[Path] = []
            if dir_clase_manos.is_dir():
                frames_m = sorted([f for f in dir_clase_manos.iterdir()
                                   if f.suffix.lower() in EXTENSIONES],
                                  key=lambda f: _clave_natural(f.name))

            if len(frames_m) != len(frames_c):
                sin_pareja += 1

            registros.append({
                "persona": dir_persona.name,
                "clase": dir_clase.name,
                "n_frames": len(frames_c),
                "frames_cuerpo": [str(f) for f in frames_c],
                "frames_manos": [str(f) for f in frames_m],
            })

    df = pd.DataFrame(registros)
    if df.empty:
        raise RuntimeError("El indexado no encontro ninguna secuencia.")

    clases = sorted(df["clase"].unique().tolist(), key=_clave_natural)
    mapa = {c: i for i, c in enumerate(clases)}
    df["objetivo"] = df["clase"].map(mapa)

    if verbose:
        print("=" * 78)
        print("INDEXADO DEL DATASET LSC70")
        print("=" * 78)
        print(f"  Raiz              : {raiz}")
        print(f"  Secuencias        : {len(df)}")
        print(f"  Personas          : {df['persona'].nunique()}")
        print(f"  Clases            : {len(clases)}")
        print(f"  Frames totales    : {int(df['n_frames'].sum())} por variante")
        print(f"  Frames/secuencia  : {sorted(df['n_frames'].unique().tolist())}")
        if sin_pareja:
            print(f"  AVISO: {sin_pareja} secuencias sin pareja exacta en {VARIANTE_MANOS}")
        conteo = df["clase"].value_counts()
        print(f"  Muestras por clase: min={conteo.min()}  max={conteo.max()}  "
              f"media={conteo.mean():.1f}")
        print("=" * 78)

    return df, clases


def resumen_dataset(df: pd.DataFrame, clases: List[str],
                    ruta_fig: Optional[Path] = None) -> None:
    """Grafica la distribucion de muestras por clase y por persona."""
    ruta_fig = ruta_fig or (DIR_FIGURAS / "00_distribucion_dataset.png")
    ruta_fig.parent.mkdir(parents=True, exist_ok=True)

    fig, ejes = plt.subplots(1, 2, figsize=(17, 4.5))
    df["clase"].value_counts().reindex(clases).plot(
        kind="bar", ax=ejes[0], color="#4C72B0", edgecolor="black", linewidth=0.4)
    ejes[0].set_title("Secuencias por clase")
    ejes[0].set_xlabel("Clase")
    ejes[0].set_ylabel("N secuencias")
    ejes[0].grid(axis="y", alpha=0.3)

    conteo_personas = df["persona"].value_counts()
    conteo_personas = conteo_personas.reindex(
        sorted(conteo_personas.index, key=_clave_natural))
    conteo_personas.plot(kind="bar", ax=ejes[1], color="#DD8452",
                         edgecolor="black", linewidth=0.4)
    ejes[1].set_title("Secuencias por persona")
    ejes[1].set_xlabel("Persona")
    ejes[1].set_ylabel("N secuencias")
    ejes[1].tick_params(axis="x", labelsize=6)
    ejes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(ruta_fig, dpi=140)
    plt.close(fig)
    print(f"[figura] {ruta_fig}")


# ==============================================================================
# 4. DIMENSIONAMIENTO Y AUMENTO DE DATOS
# ==============================================================================

def construir_transformaciones(tam: int, entrenamiento: bool) -> v2.Compose:
    """Pipeline de transformaciones para un flujo (cuerpo o manos).

    Se aplica sobre un tensor [T, 3, H, W]: v2 muestrea los parametros aleatorios
    UNA sola vez por llamada, de modo que los T frames reciben exactamente la
    misma transformacion geometrica y fotometrica (coherencia temporal).

    IMPORTANTE: la salida es uint8, NO float normalizado. La conversion a float
    y la normalizacion ImageNet se hacen en la GPU (ver normalizar_en_gpu). El
    motivo es de rendimiento y esta medido: una secuencia dual ocupa 4,5 MB en
    float32 frente a 1,1 MB en uint8, y como los trabajadores del DataLoader son
    procesos aparte, todo ese volumen viaja por IPC. Con float32 el cargador se
    saturaba en ~52 secuencias/s por mucho que se anadieran trabajadores, y ese
    techo era mas bajo que el del propio modelo.
    """
    if not entrenamiento:
        return v2.Compose([v2.Resize((tam, tam), antialias=True)])

    # RandomResizedCrop va PRIMERO y recorta+redimensiona en una sola
    # interpolacion directamente desde la imagen decodificada. Anteponerle un
    # Resize a (tam, tam) interpolaria dos veces: pierde nitidez y duplica el
    # coste de CPU.
    pasos = [
        v2.RandomResizedCrop(size=(tam, tam), scale=(0.85, 1.0),
                             ratio=(0.9, 1.1), antialias=True),
        v2.RandomAffine(degrees=7, translate=(0.05, 0.05),
                        scale=(0.95, 1.05), shear=3),
    ]
    if VOLTEO_HORIZONTAL:
        pasos.append(v2.RandomHorizontalFlip(p=0.5))
    pasos += [
        v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.03),
        v2.RandomGrayscale(p=0.05),
        v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.15),
        # Oclusion aleatoria sobre uint8 (value=0 -> negro). Va antes de salir
        # del trabajador para que cada secuencia reciba su propia mascara.
        v2.RandomErasing(p=0.25, scale=(0.02, 0.12), value=0),
    ]
    return v2.Compose(pasos)


_MEDIA_GPU: Dict[str, torch.Tensor] = {}
_DESV_GPU: Dict[str, torch.Tensor] = {}


def normalizar_en_gpu(lote: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """uint8 [B,T,3,H,W] -> float32 normalizado con las estadisticas de ImageNet.

    Contrapartida de que `construir_transformaciones` devuelva uint8. Se ejecuta
    sobre el tensor ya residente en la GPU, donde cuesta microsegundos.
    """
    for clave in ("cuerpo", "manos"):
        x = lote.get(clave)
        if x is None or x.dtype != torch.uint8:
            continue
        dev = str(x.device)
        if dev not in _MEDIA_GPU:
            _MEDIA_GPU[dev] = torch.tensor(MEDIA_IMAGENET, device=x.device).view(1, 1, 3, 1, 1)
            _DESV_GPU[dev] = torch.tensor(DESV_IMAGENET, device=x.device).view(1, 1, 3, 1, 1)
        lote[clave] = (x.float().div_(255.0) - _MEDIA_GPU[dev]) / _DESV_GPU[dev]
    return lote


def indices_temporales(n_disponibles: int, t_objetivo: int, entrenamiento: bool,
                       rng: Optional[random.Random] = None) -> List[int]:
    """Selecciona t_objetivo indices de frame de una secuencia de n_disponibles.

    En entrenamiento aplica un remuestreo temporal (equivalente al 'temporal
    rescaling' del articulo de CorrNet+): desplaza cada indice +-1 frame con
    probabilidad 0.5. Simula variaciones en la velocidad de ejecucion de la sena
    sin alterar su orden, que es informacion semantica.
    """
    if n_disponibles <= 0:
        raise ValueError("Secuencia vacia")

    if n_disponibles >= t_objetivo:
        base = np.linspace(0, n_disponibles - 1, t_objetivo).round().astype(int).tolist()
    else:  # secuencia corta -> se repiten frames
        base = [min(int(i * n_disponibles / t_objetivo), n_disponibles - 1)
                for i in range(t_objetivo)]

    if entrenamiento:
        r = rng or random
        desplazados = []
        for i in base:
            if r.random() < 0.5:
                i = i + r.choice([-1, 1])
            desplazados.append(int(np.clip(i, 0, n_disponibles - 1)))
        base = sorted(desplazados)   # se preserva el orden temporal
    return base


# ==============================================================================
# 5. DATASET Y DATALOADERS
# ==============================================================================

class SecuenciasLSC70(Dataset):
    """Cada elemento es una secuencia completa de T frames con una sola etiqueta.

    Devuelve un diccionario:
        {'cuerpo': [T,3,Hc,Wc], 'manos': [T,3,Hm,Wm], 'objetivo': int, 'indice': int}
    Las claves 'cuerpo'/'manos' solo aparecen si la modalidad las requiere.
    """

    def __init__(self, df: pd.DataFrame, cfg: ConfigEntrenamiento, entrenamiento: bool):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.entrenamiento = entrenamiento
        self.t_cuerpo = construir_transformaciones(cfg.tam_cuerpo, entrenamiento)
        self.t_manos = construir_transformaciones(cfg.tam_manos, entrenamiento)

    def __len__(self) -> int:
        return len(self.df)

    @staticmethod
    def _cargar_pila(rutas: Sequence[str], idxs: Sequence[int],
                     tam_destino: int) -> torch.Tensor:
        """Carga los frames seleccionados como un tensor uint8 [T, 3, H, W].

        Optimizacion importante: las imagenes de LSC70AN son JPEG de 640x480 que
        acaban reducidos a 224x224, asi que decodificarlos a resolucion completa
        desperdicia la mayor parte del trabajo. `Image.draft` aprovecha que el
        JPEG se puede decodificar directamente a 1/2, 1/4 u 1/8 de escala desde
        los coeficientes DCT, y PIL elige la mayor reduccion que siga dejando la
        imagen por encima de `tam_destino`. Para 640x480 -> 224 eso significa
        decodificar a 320x240: aproximadamente 4 veces menos pixeles sin ninguna
        perdida relevante, porque el recorte y el redimensionado posteriores
        bajarian a 224 de todos modos.

        Es una operacion sin efecto en PNG/BMP y sin efecto si la imagen ya es
        pequena (como los 120x120 de LSC70ANH), de modo que es seguro aplicarla
        a los dos flujos.
        """
        imgs = []
        for i in idxs:
            with Image.open(rutas[i]) as im:
                im.draft("RGB", (tam_destino, tam_destino))
                im = im.convert("RGB")
                imgs.append(torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1))
        return torch.stack(imgs)            # [T, 3, H, W] uint8

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        fila = self.df.iloc[idx]
        rng = random.Random(idx * 7919 + self.cfg.semilla)

        rutas_c = list(fila["frames_cuerpo"])
        sel = indices_temporales(len(rutas_c), T_FRAMES, self.entrenamiento, rng)

        muestra: Dict[str, torch.Tensor] = {}
        if self.cfg.usa_cuerpo():
            muestra["cuerpo"] = self.t_cuerpo(
                self._cargar_pila(rutas_c, sel, self.cfg.tam_cuerpo))
        if self.cfg.usa_manos():
            rutas_m = list(fila["frames_manos"])
            if not rutas_m:                       # sin pareja -> se replica el cuerpo
                rutas_m, sel_m = rutas_c, sel
            elif len(rutas_m) == len(rutas_c):
                sel_m = sel
            else:
                sel_m = indices_temporales(len(rutas_m), T_FRAMES,
                                           self.entrenamiento, rng)
            muestra["manos"] = self.t_manos(
                self._cargar_pila(rutas_m, sel_m, self.cfg.tam_manos))

        muestra["objetivo"] = torch.tensor(int(fila["objetivo"]), dtype=torch.long)
        muestra["indice"] = torch.tensor(idx, dtype=torch.long)
        return muestra


def construir_cargadores(df: pd.DataFrame, idx_tr: np.ndarray, idx_va: np.ndarray,
                         idx_te: np.ndarray, cfg: ConfigEntrenamiento
                         ) -> Tuple[DataLoader, DataLoader, DataLoader]:
    g = torch.Generator()
    g.manual_seed(cfg.semilla)

    def opciones(n_workers: int) -> dict:
        return dict(num_workers=n_workers, pin_memory=True,
                    persistent_workers=n_workers > 0,
                    prefetch_factor=2 if n_workers > 0 else None,
                    worker_init_fn=semilla_trabajador)

    # En Windows cada proceso trabajador vuelve a importar torch, lo que cuesta
    # varios segundos. Los cargadores de validacion y prueba recorren conjuntos
    # 6 veces mas pequenos que el de entrenamiento, asi que se les asigna la
    # mitad de trabajadores y se reduce el coste de arranque por pliegue.
    n_eval = max(1, cfg.num_workers // 2) if cfg.num_workers > 0 else 0

    ds_tr = SecuenciasLSC70(df.iloc[idx_tr], cfg, entrenamiento=True)
    ds_va = SecuenciasLSC70(df.iloc[idx_va], cfg, entrenamiento=False)
    ds_te = SecuenciasLSC70(df.iloc[idx_te], cfg, entrenamiento=False)

    car_tr = DataLoader(ds_tr, batch_size=cfg.tam_lote, shuffle=True,
                        drop_last=len(ds_tr) > cfg.tam_lote, generator=g,
                        **opciones(cfg.num_workers))
    car_va = DataLoader(ds_va, batch_size=cfg.tam_lote, shuffle=False,
                        **opciones(n_eval))
    car_te = DataLoader(ds_te, batch_size=cfg.tam_lote, shuffle=False,
                        **opciones(n_eval))
    return car_tr, car_va, car_te


# ==============================================================================
# 6. VALIDACION CRUZADA AGRUPADA POR PERSONA
# ==============================================================================

def construir_pliegues(df: pd.DataFrame, cfg: ConfigEntrenamiento
                       ) -> List[Dict[str, np.ndarray]]:
    """5 pliegues estratificados agrupados por persona.

    Para cada pliegue: prueba = personas del pliegue; de las personas restantes se
    aparta ~frac_validacion para la particion de validacion (early stopping).
    Ninguna persona se repite entre particiones.
    """
    sgkf = StratifiedGroupKFold(n_splits=cfg.n_pliegues, shuffle=True,
                                random_state=cfg.semilla)
    y = df["objetivo"].to_numpy()
    grupos = df["persona"].to_numpy()

    pliegues = []
    for k, (idx_resto, idx_te) in enumerate(sgkf.split(df, y, grupos), start=1):
        personas_resto = np.array(sorted(pd.unique(grupos[idx_resto])))
        rng = np.random.RandomState(cfg.semilla + k)
        orden = rng.permutation(len(personas_resto))
        n_val = max(1, int(round(cfg.frac_validacion * len(personas_resto))))
        personas_val = set(personas_resto[orden[:n_val]].tolist())

        mask_val = np.array([grupos[i] in personas_val for i in idx_resto])
        idx_va = idx_resto[mask_val]
        idx_tr = idx_resto[~mask_val]

        pliegues.append({
            "pliegue": k,
            "train": idx_tr, "val": idx_va, "test": idx_te,
            "personas_train": sorted(set(grupos[idx_tr].tolist())),
            "personas_val": sorted(personas_val),
            "personas_test": sorted(set(grupos[idx_te].tolist())),
        })
    return pliegues


def imprimir_pliegues(pliegues: List[Dict]) -> None:
    print("-" * 78)
    print("PARTICIONES DE VALIDACION CRUZADA (agrupadas por persona)")
    print("-" * 78)
    for p in pliegues:
        print(f"  Pliegue {p['pliegue']}: "
              f"train {len(p['train']):4d} seq / {len(p['personas_train']):2d} pers | "
              f"val {len(p['val']):4d} seq / {len(p['personas_val']):2d} pers | "
              f"test {len(p['test']):4d} seq / {len(p['personas_test']):2d} pers")
        solape = (set(p["personas_train"]) & set(p["personas_test"])) | \
                 (set(p["personas_val"]) & set(p["personas_test"])) | \
                 (set(p["personas_train"]) & set(p["personas_val"]))
        assert not solape, f"Fuga de personas en el pliegue {p['pliegue']}: {solape}"
    print("  Verificacion: ninguna persona se repite entre particiones. OK")
    print("-" * 78)


# ==============================================================================
# 7. METRICAS
# ==============================================================================

def distancia_levenshtein(referencia: Sequence, hipotesis: Sequence) -> Tuple[int, int, int]:
    """Distancia de edicion con desglose (sustituciones, inserciones, borrados)."""
    n, m = len(referencia), len(hipotesis)
    # Cada celda guarda (coste_total, S, I, D)
    fila_ant: List[Tuple[int, int, int, int]] = [(j, 0, j, 0) for j in range(m + 1)]
    for i in range(1, n + 1):
        fila: List[Tuple[int, int, int, int]] = [(i, 0, 0, i)] + [(0, 0, 0, 0)] * m
        for j in range(1, m + 1):
            if referencia[i - 1] == hipotesis[j - 1]:
                fila[j] = fila_ant[j - 1]
            else:
                sust = (fila_ant[j - 1][0] + 1, fila_ant[j - 1][1] + 1,
                        fila_ant[j - 1][2], fila_ant[j - 1][3])
                ins = (fila[j - 1][0] + 1, fila[j - 1][1],
                       fila[j - 1][2] + 1, fila[j - 1][3])
                borr = (fila_ant[j][0] + 1, fila_ant[j][1],
                        fila_ant[j][2], fila_ant[j][3] + 1)
                fila[j] = min(sust, ins, borr, key=lambda t: t[0])
        fila_ant = fila
    _, s, i_, d = fila_ant[m]
    return s, i_, d


def tasa_error_palabra(y_real: np.ndarray, y_pred: np.ndarray,
                       grupos: Optional[np.ndarray] = None) -> float:
    """WER = (S + I + D) / N con distancia de Levenshtein real.

    Sin `grupos` (COMPORTAMIENTO POR DEFECTO Y EL CORRECTO AQUI) cada muestra es
    una frase de un solo gloss, de modo que WER = tasa de sustitucion.

    Con `grupos` (p. ej. la persona) se construye una pseudo-frase por grupo
    concatenando sus glosses. SOLO tiene sentido en reconocimiento continuo.
    No se usa por defecto, y conviene entender por que:

        En reconocimiento aislado la referencia y la hipotesis de un grupo tienen
        siempre la misma longitud, asi que cabria esperar I = D = 0 y
        WER = 1 - Accuracy. Pero la distancia de Levenshtein busca el alineamiento
        de MINIMO coste, y a veces un borrado mas una insercion salen mas baratos
        que varias sustituciones. Por ejemplo:

            referencia = [A, B, C]      hipotesis = [X, A, B]
            por sustitucion: 3 errores
            por alineamiento: borrar C e insertar X -> 2 errores

        Es decir, el modelo se beneficia de que sus errores queden "desplazados"
        dentro de la pseudo-frase, lo cual es un artefacto: el orden de esa frase
        no significa nada, es simplemente el orden en que se recorren las clases.
        Medido en este dataset la diferencia es pequena pero real (WER 0.9318
        frente a 1 - Accuracy = 0.9334), y siempre a favor del modelo.

    Por eso `evaluar` llama a esta funcion SIN grupos. El parametro se conserva
    porque la implementacion de Levenshtein si es la correcta el dia que se pase
    a reconocimiento continuo, donde el alineamiento es justamente lo que se
    quiere medir.
    """
    y_real = np.asarray(y_real)
    y_pred = np.asarray(y_pred)
    if len(y_real) == 0:
        return 0.0

    if grupos is None:
        # Cada muestra es una frase de UN solo gloss. Referencia e hipotesis
        # tienen longitud 1, asi que su distancia de Levenshtein vale 1 si
        # difieren y 0 si coinciden, y el WER es la fraccion de desaciertos.
        # Se calcula vectorizado porque llamar N veces al algoritmo general
        # daria exactamente el mismo resultado a cambio de mucho mas tiempo.
        #
        # OJO: NO es lo mismo que meter las N muestras en un unico grupo. Eso
        # construiria una sola frase de N glosses y dejaria que el alineamiento
        # compensase errores (ver la explicacion de arriba). Medido en este
        # dataset: 0.9458 con un grupo unico frente a 0.9485 correcto.
        return float((y_real != y_pred).mean())

    grupos = np.asarray(grupos)
    tot_err, tot_ref = 0, 0
    for g in pd.unique(grupos):
        m = grupos == g
        ref = y_real[m].tolist()
        hip = y_pred[m].tolist()
        s, i_, d = distancia_levenshtein(ref, hip)
        tot_err += s + i_ + d
        tot_ref += len(ref)
    return float(tot_err / max(tot_ref, 1))


def calcular_metricas(y_real: np.ndarray, y_pred: np.ndarray,
                      grupos: Optional[np.ndarray] = None,
                      n_clases: Optional[int] = None) -> Dict[str, float]:
    """Las tres metricas pedidas: Accuracy, Recall (macro) y WER."""
    y_real = np.asarray(y_real)
    y_pred = np.asarray(y_pred)
    if len(y_real) == 0:
        return {"accuracy": 0.0, "recall_macro": 0.0, "wer": 1.0}
    etiquetas = list(range(n_clases)) if n_clases else None
    return {
        "accuracy": float((y_real == y_pred).mean()),
        "recall_macro": float(recall_score(y_real, y_pred, average="macro",
                                           labels=etiquetas, zero_division=0)),
        "wer": tasa_error_palabra(y_real, y_pred, grupos),
    }


def recall_por_clase(y_real: np.ndarray, y_pred: np.ndarray, n_clases: int) -> np.ndarray:
    return recall_score(y_real, y_pred, average=None,
                        labels=list(range(n_clases)), zero_division=0)


# ==============================================================================
# 8. EARLY STOPPING
# ==============================================================================

class ParadaTemprana:
    """Detiene el entrenamiento si la metrica vigilada no mejora durante
    `paciencia` epocas y restaura los mejores pesos observados."""

    def __init__(self, paciencia: int = 12, delta_minimo: float = 1e-4,
                 modo: str = "max", vigilar: str = "recall_macro"):
        self.paciencia = paciencia
        self.delta_minimo = delta_minimo
        self.modo = modo
        self.vigilar = vigilar
        self.mejor: Optional[float] = None
        self.mejor_epoca: int = -1
        self.contador: int = 0
        self.detener: bool = False
        self.mejores_pesos: Optional[Dict[str, torch.Tensor]] = None

    def _mejora(self, valor: float) -> bool:
        if self.mejor is None:
            return True
        return (valor > self.mejor + self.delta_minimo) if self.modo == "max" \
            else (valor < self.mejor - self.delta_minimo)

    def paso(self, valor: float, modelo: nn.Module, epoca: int) -> bool:
        """Devuelve True si esta epoca fue la mejor hasta ahora."""
        if self._mejora(valor):
            self.mejor = valor
            self.mejor_epoca = epoca
            self.contador = 0
            self.mejores_pesos = {k: v.detach().cpu().clone()
                                  for k, v in modelo.state_dict().items()}
            return True
        self.contador += 1
        if self.contador >= self.paciencia:
            self.detener = True
        return False

    def restaurar(self, modelo: nn.Module) -> None:
        if self.mejores_pesos is not None:
            modelo.load_state_dict(self.mejores_pesos)


# ==============================================================================
# 9. REGULARIZACION Y UTILIDADES DE MODELO
# ==============================================================================

class DropPath(nn.Module):
    """Profundidad estocastica (Huang et al.). Se usa en los bloques profundos."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        forma = (x.shape[0],) + (1,) * (x.ndim - 1)
        mascara = x.new_empty(forma).bernoulli_(keep)
        return x * mascara / keep


class AtencionTemporal(nn.Module):
    """Agregacion temporal por atencion: pondera los T frames y los resume en un
    solo vector. Se usa como cabeza de los modelos que no tienen recurrencia
    propia (Swin, Vision Mamba), para que produzcan una prediccion por SECUENCIA."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.puntuacion = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, max(8, dim // 4)), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(8, dim // 4), 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, T, D] -> [B, D]
        pesos = torch.softmax(self.puntuacion(x), dim=1)     # [B, T, 1]
        return (x * pesos).sum(dim=1)


class ExtractorCNN2D(nn.Module):
    """Extractor de caracteristicas por frame basado en una ResNet o una VGG16 de
    torchvision preentrenada en ImageNet.

    Lo comparten los modelos 01 (LSTM), 02 (BiLSTM) y 03 (GNN), que solo se
    diferencian en como modelan la dimension temporal. Mantenerlo aqui garantiza
    que los tres parten EXACTAMENTE del mismo extractor espacial, de modo que la
    comparacion aisla el efecto de la cabeza temporal.

    Entrada : [B, T, 3, H, W]
    Salida  : [B, T, D]              si devolver_mapa=False
              [B, T, C, H', W']      si devolver_mapa=True (lo necesita la GNN)

    Los T frames se aplanan en la dimension de lote para pasar por la CNN una
    sola vez (procesamiento 2D independiente por frame, como en CorrNet+/VAC).
    """

    def __init__(self, arquitectura: str = "resnet18", preentrenado: bool = True,
                 devolver_mapa: bool = False, congelar_bloques: int = 0):
        super().__init__()
        from torchvision import models as tvm

        constructores = {
            "resnet18": (tvm.resnet18, tvm.ResNet18_Weights.IMAGENET1K_V1, 512),
            "resnet34": (tvm.resnet34, tvm.ResNet34_Weights.IMAGENET1K_V1, 512),
            "resnet50": (tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V2, 2048),
            "vgg16": (tvm.vgg16, tvm.VGG16_Weights.IMAGENET1K_V1, 512),
        }
        if arquitectura not in constructores:
            raise ValueError(f"Arquitectura no soportada: {arquitectura}")
        ctor, pesos, dim = constructores[arquitectura]
        red = ctor(weights=pesos if preentrenado else None)

        if arquitectura == "vgg16":
            # VGG16 no tiene layer1..4: se usan sus 5 bloques convolucionales
            # (cada uno termina en max-pooling). Las salidas quedan a /4, /8,
            # /16 y /32, la misma reduccion que las etapas de la ResNet, y la
            # ultima tiene 512 canales. Se descartan avgpool y classifier.
            f = red.features
            self.vastago = f[0:5]                       # bloque 1:  64 canales, /2
            self.etapa1, self.etapa2 = f[5:10], f[10:17]    # 128 /4 , 256 /8
            self.etapa3, self.etapa4 = f[17:24], f[24:31]   # 512 /16, 512 /32
        else:
            self.vastago = nn.Sequential(red.conv1, red.bn1, red.relu, red.maxpool)
            self.etapa1, self.etapa2 = red.layer1, red.layer2
            self.etapa3, self.etapa4 = red.layer3, red.layer4
        self.dim_salida = dim
        self.devolver_mapa = devolver_mapa

        # Congelacion opcional de los primeros bloques (util si hay poco dato).
        bloques = [self.vastago, self.etapa1, self.etapa2, self.etapa3, self.etapa4]
        for b in bloques[:congelar_bloques]:
            for p in b.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        z = x.flatten(0, 1)                      # [B*T, 3, H, W]
        z = self.vastago(z)
        z = self.etapa1(z)
        z = self.etapa2(z)
        z = self.etapa3(z)
        z = self.etapa4(z)                       # [B*T, C, H', W']
        if self.devolver_mapa:
            return z.unflatten(0, (b, t))        # [B, T, C, H', W']
        z = torch.flatten(nn.functional.adaptive_avg_pool2d(z, 1), 1)
        return z.unflatten(0, (b, t))            # [B, T, D]


class ExtractorDosFlujos(nn.Module):
    """Fusion tardia de los dos flujos del dataset (LSC70AN + LSC70ANH).

    Instancia un ExtractorCNN2D independiente por flujo (los dominios visuales
    son muy distintos: torso a 640x480 frente a recorte de mano a 120x120, por
    lo que compartir pesos perjudica) y concatena los descriptores por frame.

    Salida: [B, T, D_cuerpo + D_manos]
    """

    def __init__(self, cfg: ConfigEntrenamiento, arquitectura: str = "resnet18",
                 preentrenado: bool = True, devolver_mapa: bool = False):
        super().__init__()
        self.cfg = cfg
        self.devolver_mapa = devolver_mapa
        self.rama_cuerpo = ExtractorCNN2D(arquitectura, preentrenado, devolver_mapa) \
            if cfg.usa_cuerpo() else None
        self.rama_manos = ExtractorCNN2D(arquitectura, preentrenado, devolver_mapa) \
            if cfg.usa_manos() else None

        dims = []
        if self.rama_cuerpo is not None:
            dims.append(self.rama_cuerpo.dim_salida)
        if self.rama_manos is not None:
            dims.append(self.rama_manos.dim_salida)
        self.dim_salida = sum(dims)
        self.dim_canal = dims[0] if dims else 0   # canales por rama (modo mapa)

    def forward(self, lote: Dict[str, torch.Tensor]):
        salidas = []
        if self.rama_cuerpo is not None:
            salidas.append(self.rama_cuerpo(lote["cuerpo"]))
        if self.rama_manos is not None:
            salidas.append(self.rama_manos(lote["manos"]))
        if self.devolver_mapa:
            return salidas                        # lista de [B, T, C, H', W']
        return torch.cat(salidas, dim=-1)         # [B, T, D_total]


def construir_optimizador(modelo: nn.Module, cfg: ConfigEntrenamiento) -> torch.optim.Optimizer:
    """AdamW con weight decay desacoplado. Se excluyen de la penalizacion los
    sesgos y los parametros de normalizacion (practica estandar: penalizarlos
    degrada el rendimiento sin aportar regularizacion util).

    Si cfg.lr_backbone no es None se aplica fine-tuning discriminativo: los pesos
    preentrenados en ImageNet reciben un learning rate menor que los modulos
    nuevos, que aprenden desde cero. Para identificar cuales son:

      * si el modelo define el metodo `parametros_backbone()` (devuelve un
        iterable de parametros), se usa esa lista -> mecanismo EXPLICITO, el que
        usan CorrNet+, Swin y Vision Mamba, donde los modulos nuevos estan
        intercalados dentro del backbone y un prefijo de nombre no bastaria;
      * si no, se recurre al prefijo del nombre ('backbone', 'extractor', ...),
        suficiente para los modelos 01-03, cuyo atributo `extractor` es
        integramente la CNN preentrenada.
    """
    ids_backbone = set()
    if hasattr(modelo, "parametros_backbone"):
        ids_backbone = {id(p) for p in modelo.parametros_backbone()}

    decay, sin_decay, decay_bb, sin_decay_bb = [], [], [], []
    for nombre, p in modelo.named_parameters():
        if not p.requires_grad:
            continue
        es_backbone = (id(p) in ids_backbone) if ids_backbone else \
            nombre.startswith(("backbone", "extractor", "cnn", "vit", "swin"))
        sin_wd = p.ndim <= 1 or nombre.endswith(".bias") or "norm" in nombre.lower()
        if es_backbone and cfg.lr_backbone is not None:
            (sin_decay_bb if sin_wd else decay_bb).append(p)
        else:
            (sin_decay if sin_wd else decay).append(p)

    grupos = [
        {"params": decay, "weight_decay": cfg.weight_decay, "lr": cfg.lr},
        {"params": sin_decay, "weight_decay": 0.0, "lr": cfg.lr},
    ]
    if decay_bb or sin_decay_bb:
        grupos += [
            {"params": decay_bb, "weight_decay": cfg.weight_decay, "lr": cfg.lr_backbone},
            {"params": sin_decay_bb, "weight_decay": 0.0, "lr": cfg.lr_backbone},
        ]
    grupos = [g for g in grupos if g["params"]]
    return torch.optim.AdamW(grupos, lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8)


def construir_planificador(opt: torch.optim.Optimizer, cfg: ConfigEntrenamiento,
                           pasos_por_epoca: int):
    """Planificador aplicado POR PASO, con calentamiento lineal inicial."""
    total = max(1, cfg.epocas * pasos_por_epoca)
    calentamiento = max(0, cfg.epocas_calentamiento * pasos_por_epoca)
    hitos = [int(h * total) for h in cfg.hitos_escalonado]

    def lr_lambda(paso: int) -> float:
        if paso < calentamiento:
            return (paso + 1) / max(1, calentamiento)
        if cfg.planificador == "escalonado":
            factor = 1.0
            for h in hitos:
                if paso >= h:
                    factor *= cfg.factor_escalonado
            return factor
        prog = (paso - calentamiento) / max(1, total - calentamiento)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def contar_parametros(modelo: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in modelo.parameters())
    entrenables = sum(p.numel() for p in modelo.parameters() if p.requires_grad)
    return total, entrenables


def lote_a_dispositivo(lote: Dict[str, torch.Tensor], dispositivo) -> Dict[str, torch.Tensor]:
    """Mueve el lote a la GPU y aplica alli la normalizacion ImageNet."""
    lote = {k: (v.to(dispositivo, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in lote.items()}
    return normalizar_en_gpu(lote)


# ==============================================================================
# 10. BUCLE DE ENTRENAMIENTO Y EVALUACION
# ==============================================================================

def _contexto_amp(cfg: ConfigEntrenamiento):
    if cfg.amp and DISPOSITIVO.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)


def entrenar_una_epoca(modelo: nn.Module, cargador: DataLoader, criterio: nn.Module,
                       opt: torch.optim.Optimizer, planificador, cfg: ConfigEntrenamiento
                       ) -> Dict[str, float]:
    modelo.train()
    perdida_acum, n = 0.0, 0
    reales, predichos = [], []

    for lote in cargador:
        lote = lote_a_dispositivo(lote, DISPOSITIVO)
        y = lote["objetivo"]

        opt.zero_grad(set_to_none=True)
        with _contexto_amp(cfg):
            logits = modelo(lote)
            perdida = criterio(logits.float(), y)

        perdida.backward()
        if cfg.recorte_gradiente and cfg.recorte_gradiente > 0:
            nn.utils.clip_grad_norm_(modelo.parameters(), cfg.recorte_gradiente)
        opt.step()
        if planificador is not None:
            planificador.step()

        perdida_acum += float(perdida.detach()) * y.size(0)
        n += y.size(0)
        reales.append(y.detach().cpu().numpy())
        predichos.append(logits.detach().float().argmax(1).cpu().numpy())

    y_real = np.concatenate(reales) if reales else np.array([])
    y_pred = np.concatenate(predichos) if predichos else np.array([])
    m = calcular_metricas(y_real, y_pred)
    m["perdida"] = perdida_acum / max(n, 1)
    return m


@torch.no_grad()
def evaluar(modelo: nn.Module, cargador: DataLoader, criterio: nn.Module,
            cfg: ConfigEntrenamiento, df: Optional[pd.DataFrame] = None,
            n_clases: Optional[int] = None) -> Dict[str, object]:
    """Evalua y devuelve metricas + vectores de predicciones para las graficas."""
    modelo.eval()
    perdida_acum, n = 0.0, 0
    reales, predichos, indices = [], [], []

    for lote in cargador:
        lote = lote_a_dispositivo(lote, DISPOSITIVO)
        y = lote["objetivo"]
        with _contexto_amp(cfg):
            logits = modelo(lote)
            perdida = criterio(logits.float(), y)
        perdida_acum += float(perdida.detach()) * y.size(0)
        n += y.size(0)
        reales.append(y.cpu().numpy())
        predichos.append(logits.float().argmax(1).cpu().numpy())
        indices.append(lote["indice"].cpu().numpy())

    y_real = np.concatenate(reales) if reales else np.array([])
    y_pred = np.concatenate(predichos) if predichos else np.array([])
    idx = np.concatenate(indices) if indices else np.array([])

    # El WER se calcula SIN agrupar: en reconocimiento aislado cada muestra es
    # una frase de un gloss. Agrupar por persona permitiria que la distancia de
    # Levenshtein compense sustituciones con insercion+borrado y rebajaria el WER
    # de forma artificial. Ver la explicacion en tasa_error_palabra.
    m = calcular_metricas(y_real, y_pred, None, n_clases)
    m["perdida"] = perdida_acum / max(n, 1)
    return {"metricas": m, "y_real": y_real, "y_pred": y_pred, "indices": idx}


# ==============================================================================
# 11. GRAFICAS  (todos los ejes de metricas acotados a [0, 1])
# ==============================================================================

_COLORES = {"accuracy": "#4C72B0", "recall_macro": "#55A868", "wer": "#C44E52"}
_ETIQUETAS = {"accuracy": "Accuracy", "recall_macro": "Recall (macro)", "wer": "WER"}


def graficar_historial(historiales: Dict[int, pd.DataFrame], nombre: str,
                       dir_fig: Path = DIR_FIGURAS) -> Path:
    """Curvas por epoca de las tres metricas (eje Y en [0,1]) + perdida aparte."""
    dir_fig.mkdir(parents=True, exist_ok=True)
    n_pl = len(historiales)
    fig, ejes = plt.subplots(2, n_pl, figsize=(4.2 * n_pl, 7.5), squeeze=False)

    for col, (k, hist) in enumerate(sorted(historiales.items())):
        ax = ejes[0][col]
        for met in ("accuracy", "recall_macro", "wer"):
            if f"val_{met}" in hist:
                ax.plot(hist["epoca"], hist[f"val_{met}"], color=_COLORES[met],
                        label=f"val {_ETIQUETAS[met]}", linewidth=1.8)
            if f"train_{met}" in hist:
                ax.plot(hist["epoca"], hist[f"train_{met}"], color=_COLORES[met],
                        linestyle="--", alpha=0.55, linewidth=1.2,
                        label=f"train {_ETIQUETAS[met]}")
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(np.arange(0, 1.01, 0.1))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # las epocas son enteras
        ax.set_xlabel("Epoca")
        ax.set_ylabel("Valor de la metrica")
        ax.set_title(f"{nombre} - pliegue {k}")
        ax.grid(alpha=0.3)
        if col == 0:
            ax.legend(fontsize=7, loc="lower left", ncol=2)

        ax2 = ejes[1][col]
        if "train_perdida" in hist:
            ax2.plot(hist["epoca"], hist["train_perdida"], label="train", color="#8172B3")
        if "val_perdida" in hist:
            ax2.plot(hist["epoca"], hist["val_perdida"], label="val", color="#CCB974")
        ax2.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax2.set_xlabel("Epoca")
        ax2.set_ylabel("Perdida (escala libre)")
        ax2.set_title("Perdida de entropia cruzada")
        ax2.grid(alpha=0.3)
        if col == 0:
            ax2.legend(fontsize=8)

    fig.suptitle(f"Historial de entrenamiento - {nombre}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    ruta = dir_fig / f"historial_{nombre}.png"
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    print(f"[figura] {ruta}")
    return ruta


def graficar_resumen_pliegues(df_pliegues: pd.DataFrame, nombre: str,
                              dir_fig: Path = DIR_FIGURAS) -> Path:
    """Barras por pliegue con media +- desviacion. Eje Y en [0,1]."""
    dir_fig.mkdir(parents=True, exist_ok=True)
    mets = ["accuracy", "recall_macro", "wer"]
    fig, ejes = plt.subplots(1, 3, figsize=(15, 4.4))

    for ax, met in zip(ejes, mets):
        valores = df_pliegues[met].to_numpy()
        ax.bar(df_pliegues["pliegue"].astype(str), valores,
               color=_COLORES[met], edgecolor="black", linewidth=0.5, alpha=0.9)
        media, desv = float(valores.mean()), float(valores.std())
        ax.axhline(media, color="black", linestyle="--", linewidth=1.2,
                   label=f"media = {media:.4f}")
        ax.fill_between([-0.5, len(valores) - 0.5], media - desv, media + desv,
                        color="gray", alpha=0.18, label=f"+-1 desv = {desv:.4f}")
        for i, v in enumerate(valores):
            ax.text(i, min(v + 0.02, 0.97), f"{v:.3f}", ha="center", fontsize=8)
        ax.set_xlim(-0.5, len(valores) - 0.5)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(np.arange(0, 1.01, 0.1))
        ax.set_xlabel("Pliegue")
        ax.set_ylabel(_ETIQUETAS[met])
        ax.set_title(f"{_ETIQUETAS[met]} por pliegue")
        ax.grid(axis="y", alpha=0.3)
        # 'best' evita que la leyenda tape las etiquetas de valor, que quedan
        # arriba en el WER y abajo en accuracy/recall.
        ax.legend(fontsize=8, loc="best", framealpha=0.9)

    fig.suptitle(f"Validacion cruzada ({len(df_pliegues)} pliegues) - {nombre}",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    ruta = dir_fig / f"resumen_{nombre}.png"
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    print(f"[figura] {ruta}")
    return ruta


def graficar_matriz_confusion(y_real: np.ndarray, y_pred: np.ndarray, clases: List[str],
                              nombre: str, dir_fig: Path = DIR_FIGURAS,
                              n_pliegues: Optional[int] = None) -> Path:
    """Matriz de confusion normalizada por fila -> valores en [0,1]."""
    dir_fig.mkdir(parents=True, exist_ok=True)
    mc = confusion_matrix(y_real, y_pred, labels=list(range(len(clases))))
    with np.errstate(divide="ignore", invalid="ignore"):
        mc_n = mc.astype(float) / np.clip(mc.sum(axis=1, keepdims=True), 1, None)

    fig, ax = plt.subplots(figsize=(12.5, 10.5))
    im = ax.imshow(mc_n, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(clases)))
    ax.set_yticks(range(len(clases)))
    ax.set_xticklabels(clases, rotation=90, fontsize=7)
    ax.set_yticklabels(clases, fontsize=7)
    ax.set_xlabel("Prediccion")
    ax.set_ylabel("Clase real")
    sufijo = f" (agregada en {n_pliegues} pliegues)" if n_pliegues else ""
    ax.set_title(f"Matriz de confusion normalizada{sufijo} - {nombre}")
    cb = fig.colorbar(im, ax=ax, fraction=0.045)
    cb.set_label("Proporcion de la clase real  [0, 1]")
    fig.tight_layout()
    ruta = dir_fig / f"matriz_confusion_{nombre}.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print(f"[figura] {ruta}")
    return ruta


def graficar_recall_por_clase(y_real: np.ndarray, y_pred: np.ndarray, clases: List[str],
                              nombre: str, dir_fig: Path = DIR_FIGURAS) -> Path:
    """Recall de cada una de las 37 clases. Eje Y en [0,1]."""
    dir_fig.mkdir(parents=True, exist_ok=True)
    rec = recall_por_clase(y_real, y_pred, len(clases))
    orden = np.argsort(rec)

    fig, ax = plt.subplots(figsize=(14, 5))
    colores = plt.cm.RdYlGn(rec[orden])
    ax.bar(range(len(clases)), rec[orden], color=colores,
           edgecolor="black", linewidth=0.4)
    ax.axhline(rec.mean(), color="black", linestyle="--", linewidth=1.2,
               label=f"Recall macro = {rec.mean():.4f}")
    ax.set_xticks(range(len(clases)))
    ax.set_xticklabels([clases[i] for i in orden], rotation=90, fontsize=8)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(np.arange(0, 1.01, 0.1))
    ax.set_xlabel("Clase (ordenada de peor a mejor)")
    ax.set_ylabel("Recall")
    ax.set_title(f"Recall por clase - {nombre}")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    ruta = dir_fig / f"recall_por_clase_{nombre}.png"
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    print(f"[figura] {ruta}")
    return ruta


# ==============================================================================
# 12. ORQUESTADOR DE VALIDACION CRUZADA
# ==============================================================================

def ejecutar_validacion_cruzada(cfg: ConfigEntrenamiento,
                                fabrica_modelo: Callable[[int, ConfigEntrenamiento], nn.Module],
                                df: Optional[pd.DataFrame] = None,
                                clases: Optional[List[str]] = None) -> Dict[str, object]:
    """Entrena, valida y prueba el modelo en los cfg.n_pliegues pliegues y
    genera las graficas.

    fabrica_modelo(n_clases, cfg) -> nn.Module cuyo forward recibe el diccionario
    del lote ({'cuerpo': [B,T,3,H,W], 'manos': [...], ...}) y devuelve logits
    [B, n_clases].
    """
    fijar_semillas(cfg.semilla)
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    DIR_PESOS.mkdir(parents=True, exist_ok=True)

    if df is None or clases is None:
        df, clases = indexar_dataset()
        resumen_dataset(df, clases)

    n_clases = len(clases)
    pliegues = construir_pliegues(df, cfg)
    imprimir_pliegues(pliegues)

    print(f"\n### MODELO: {cfg.nombre} | modalidad={cfg.modalidad} | "
          f"dispositivo={DISPOSITIVO} ###")
    print(f"    cuerpo={cfg.tam_cuerpo}px  manos={cfg.tam_manos}px  "
          f"lote={cfg.tam_lote}  epocas<={cfg.epocas}  paciencia={cfg.paciencia}")

    criterio = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    historiales: Dict[int, pd.DataFrame] = {}
    filas_pliegue, y_real_tot, y_pred_tot = [], [], []
    t_inicio_global = time.time()

    for p in pliegues:
        k = p["pliegue"]
        fijar_semillas(cfg.semilla + k)
        car_tr, car_va, car_te = construir_cargadores(df, p["train"], p["val"],
                                                      p["test"], cfg)
        modelo = fabrica_modelo(n_clases, cfg).to(DISPOSITIVO)
        if k == 1:
            tot, ent = contar_parametros(modelo)
            print(f"    parametros: {tot:,} totales / {ent:,} entrenables")

        opt = construir_optimizador(modelo, cfg)
        plan = construir_planificador(opt, cfg, max(1, len(car_tr)))
        modo = "min" if cfg.metrica_vigilada == "wer" else "max"
        parada = ParadaTemprana(cfg.paciencia, cfg.delta_minimo, modo,
                                cfg.metrica_vigilada)

        print(f"\n--- Pliegue {k}/{cfg.n_pliegues} ---")
        registros, t0 = [], time.time()

        for epoca in range(1, cfg.epocas + 1):
            m_tr = entrenar_una_epoca(modelo, car_tr, criterio, opt, plan, cfg)
            r_va = evaluar(modelo, car_va, criterio, cfg, df, n_clases)
            m_va = r_va["metricas"]

            registros.append({
                "epoca": epoca,
                "train_perdida": m_tr["perdida"], "val_perdida": m_va["perdida"],
                "train_accuracy": m_tr["accuracy"], "val_accuracy": m_va["accuracy"],
                "train_recall_macro": m_tr["recall_macro"],
                "val_recall_macro": m_va["recall_macro"],
                "train_wer": m_tr["wer"], "val_wer": m_va["wer"],
                "lr": opt.param_groups[0]["lr"],
            })

            mejoro = parada.paso(float(m_va[cfg.metrica_vigilada]), modelo, epoca)
            print(f"  ep {epoca:3d}/{cfg.epocas} | "
                  f"perdida {m_tr['perdida']:.4f}/{m_va['perdida']:.4f} | "
                  f"acc {m_tr['accuracy']:.4f}/{m_va['accuracy']:.4f} | "
                  f"rec {m_va['recall_macro']:.4f} | wer {m_va['wer']:.4f} | "
                  f"lr {opt.param_groups[0]['lr']:.2e}"
                  f"{'  <- mejor' if mejoro else ''}")

            if parada.detener:
                print(f"  [early stopping] sin mejora de {cfg.metrica_vigilada} "
                      f"en {cfg.paciencia} epocas. Mejor epoca: {parada.mejor_epoca}")
                break

        parada.restaurar(modelo)
        modelo.to(DISPOSITIVO)

        r_te = evaluar(modelo, car_te, criterio, cfg, df, n_clases)
        m_te = r_te["metricas"]
        dur = time.time() - t0

        print(f"  >> PRUEBA pliegue {k}: accuracy={m_te['accuracy']:.4f}  "
              f"recall_macro={m_te['recall_macro']:.4f}  wer={m_te['wer']:.4f}  "
              f"({dur / 60:.1f} min)")

        historiales[k] = pd.DataFrame(registros)
        filas_pliegue.append({
            "pliegue": k,
            "accuracy": m_te["accuracy"],
            "recall_macro": m_te["recall_macro"],
            "wer": m_te["wer"],
            "perdida": m_te["perdida"],
            "mejor_epoca": parada.mejor_epoca,
            "epocas_corridas": len(registros),
            "minutos": dur / 60.0,
        })
        y_real_tot.append(r_te["y_real"])
        y_pred_tot.append(r_te["y_pred"])

        if cfg.guardar_pesos:
            ruta_w = DIR_PESOS / f"{cfg.nombre}_pliegue{k}.pt"
            torch.save({"state_dict": modelo.state_dict(),
                        "clases": clases, "config": asdict(cfg)}, ruta_w)

        # Liberar los trabajadores persistentes de este pliegue; si no, se
        # acumulan pliegue tras pliegue y agotan la RAM.
        del modelo, opt, plan, car_tr, car_va, car_te
        import gc; gc.collect()
        torch.cuda.empty_cache()

    # ---------------- Agregacion y reporte ----------------
    df_pliegues = pd.DataFrame(filas_pliegue)
    y_real = np.concatenate(y_real_tot)
    y_pred = np.concatenate(y_pred_tot)

    resumen = {
        "modelo": cfg.nombre,
        "modalidad": cfg.modalidad,
        "n_clases": n_clases,
        "n_secuencias": int(len(df)),
        "minutos_totales": (time.time() - t_inicio_global) / 60.0,
    }
    for met in ("accuracy", "recall_macro", "wer"):
        resumen[f"{met}_media"] = float(df_pliegues[met].mean())
        resumen[f"{met}_desv"] = float(df_pliegues[met].std())
    # Metricas sobre la union de los pliegues de prueba (cada secuencia una vez).
    agreg = calcular_metricas(y_real, y_pred, None, n_clases)
    resumen.update({f"{k}_agregado": v for k, v in agreg.items() if k != "perdida"})

    print("\n" + "=" * 78)
    print(f"RESUMEN DE VALIDACION CRUZADA - {cfg.nombre}")
    print("=" * 78)
    print(df_pliegues.to_string(index=False,
                                float_format=lambda v: f"{v:.4f}"))
    print("-" * 78)
    for met in ("accuracy", "recall_macro", "wer"):
        print(f"  {_ETIQUETAS[met]:<16}: "
              f"{resumen[f'{met}_media']:.4f} +- {resumen[f'{met}_desv']:.4f}   "
              f"(agregado: {resumen[f'{met}_agregado']:.4f})")
    print(f"  Tiempo total     : {resumen['minutos_totales']:.1f} min")
    print("=" * 78)

    # ---------------- Persistencia ----------------
    df_pliegues.to_csv(DIR_RESULTADOS / f"pliegues_{cfg.nombre}.csv", index=False)
    pd.concat([h.assign(pliegue=k) for k, h in historiales.items()]
              ).to_csv(DIR_RESULTADOS / f"historial_{cfg.nombre}.csv", index=False)
    pd.DataFrame({"y_real": y_real, "y_pred": y_pred,
                  "clase_real": [clases[i] for i in y_real],
                  "clase_pred": [clases[i] for i in y_pred]}
                 ).to_csv(DIR_RESULTADOS / f"predicciones_{cfg.nombre}.csv", index=False)
    with open(DIR_RESULTADOS / f"resumen_{cfg.nombre}.json", "w", encoding="utf-8") as fh:
        json.dump({"resumen": resumen, "config": asdict(cfg),
                   "por_pliegue": filas_pliegue}, fh, indent=2, ensure_ascii=False)

    # ---------------- Graficas ----------------
    graficar_historial(historiales, cfg.nombre)
    graficar_resumen_pliegues(df_pliegues, cfg.nombre)
    graficar_matriz_confusion(y_real, y_pred, clases, cfg.nombre, n_pliegues=cfg.n_pliegues)
    graficar_recall_por_clase(y_real, y_pred, clases, cfg.nombre)

    return {"resumen": resumen, "por_pliegue": df_pliegues,
            "historiales": historiales, "y_real": y_real, "y_pred": y_pred}


# ==============================================================================
# 13. CLI COMPARTIDA POR LOS SEIS MODELOS
# ==============================================================================

def en_cuaderno() -> bool:
    """True si el codigo se esta ejecutando dentro de un kernel de Jupyter."""
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and "IPKernelApp" in getattr(shell, "config", {})
    except Exception:
        return False


def leer_argumentos(ap: argparse.ArgumentParser,
                    argv: Optional[List[str]] = None) -> argparse.Namespace:
    """`parse_args` seguro tanto en un script como en un cuaderno.

    En un cuaderno `sys.argv` contiene los argumentos del kernel (`-f
    .../kernel-xxx.json`), que argparse no reconoce y harian abortar la celda.
    En ese caso se ignoran y se usa la configuracion por defecto del modelo, que
    se puede ajustar editando CONFIG directamente.
    """
    if argv is None and en_cuaderno():
        argv = []
    return ap.parse_args(argv)


def parser_comun(descripcion: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=descripcion,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--modalidad", choices=["AN", "ANH", "dual"], default=None,
                    help="AN=cuerpo, ANH=manos, dual=ambos flujos")
    ap.add_argument("--gpu", type=int, default=None,
                    help="indice de la GPU a usar (como en nvidia-smi); "
                         "se aplica al importar datos_comun")
    ap.add_argument("--epocas", type=int, default=None)
    ap.add_argument("--lote", type=int, default=None, dest="tam_lote")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--paciencia", type=int, default=None)
    ap.add_argument("--pliegues", type=int, default=None, dest="n_pliegues")
    ap.add_argument("--workers", type=int, default=None, dest="num_workers")
    ap.add_argument("--semilla", type=int, default=None)
    ap.add_argument("--sin-amp", action="store_true", help="desactiva bfloat16")
    ap.add_argument("--rapido", action="store_true",
                    help="prueba de humo: 2 pliegues, 2 epocas, sin guardar pesos")
    return ap


def aplicar_argumentos(cfg: ConfigEntrenamiento, args: argparse.Namespace
                       ) -> ConfigEntrenamiento:
    for campo in ("modalidad", "epocas", "tam_lote", "lr", "paciencia",
                  "n_pliegues", "num_workers", "semilla"):
        valor = getattr(args, campo, None)
        if valor is not None:
            setattr(cfg, campo, valor)
    if getattr(args, "sin_amp", False):
        cfg.amp = False
    if getattr(args, "rapido", False):
        cfg.epocas = 2
        cfg.n_pliegues = 2
        cfg.epocas_calentamiento = 0
        cfg.paciencia = 99
        cfg.guardar_pesos = False
        cfg.nombre = cfg.nombre + "_rapido"
    return cfg


if __name__ == "__main__":
    # Ejecutado directamente: solo indexa, verifica los pliegues y dibuja la
    # distribucion del dataset. No entrena nada.
    fijar_semillas()
    df, clases = indexar_dataset()
    resumen_dataset(df, clases)
    cfg = ConfigEntrenamiento(nombre="verificacion")
    imprimir_pliegues(construir_pliegues(df, cfg))
    print("\nComprobacion del WER sobre un caso de juguete:")
    yr = np.array([0, 1, 2, 3, 4])
    yp = np.array([0, 1, 9, 3, 9])
    print("  y_real =", yr.tolist())
    print("  y_pred =", yp.tolist())
    print("  WER    =", tasa_error_palabra(yr, yp), " (esperado 0.4 = 2/5)")
    print("  1-acc  =", 1 - (yr == yp).mean())
