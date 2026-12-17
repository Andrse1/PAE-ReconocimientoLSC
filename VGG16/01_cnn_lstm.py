# -*- coding: utf-8 -*-
"""
================================================================================
 MODELO 1 - CNN + LSTM
================================================================================
Reconocimiento de senas aisladas de LSC70 con un extractor convolucional 2D
seguido de una red recurrente LSTM unidireccional.

ARQUITECTURA
--------------------------------------------------------------------------------
    Entrada secuencia  [B, T=6, 3, H, W]   (flujo cuerpo LSC70AN y/o manos LSC70ANH)
            |
            v
    VGG-16 preentrenada en ImageNet, compartida en el tiempo
    (cada uno de los 6 frames pasa INDEPENDIENTEMENTE por la CNN)
            |
            v   [B, T, 512]  por flujo   ->  concatenacion si modalidad='dual'
    Proyeccion lineal + LayerNorm + GELU  ->  [B, T, 512]
            |
            v
    LSTM unidireccional, 2 capas, oculto=512, dropout entre capas
            |
            v
    Ultimo estado oculto h_T de la capa superior  ->  [B, 512]
            |
            v
    Dropout(0.3) -> Linear(512, 37)  ->  logits

POR QUE ESTE DISENO
--------------------------------------------------------------------------------
* La CNN 2D se aplica por frame y no en 3D. Es la misma eleccion que hace
  CorrNet+ (nota al pie 2 del articulo): las CNN 3D no dan fronteras temporales
  tan precisas como las 2D y cuestan mucho mas.
* La LSTM unidireccional procesa la sena en el orden natural de ejecucion y
  resume toda la trayectoria en su ultimo estado oculto. Es la linea base
  recurrente clasica contra la que se compara la BiLSTM del archivo 02.
* La proyeccion previa reduce la dimension (1024 en modo dual -> 512) para que
  la LSTM no quede dominada por el numero de parametros de la capa de entrada.

REGULARIZACION
--------------------------------------------------------------------------------
AdamW (wd=0.05) + label smoothing 0.1 + dropout 0.3 en la cabeza y entre capas
de la LSTM + aumento de datos con coherencia temporal + recorte de gradiente a
5.0 (clave en recurrentes) + early stopping con restauracion de los mejores pesos.

USO
--------------------------------------------------------------------------------
    python 01_cnn_lstm.py                      # configuracion por defecto (dual)
    python 01_cnn_lstm.py --modalidad AN       # solo cuerpo
    python 01_cnn_lstm.py --modalidad ANH      # solo manos
    python 01_cnn_lstm.py --rapido             # prueba de humo (2 pliegues, 2 epocas)
================================================================================
"""

from __future__ import annotations

import os
# Limita los hilos de OpenBLAS/MKL/OMP ANTES de importar numpy/torch. Cada
# trabajador del DataLoader (spawn en Windows) reserva buffers por hilo; con 48
# hilos x 16 procesos se agota la memoria comprometida ("OpenBLAS error: Memory
# allocation still failed" / "DataLoader worker exited unexpectedly").
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
from pathlib import Path
from typing import Dict

try:                           # ejecutandose como script .py
    _RAIZ = Path(__file__).resolve().parent
except NameError:              # en un cuaderno no existe __file__
    _RAIZ = Path.cwd()
sys.path.insert(0, str(_RAIZ))

import torch
import torch.nn as nn

from datos_comun import (
    ConfigEntrenamiento,
    ExtractorDosFlujos,
    aplicar_argumentos,
    ejecutar_validacion_cruzada,
    fijar_semillas,
    indexar_dataset,
    leer_argumentos,
    parser_comun,
    resumen_dataset,
)


# ==============================================================================
# CONFIGURACION
# ==============================================================================

ARQUITECTURA_CNN = "vgg16"
PREENTRENADO = True
DIM_OCULTA = 512
CAPAS_LSTM = 2

CONFIG = ConfigEntrenamiento(
    nombre="cnn_lstm",
    modalidad="dual",
    tam_cuerpo=224,
    tam_manos=112,
    epocas=60,
    tam_lote=16,
    lr=3e-4,              # cabeza recurrente (aprende desde cero)
    lr_backbone=3e-5,     # CNN preentrenada: 10x menor para no destruir ImageNet
    weight_decay=0.05,
    label_smoothing=0.1,
    dropout=0.3,
    recorte_gradiente=5.0,
    planificador="coseno",
    epocas_calentamiento=3,
    paciencia=12,
    metrica_vigilada="recall_macro",
    n_pliegues=5,
)


# ==============================================================================
# MODELO
# ==============================================================================

class CNN_LSTM(nn.Module):
    """VGG-16 por frame + LSTM unidireccional + clasificador lineal."""

    def __init__(self, n_clases: int, cfg: ConfigEntrenamiento,
                 dim_oculta: int = DIM_OCULTA, capas: int = CAPAS_LSTM):
        super().__init__()
        self.extractor = ExtractorDosFlujos(cfg, ARQUITECTURA_CNN, PREENTRENADO)

        self.proyeccion = nn.Sequential(
            nn.Linear(self.extractor.dim_salida, dim_oculta),
            nn.LayerNorm(dim_oculta),
            nn.GELU(),
            nn.Dropout(cfg.dropout * 0.5),
        )

        self.lstm = nn.LSTM(
            input_size=dim_oculta,
            hidden_size=dim_oculta,
            num_layers=capas,
            batch_first=True,
            bidirectional=False,
            dropout=cfg.dropout if capas > 1 else 0.0,
        )

        self.clasificador = nn.Sequential(
            nn.LayerNorm(dim_oculta),
            nn.Dropout(cfg.dropout),
            nn.Linear(dim_oculta, n_clases),
        )
        self._inicializar_recurrente()

    def _inicializar_recurrente(self) -> None:
        """Inicializacion ortogonal de los pesos recurrentes y sesgo de la puerta
        de olvido a 1: estabiliza el entrenamiento y evita que la LSTM olvide
        demasiado pronto al principio."""
        for nombre, p in self.lstm.named_parameters():
            if "weight_ih" in nombre:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in nombre:
                nn.init.orthogonal_(p)
            elif "bias" in nombre:
                nn.init.zeros_(p)
                n = p.size(0)
                p.data[n // 4: n // 2].fill_(1.0)   # puerta de olvido

    def forward(self, lote: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.extractor(lote)          # [B, T, D]
        x = self.proyeccion(x)            # [B, T, dim_oculta]
        salidas, (h_n, _) = self.lstm(x)  # salidas [B,T,H], h_n [capas,B,H]
        resumen = h_n[-1]                 # ultimo estado oculto, capa superior
        return self.clasificador(resumen)


def construir_modelo(n_clases: int, cfg: ConfigEntrenamiento) -> nn.Module:
    return CNN_LSTM(n_clases, cfg)


# ==============================================================================
# EJECUCION
# ==============================================================================

def main() -> None:
    ap = parser_comun("Modelo 1: CNN (VGG-16) + LSTM sobre LSC70")
    cfg = aplicar_argumentos(CONFIG, leer_argumentos(ap))

    fijar_semillas(cfg.semilla)
    df, clases = indexar_dataset()
    resumen_dataset(df, clases)

    ejecutar_validacion_cruzada(cfg, construir_modelo, df, clases)


if __name__ == "__main__":
    main()
