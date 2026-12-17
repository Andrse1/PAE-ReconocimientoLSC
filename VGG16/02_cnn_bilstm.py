# -*- coding: utf-8 -*-
"""
================================================================================
 MODELO 2 - CNN + BiLSTM (con atencion multi-cabeza)
================================================================================
Misma espina dorsal convolucional que el modelo 01, pero la cabeza temporal es
una LSTM BIDIRECCIONAL seguida de una agregacion por atencion multi-cabeza.

ARQUITECTURA
--------------------------------------------------------------------------------
    Entrada secuencia  [B, T=6, 3, H, W]
            |
            v
    VGG-16 preentrenada en ImageNet, compartida en el tiempo
            |
            v   [B, T, 512] por flujo  ->  concatenacion si modalidad='dual'
    Proyeccion lineal + LayerNorm + GELU   ->  [B, T, 512]
            |
            v
    BiLSTM, 2 capas, oculto=512 por direccion  ->  [B, T, 1024]
            |
            v
    Atencion multi-cabeza (4 cabezas) con un token de consulta aprendido
    sobre los T=6 estados  ->  [B, 1024]
            |                      (+ concatenacion con la media temporal)
            v
    LayerNorm -> Dropout(0.3) -> Linear(2048, 37)  ->  logits

POR QUE ESTE DISENO
--------------------------------------------------------------------------------
* Bidireccionalidad: una sena no se desambigua solo con su pasado. La
  configuracion final de la mano (frames 5-6) ayuda a interpretar el movimiento
  inicial, y viceversa. Leer la secuencia en ambos sentidos aprovecha eso.
  CorrNet+ usa tambien una BiLSTM de 2 capas como modulo de contexto largo
  (seccion IV-A2 del articulo), lo que hace de este modelo la linea base mas
  comparable con el archivo 04.
* Atencion multi-cabeza en lugar de tomar solo el ultimo estado: en una secuencia
  de 6 frames los instantes no aportan por igual (hay frames de transicion y
  frames de configuracion plena). La atencion aprende a ponderarlos, que es la
  misma idea del modulo de atencion temporal de CorrNet+.
* Se concatena tambien la media temporal como descriptor robusto de respaldo:
  si la atencion colapsa en un solo frame, la media conserva el contexto global.

REGULARIZACION
--------------------------------------------------------------------------------
AdamW (wd=0.05) + label smoothing 0.1 + dropout 0.3 + dropout 0.1 en la atencion
+ aumento de datos con coherencia temporal + recorte de gradiente a 5.0 +
early stopping con restauracion de los mejores pesos.

USO
--------------------------------------------------------------------------------
    python 02_cnn_bilstm.py
    python 02_cnn_bilstm.py --modalidad ANH
    python 02_cnn_bilstm.py --rapido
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
CAPAS_BILSTM = 2
CABEZAS_ATENCION = 4

CONFIG = ConfigEntrenamiento(
    nombre="cnn_bilstm",
    modalidad="dual",
    tam_cuerpo=224,
    tam_manos=112,
    epocas=60,
    tam_lote=16,
    lr=3e-4,
    lr_backbone=3e-5,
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
# BLOQUES
# ==============================================================================

class AgrupacionAtencionMultiCabeza(nn.Module):
    """Resume [B, T, D] en [B, D] con atencion multi-cabeza.

    Un token de consulta aprendido (query) atiende a los T estados de la BiLSTM.
    Equivale a una agrupacion ponderada cuyos pesos dependen del contenido, con
    varias cabezas que pueden especializarse en aspectos distintos de la sena
    (p. ej. una en el inicio del movimiento y otra en la postura final).
    """

    def __init__(self, dim: int, n_cabezas: int = 4, dropout: float = 0.1):
        super().__init__()
        self.consulta = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.atencion = nn.MultiheadAttention(dim, n_cabezas, dropout=dropout,
                                              batch_first=True)
        self.norma = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # [B, T, D] -> [B, D]
        x = self.norma(x)
        q = self.consulta.expand(x.size(0), -1, -1)       # [B, 1, D]
        contexto, _ = self.atencion(q, x, x, need_weights=False)
        return contexto.squeeze(1)

    @torch.no_grad()
    def pesos_atencion(self, x: torch.Tensor) -> torch.Tensor:
        """Pesos por frame, utiles para inspeccionar que instantes mira el modelo."""
        x = self.norma(x)
        q = self.consulta.expand(x.size(0), -1, -1)
        _, pesos = self.atencion(q, x, x, need_weights=True, average_attn_weights=True)
        return pesos.squeeze(1)                           # [B, T]


# ==============================================================================
# MODELO
# ==============================================================================

class CNN_BiLSTM(nn.Module):
    """VGG-16 por frame + BiLSTM + atencion multi-cabeza + clasificador."""

    def __init__(self, n_clases: int, cfg: ConfigEntrenamiento,
                 dim_oculta: int = DIM_OCULTA, capas: int = CAPAS_BILSTM,
                 n_cabezas: int = CABEZAS_ATENCION):
        super().__init__()
        self.extractor = ExtractorDosFlujos(cfg, ARQUITECTURA_CNN, PREENTRENADO)

        self.proyeccion = nn.Sequential(
            nn.Linear(self.extractor.dim_salida, dim_oculta),
            nn.LayerNorm(dim_oculta),
            nn.GELU(),
            nn.Dropout(cfg.dropout * 0.5),
        )

        self.bilstm = nn.LSTM(
            input_size=dim_oculta,
            hidden_size=dim_oculta,
            num_layers=capas,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if capas > 1 else 0.0,
        )
        dim_bi = dim_oculta * 2

        self.agrupacion = AgrupacionAtencionMultiCabeza(dim_bi, n_cabezas, dropout=0.1)

        self.clasificador = nn.Sequential(
            nn.LayerNorm(dim_bi * 2),      # atencion ++ media temporal
            nn.Dropout(cfg.dropout),
            nn.Linear(dim_bi * 2, n_clases),
        )
        self._inicializar_recurrente()

    def _inicializar_recurrente(self) -> None:
        for nombre, p in self.bilstm.named_parameters():
            if "weight_ih" in nombre:
                nn.init.xavier_uniform_(p)
            elif "weight_hh" in nombre:
                nn.init.orthogonal_(p)
            elif "bias" in nombre:
                nn.init.zeros_(p)
                n = p.size(0)
                p.data[n // 4: n // 2].fill_(1.0)   # puerta de olvido

    def forward(self, lote: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.extractor(lote)            # [B, T, D]
        x = self.proyeccion(x)              # [B, T, dim_oculta]
        salidas, _ = self.bilstm(x)         # [B, T, 2*dim_oculta]

        atendido = self.agrupacion(salidas)         # [B, 2H]
        promedio = salidas.mean(dim=1)              # [B, 2H]
        resumen = torch.cat([atendido, promedio], dim=-1)
        return self.clasificador(resumen)


def construir_modelo(n_clases: int, cfg: ConfigEntrenamiento) -> nn.Module:
    return CNN_BiLSTM(n_clases, cfg)


# ==============================================================================
# EJECUCION
# ==============================================================================

def main() -> None:
    ap = parser_comun("Modelo 2: CNN (VGG-16) + BiLSTM con atencion sobre LSC70")
    cfg = aplicar_argumentos(CONFIG, leer_argumentos(ap))

    fijar_semillas(cfg.semilla)
    df, clases = indexar_dataset()
    resumen_dataset(df, clases)

    ejecutar_validacion_cruzada(cfg, construir_modelo, df, clases)


if __name__ == "__main__":
    main()
