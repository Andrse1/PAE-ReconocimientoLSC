# -*- coding: utf-8 -*-
"""
================================================================================
 MODELO 5 - SWIN TRANSFORMER (Shifted Window Transformer)
================================================================================
Siguiendo el articulo:

    Yayla, R.; Ucgun, H.; Abbas, M.
    "Pose-Based Static Sign Language Recognition with Deep Learning for Turkish,
     Arabic, and American Sign Languages". Sensors 2026, 26, 524.
    Seccion 2.2.2 (Swin Transformer) y seccion 3.5 (hiperparametros).

--------------------------------------------------------------------------------
QUE DICE EL ARTICULO
--------------------------------------------------------------------------------
* Variante: Swin Transformer-Tiny (Swin-T) inicializada con pesos preentrenados
  en ImageNet y ajustada (fine-tuning) sobre el conjunto de senas. Seccion 2.4.1.
* Entrada homogeneizada a 224 x 224 px. Seccion 2.6.2.
* Optimizador AdamW, 50 epocas, lote de 32, planificador de recocido por coseno.
  Seccion 2.4.1 y 3.5.
* Learning rate pequeno, 5 x 10^-5: el articulo subraya que "the use of a smaller
  learning rate has been necessary to stabilize training compared to CNNs,
  reflecting the sensitivity of the self-attention mechanism to initialization".
* Validacion cruzada de 5 pliegues. Seccion 2.4.1.
* Resultados que reporta: segundo mejor de los tres modelos comparados, por
  detras de Vision Mamba. Accuracy 0.95 (ArSL), 0.87 (TSL), 0.92 (ASL);
  F1 0.95 / 0.89 / 0.94. Es tambien el mas lento en inferencia (25.1 ms/frame,
  39.8 FPS) por la complejidad cuadratica de la autoatencion dentro de cada
  ventana. Tablas 4 y 7.

--------------------------------------------------------------------------------
POR QUE SWIN Y NO UN ViT CLASICO
--------------------------------------------------------------------------------
Un ViT estandar calcula autoatencion global y su coste crece de forma cuadratica
con la resolucion. Swin lo resuelve con dos ideas (seccion 2.2.2 del articulo):

  1. JERARQUIA. Cuatro etapas que van reduciendo la resolucion y duplicando los
     canales (56x56x96 -> 28x28x192 -> 14x14x384 -> 7x7x768 para la entrada de
     224). Produce caracteristicas multiescala, como una CNN.
  2. VENTANAS DESPLAZADAS. La atencion se calcula solo dentro de ventanas
     locales de 7x7 parches, y en bloques alternos la rejilla de ventanas se
     DESPLAZA media ventana. Ese desplazamiento es lo que conecta ventanas
     vecinas sin pagar atencion global, dejando el coste lineal con la entrada.

Para senas esto es util porque la informacion discriminante esta concentrada en
regiones pequenas (mano, dedos, cara) pero su posicion relativa al cuerpo
tambien importa: las ventanas capturan lo primero y la jerarquia lo segundo.

--------------------------------------------------------------------------------
ARQUITECTURA IMPLEMENTADA
--------------------------------------------------------------------------------
    [B, T=6, 3, 224, 224]
         |
    Swin-T (ImageNet), aplicado a cada frame POR SEPARADO
    (los 6 frames se aplanan en el eje de lote)
         |
         v  [B, T, 768] por flujo  ->  concatenacion si modalidad='dual'
    Atencion temporal (agregacion ponderada de los 6 frames)  ->  [B, D]
         |
    LayerNorm -> Dropout(0.3) -> Linear(D, 37)  ->  logits

ADAPTACION AL DATASET (y por que)
--------------------------------------------------------------------------------
El articulo clasifica FRAMES ESTATICOS aislados: su unidad de muestra es una
imagen. Aqui la unidad es una secuencia de 6 frames (ver datos_comun.py,
seccion 2). Para que Swin produzca una prediccion por secuencia y siga siendo
comparable con los otros cinco modelos se anade una agregacion temporal por
atencion sobre los descriptores por frame. El BACKBONE queda intacto: es
exactamente el Swin-T del articulo, y si se fija T=1 el montaje coincide con el
suyo.

Otras diferencias respecto al articulo, deliberadas:
  * El articulo alimenta los modelos con un vector de 258 rasgos de MediaPipe.
    LSC70 no trae landmarks, asi que se usa la imagen RGB directamente, que es
    ademas el dominio en el que Swin-T fue preentrenado.
  * El articulo aumenta los datos con volteo; aqui se desactiva porque en LSC
    puede cambiar el significado de la sena (ver datos_comun.py, seccion 4).
  * Lote: el articulo usa 32 IMAGENES. Aqui el lote es de 8 SECUENCIAS, es decir
    48 imagenes por flujo y paso, del mismo orden de magnitud.

REGULARIZACION
--------------------------------------------------------------------------------
AdamW (el optimizador del articulo) con weight decay 0.05 + label smoothing 0.1
+ dropout 0.3 en la cabeza + profundidad estocastica 0.1 en los bloques de Swin
(se reajusta desde el 0.2 por defecto de torchvision, demasiado agresivo para un
conjunto de 2.584 muestras) + aumento de datos + early stopping.

USO
--------------------------------------------------------------------------------
    python 05_swin_transformer.py
    python 05_swin_transformer.py --modalidad AN
    python 05_swin_transformer.py --rapido
================================================================================
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

try:                           # ejecutandose como script .py
    _RAIZ = Path(__file__).resolve().parent
except NameError:              # en un cuaderno no existe __file__
    _RAIZ = Path.cwd()
sys.path.insert(0, str(_RAIZ))

import torch
import torch.nn as nn

from datos_comun import (
    AtencionTemporal,
    ConfigEntrenamiento,
    aplicar_argumentos,
    ejecutar_validacion_cruzada,
    fijar_semillas,
    indexar_dataset,
    leer_argumentos,
    parser_comun,
    resumen_dataset,
)


# ==============================================================================
# CONFIGURACION (valores del articulo Sensors 2026, 26, 524)
# ==============================================================================

VARIANTE_SWIN = "swin_t"     # Swin Transformer-Tiny (seccion 2.4.1)
PREENTRENADO = True          # pesos de ImageNet (seccion 2.4.1)
PROB_PROFUNDIDAD_ESTOCASTICA = 0.1

CONFIG = ConfigEntrenamiento(
    nombre="swin_transformer",
    modalidad="dual",
    tam_cuerpo=480,          
    tam_manos=120,           
                             # interpola y duplica el coste sin anadir detalle
    epocas=50,               # seccion 3.5
    tam_lote=8,              # 8 secuencias = 48 imagenes/flujo (articulo: 32 img)
    lr=5e-4,                 # cabeza nueva (atencion temporal + clasificador)
    lr_backbone=5e-5,        # seccion 3.5: 5e-5 para estabilizar la autoatencion
    weight_decay=0.05,
    label_smoothing=0.1,
    dropout=0.3,
    drop_path=PROB_PROFUNDIDAD_ESTOCASTICA,
    recorte_gradiente=5.0,
    planificador="coseno",   # seccion 2.4.1: cosine annealing
    epocas_calentamiento=3,
    paciencia=10,
    metrica_vigilada="recall_macro",
    n_pliegues=5,            # seccion 2.4.1: 5-fold cross-validation
)


# ==============================================================================
# COLUMNA SWIN
# ==============================================================================

def crear_swin(variante: str = VARIANTE_SWIN, preentrenado: bool = PREENTRENADO,
               drop_path: float = PROB_PROFUNDIDAD_ESTOCASTICA):
    """Devuelve (backbone sin cabeza, dimension de salida).

    torchvision fija stochastic_depth_prob en el constructor de cada variante
    (0.2 para swin_t) y no admite sobreescribirlo por argumento, asi que se
    ajusta recorriendo los modulos StochasticDepth ya construidos.
    """
    from torchvision import models as tvm
    from torchvision.ops import StochasticDepth

    catalogo = {
        "swin_t": (tvm.swin_t, tvm.Swin_T_Weights.IMAGENET1K_V1, 768),
        "swin_s": (tvm.swin_s, tvm.Swin_S_Weights.IMAGENET1K_V1, 768),
        "swin_b": (tvm.swin_b, tvm.Swin_B_Weights.IMAGENET1K_V1, 1024),
    }
    if variante not in catalogo:
        raise ValueError(f"Variante Swin no soportada: {variante}")
    ctor, pesos, dim = catalogo[variante]

    red = ctor(weights=pesos if preentrenado else None)
    red.head = nn.Identity()               # se descarta el clasificador de 1000 clases
    for modulo in red.modules():
        if isinstance(modulo, StochasticDepth):
            modulo.p = drop_path
    return red, dim


class ColumnaSwinTemporal(nn.Module):
    """Aplica Swin a cada frame de la secuencia: [B,T,3,H,W] -> [B,T,D]."""

    def __init__(self, variante: str = VARIANTE_SWIN, preentrenado: bool = PREENTRENADO,
                 drop_path: float = PROB_PROFUNDIDAD_ESTOCASTICA):
        super().__init__()
        self.red, self.dim_salida = crear_swin(variante, preentrenado, drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        z = self.red(x.flatten(0, 1))      # [B*T, D]
        return z.unflatten(0, (b, t))      # [B, T, D]


# ==============================================================================
# MODELO
# ==============================================================================

class SwinSecuencias(nn.Module):
    """Swin-T por frame + agregacion temporal por atencion + clasificador."""

    def __init__(self, n_clases: int, cfg: ConfigEntrenamiento):
        super().__init__()
        self.cfg = cfg
        self.columna_cuerpo = ColumnaSwinTemporal(
            VARIANTE_SWIN, PREENTRENADO, cfg.drop_path) if cfg.usa_cuerpo() else None
        self.columna_manos = ColumnaSwinTemporal(
            VARIANTE_SWIN, PREENTRENADO, cfg.drop_path) if cfg.usa_manos() else None

        dim = sum(c.dim_salida for c in
                  (self.columna_cuerpo, self.columna_manos) if c is not None)

        self.agregacion = AtencionTemporal(dim, dropout=0.1)
        self.clasificador = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(cfg.dropout),
            nn.Linear(dim, n_clases),
        )

    def parametros_backbone(self) -> List[nn.Parameter]:
        """Pesos de ImageNet -> cfg.lr_backbone (5e-5, el valor del articulo)."""
        params: List[nn.Parameter] = []
        for col in (self.columna_cuerpo, self.columna_manos):
            if col is not None:
                params.extend(col.red.parameters())
        return params

    def forward(self, lote: Dict[str, torch.Tensor]) -> torch.Tensor:
        rasgos = []
        if self.columna_cuerpo is not None:
            rasgos.append(self.columna_cuerpo(lote["cuerpo"]))
        if self.columna_manos is not None:
            rasgos.append(self.columna_manos(lote["manos"]))
        x = torch.cat(rasgos, dim=-1)       # [B, T, D]
        return self.clasificador(self.agregacion(x))


def construir_modelo(n_clases: int, cfg: ConfigEntrenamiento) -> nn.Module:
    return SwinSecuencias(n_clases, cfg)


# ==============================================================================
# EJECUCION
# ==============================================================================

def main() -> None:
    ap = parser_comun("Modelo 5: Swin Transformer (Sensors 2026, 26, 524) sobre LSC70")
    cfg = aplicar_argumentos(CONFIG, leer_argumentos(ap))

    fijar_semillas(cfg.semilla)
    df, clases = indexar_dataset()
    resumen_dataset(df, clases)

    print(f"[Swin] variante={VARIANTE_SWIN}  preentrenado={PREENTRENADO}  "
          f"drop_path={cfg.drop_path}  lr_backbone={cfg.lr_backbone}")

    ejecutar_validacion_cruzada(cfg, construir_modelo, df, clases)


if __name__ == "__main__":
    main()
