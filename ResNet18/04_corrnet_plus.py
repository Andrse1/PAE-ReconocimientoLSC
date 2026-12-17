# -*- coding: utf-8 -*-
"""
================================================================================
 MODELO 4 - CorrNet+  (Hu, Feng, Gao, Liu, Wan - arXiv:2404.11111, 2024)
 "CorrNet+: Sign Language Recognition and Translation via Spatial-Temporal
  Correlation"
================================================================================
Implementacion de la CONFIGURACION DE MEJOR DESEMPENO reportada en el articulo
(18.0% / 18.2% WER en Dev/Test de PHOENIX2014), adaptada al reconocimiento
AISLADO de LSC70.

--------------------------------------------------------------------------------
ARQUITECTURA DEL ARTICULO (Fig. 2)
--------------------------------------------------------------------------------
    Entrada [T, 3, H, W]
        |
    ResNet-18 (ImageNet)  ->  etapa 1
        |
    etapa 2  ->  [ST-Correlation, L=2 ]
        |
    etapa 3  ->  [ST-Correlation, L=6 ]
        |
    etapa 4  ->  [ST-Correlation, L=10]
        |
    pooling espacial -> [T, 512]
        |
    1D CNN {K5, P2, K5, P2}        (modelado temporal de corto alcance)
        |
    BiLSTM de 2 capas, oculto 1024 (modelado temporal de largo alcance)
        |
    Capa totalmente conectada -> clases

Cada bloque ST-Correlation (Fig. 2, recuadro derecho) contiene:

    y = x + alpha * (E  x  M)        <- Ec. (11), alpha inicializado a 0
    z = y + lambda * (y x U)         <- Ec. (14), lambda inicializado a 0

  E viene del MODULO DE CORRELACION       (Fig. 4)
  M viene del MODULO DE IDENTIFICACION    (Fig. 5)
  U viene del MODULO DE ATENCION TEMPORAL (Fig. 6)

--------------------------------------------------------------------------------
1) MODULO DE CORRELACION  -  Ecuaciones (2)-(8), Fig. 4
--------------------------------------------------------------------------------
Condensa cada frame en UN solo descriptor y correlaciona ese descriptor con los
L frames vecinos. Asi la complejidad cae de O(H^2 W^2) (CorrNet original) a
O(HW): 3.60 GFLOPs -> 0.01 GFLOPs.

    x_avg = AvgPool(x)                                   Ec. (2)
    x_max = MaxPool(x)                                   Ec. (3)
    x_att = MLP(MHA(query=q, key=x, value=x))            Ec. (4)   1 cabeza, MLP x1
    x_p   = x_avg*g1 + x_max*g2 + x_att*g3               Ec. (5)   g inicializado a 1/3
    A_L   = sum_C ( x_p  *  x_L )                        Ec. (6)
    A_L^  = sigmoid(A_L) - 0.5                           Ec. (7)
    E     = sum_{l,i,j} A_L^ * x_L * beta_l              Ec. (8)   beta inicializado a 1/L

El restar 0.5 es deliberado (Ec. 7): deja las regiones informativas con valores
POSITIVOS y las redundantes con valores NEGATIVOS, en lugar de solo atenuarlas.

Ablaciones del articulo que justifican la configuracion elegida:
  Tabla III  L = [2, 6, 10] es el optimo (18.0/18.2). Invertirlo a [10,6,2] da
             18.6/18.8 y agrandarlo a [6,10,14] da 18.3/18.4.
  Tabla IV   Las TRES agregaciones juntas (Avg+Max+Att) dan 18.0/18.2;
             solo Avg da 18.5/18.8; Avg+Max da 18.3/18.5.

--------------------------------------------------------------------------------
2) MODULO DE IDENTIFICACION  -  Ecuaciones (9)-(11), Fig. 5
--------------------------------------------------------------------------------
Localiza las regiones espaciales informativas (manos, cara) usando un vecindario
espacio-temporal amplio, descompuesto en ramas paralelas de dilatacion creciente
en vez de un unico nucleo 3D grande.

    x_r = conv_{1x1x1}(x)                     C -> C/r,  r = 16
    x_m = sum_{i=1..Ns} sum_{j=1..Nt} sigma_ij * conv_ij(x_r)        Ec. (9)
          conv_ij: nucleo Kt x Ks x Ks = 3x3x3, dilatacion (j, i, i),
                   groups = C/r  (convolucion por grupos)
    M   = sigmoid(conv_{1x1x1}(x_m)) - 0.5                           Ec. (10)
    y   = x + alpha * E * M                                          Ec. (11)

  Tabla V  Nt=4, Ns=3 es el optimo (18.0/18.2) -> 12 ramas paralelas.
           Ns=2 da 18.4/18.6, Ns=4 da 18.3/18.5, Nt=2 da 18.6/18.7, Nt=5 da 18.5/18.6.
           Una convolucion normal equivalente (Kt=9, Ks=7) da 19.1/19.2 PEOR
           con mas parametros: la descomposicion multiescala es mejor, no solo
           mas barata.

--------------------------------------------------------------------------------
3) MODULO DE ATENCION TEMPORAL  -  Ecuaciones (12)-(14), Fig. 6
--------------------------------------------------------------------------------
No todos los frames aportan igual: unos llevan la configuracion plena de la sena
y otros son transiciones. Este modulo los pondera.

    y_r = conv_{k=1}(SpatialPool(y))          C -> C/r
    y_m = sum_{i=1..Mt} delta_i * conv_i(y_r)                        Ec. (12)
          conv_i: nucleo temporal Pt = 3, dilatacion i, por grupos
    U   = sigmoid(conv_{k=1}(y_m)) - 0.5                             Ec. (13)
    z   = y + lambda * y * U                                         Ec. (14)

  Tabla VI  Mt=3 es el optimo (18.0/18.2); Mt=1 da 18.6/18.7, Mt=5 da 18.3/18.5.
            Un nucleo unico Pt=5 con el mismo campo receptivo da 19.1/19.2.
            La forma residual CON el -0.5 es la mejor: (U-0.5)*y + y = 18.0/18.2,
            frente a U*y = 21.2/22.1 (peor que la linea base) y U*y+y = 19.6/20.3.

--------------------------------------------------------------------------------
ADAPTACIONES A LSC70 (reconocimiento AISLADO, no continuo)
--------------------------------------------------------------------------------
El articulo resuelve CSLR: videos de 150-300 frames, varios glosses por video y
perdida CTC. LSC70 tiene 6 frames y un solo gloss por muestra. Los cambios
minimos necesarios, todos documentados:

 (a) PERDIDA. CTC exige una secuencia de etiquetas; aqui hay una sola clase, asi
     que se usa entropia cruzada con label smoothing. Por el mismo motivo se
     omiten las perdidas auxiliares VE/VA de VAC y la TLP, que son
     especificas de la alineacion CTC.

 (b) 1D CNN. La configuracion del articulo {K5, P2, K5, P2} divide la longitud
     temporal entre 4: con T=6 la dejaria en 1 y la BiLSTM posterior quedaria
     sin secuencia que recorrer. Se conserva {K5, P2, K5}, que lleva 6 -> 3 y
     mantiene vivo el modelado recurrente. Configurable en CONF_1DCNN.

 (c) L = [2, 6, 10]. L es el numero de frames vecinos muestreados y no puede
     superar T=6. Se recorta automaticamente a [2, 6, 6]. La progresion
     creciente del articulo (campo temporal pequeno en las etapas tempranas y
     grande en las profundas), que es lo que la Tabla III identifica como la
     clave, se conserva.

 (d) CABEZA. En vez de un clasificador por frame + CTC, se agrega la secuencia
     con atencion temporal y se clasifica una sola vez.

 (e) VOLTEO HORIZONTAL. El articulo lo usa al 50%; aqui se desactiva (ver
     datos_comun.py, seccion 4): en LSC puede alterar el significado.

 (f) DOS FLUJOS. El articulo usa un solo flujo RGB. LSC70 ofrece cuerpo y manos
     ya recortadas, asi que en modalidad 'dual' se instancia una columna
     CorrNet+ completa por flujo y se concatenan sus descriptores por frame
     antes del 1D CNN. Con --modalidad AN se obtiene el montaje de un solo flujo
     identico al del articulo.

RECETA DE ENTRENAMIENTO
--------------------------------------------------------------------------------
Se siguen los valores del articulo (seccion IV-A2) salvo el optimizador, que es
el elegido para todo este conjunto de experimentos:
  * 80 epocas, learning rate dividido entre 5 al 50% y al 75% del recorrido
    (el articulo: /5 en las epocas 40 y 60 de 80)   -> planificador 'escalonado'
  * weight decay 1e-4 (valor del articulo, no el 0.05 por defecto del resto)
  * AdamW en vez de Adam, por coherencia con los demas modelos
  * lr 1e-3 para los modulos nuevos y 1e-4 para la ResNet preentrenada

USO
--------------------------------------------------------------------------------
    python 04_corrnet_plus.py
    python 04_corrnet_plus.py --modalidad AN     # montaje de un solo flujo
    python 04_corrnet_plus.py --rapido
================================================================================
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

try:                           # ejecutandose como script .py
    _RAIZ = Path(__file__).resolve().parent
except NameError:              # en un cuaderno no existe __file__
    _RAIZ = Path.cwd()
sys.path.insert(0, str(_RAIZ))

import torch
import torch.nn as nn
import torch.nn.functional as F

from datos_comun import (
    AtencionTemporal,
    ConfigEntrenamiento,
    T_FRAMES,
    aplicar_argumentos,
    ejecutar_validacion_cruzada,
    fijar_semillas,
    indexar_dataset,
    leer_argumentos,
    parser_comun,
    resumen_dataset,
)


# ==============================================================================
# CONFIGURACION (valores de la mejor configuracion del articulo)
# ==============================================================================

ARQUITECTURA_CNN = "resnet18"     # seccion IV-A2
PREENTRENADO = True               # pesos de ImageNet

L_POR_ETAPA = (2, 6, 10)          # Tabla III: L = [2, 6, 10] -> optimo
FACTOR_REDUCCION = 16             # r = 16 (seccion III-C)
NS_IDENTIFICACION = 3             # Tabla V: Ns = 3
NT_IDENTIFICACION = 4             # Tabla V: Nt = 4  -> 12 ramas
KT_IDENTIFICACION = 3             # Kt x Ks x Ks = 3 x 3 x 3
KS_IDENTIFICACION = 3
MT_ATENCION = 3                   # Tabla VI: Mt = 3
PT_ATENCION = 3                   # nucleo temporal base Pt = 3

CONF_1DCNN = ("K5", "P2", "K5")   # el articulo usa {K5,P2,K5,P2}; ver adaptacion (b)
DIM_BILSTM = 1024                 # seccion IV-A2: BiLSTM de 2 capas, oculto 1024
CAPAS_BILSTM = 2

CONFIG = ConfigEntrenamiento(
    nombre="corrnet_plus",
    modalidad="dual",
    tam_cuerpo=480,
    tam_manos=120,
    epocas=80,                    # seccion IV-A2
    tam_lote=8,
    lr=1e-3,                      # seccion IV-A2 (modulos nuevos)
    lr_backbone=1e-4,             # ResNet preentrenada
    weight_decay=1e-4,            # seccion IV-A2
    label_smoothing=0.1,
    dropout=0.3,
    recorte_gradiente=5.0,
    planificador="escalonado",    # /5 al 50% y al 75%
    hitos_escalonado=(0.5, 0.75),
    factor_escalonado=0.2,        # dividir entre 5
    epocas_calentamiento=2,
    paciencia=15,
    metrica_vigilada="recall_macro",
    n_pliegues=5,
)


# ==============================================================================
# MODULO DE CORRELACION  (Fig. 4, Ecuaciones 2-8)
# ==============================================================================

class ModuloCorrelacion(nn.Module):
    """Correlaciona el descriptor condensado de cada frame con sus L vecinos."""

    def __init__(self, canales: int, l_vecinos: int):
        super().__init__()
        self.c = canales
        self.l = l_vecinos

        # --- Ec. (4): agregacion por atencion ---
        # Consulta aprendida q en R^{1 x C x 1 x 1}, 1 cabeza, MLP con factor 1.
        self.consulta = nn.Parameter(torch.randn(1, 1, canales) * 0.02)
        self.atencion = nn.MultiheadAttention(canales, num_heads=1, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(canales, canales), nn.GELU(),
                                 nn.Linear(canales, canales))

        # --- Ec. (5): coeficientes de fusion, inicializados a 1/3 ---
        self.gamma = nn.Parameter(torch.full((3,), 1.0 / 3.0))
        # --- Ec. (8): importancia de cada frame vecino, inicializada a 1/L ---
        self.beta = nn.Parameter(torch.full((l_vecinos,), 1.0 / l_vecinos))

        # Desplazamientos temporales: los L vecinos mas cercanos, excluyendo t.
        self.register_buffer("desplazamientos",
                             self._desplazamientos(l_vecinos), persistent=False)

    @staticmethod
    def _desplazamientos(l: int) -> torch.Tensor:
        """L = 2 -> [-1, 1];  L = 4 -> [-2,-1,1,2];  L = 6 -> [-3,-2,-1,1,2,3]."""
        d: List[int] = []
        paso = 1
        while len(d) < l:
            d.append(-paso)
            if len(d) < l:
                d.append(paso)
            paso += 1
        return torch.tensor(sorted(d), dtype=torch.long)

    def _condensar(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,T,C,H,W] -> x_p: [B,T,C]   (Ecuaciones 2, 3, 4 y 5)."""
        b, t, c, h, w = x.shape
        plano = x.flatten(0, 1)                               # [B*T, C, H, W]

        x_avg = F.adaptive_avg_pool2d(plano, 1).flatten(1)    # Ec. (2)
        x_max = F.adaptive_max_pool2d(plano, 1).flatten(1)    # Ec. (3)

        secuencia = plano.flatten(2).transpose(1, 2)          # [B*T, H*W, C]
        q = self.consulta.expand(secuencia.size(0), -1, -1)   # [B*T, 1, C]
        contexto, _ = self.atencion(q, secuencia, secuencia, need_weights=False)
        x_att = self.mlp(contexto.squeeze(1))                 # Ec. (4)

        x_p = (x_avg * self.gamma[0] + x_max * self.gamma[1]
               + x_att * self.gamma[2])                       # Ec. (5)
        return x_p.unflatten(0, (b, t))                       # [B, T, C]

    def _vecinos(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,T,C,H,W] -> x_L: [B,T,C,L,H,W]  (indices recortados al borde)."""
        t = x.size(1)
        idx = (torch.arange(t, device=x.device).unsqueeze(1)
               + self.desplazamientos.to(x.device).unsqueeze(0)).clamp(0, t - 1)
        x_l = x[:, idx]                                       # [B, T, L, C, H, W]
        return x_l.permute(0, 1, 3, 2, 4, 5).contiguous()     # [B, T, C, L, H, W]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,T,C,H,W]  ->  E: [B,T,C,1,1]   (Ecuaciones 6, 7 y 8)."""
        x_p = self._condensar(x)                              # [B, T, C]
        x_l = self._vecinos(x)                                # [B, T, C, L, H, W]

        # Ec. (6): correlacion = suma sobre el eje de canales.
        a_l = (x_p[:, :, :, None, None, None] * x_l).sum(dim=2)   # [B, T, L, H, W]
        # Ec. (7): positivo = informativo, negativo = redundante.
        a_l = torch.sigmoid(a_l) - 0.5

        # Ec. (8): se devuelve la correlacion a los frames vecinos y se agrega.
        beta = self.beta.view(1, 1, 1, self.l, 1, 1)
        e = (a_l.unsqueeze(2) * x_l * beta).sum(dim=(3, 4, 5))     # [B, T, C]
        return e[:, :, :, None, None]                              # [B, T, C, 1, 1]


# ==============================================================================
# MODULO DE IDENTIFICACION  (Fig. 5, Ecuaciones 9-10)
# ==============================================================================

class ModuloIdentificacion(nn.Module):
    """Mapas de atencion espacial multiescala por ramas de dilatacion creciente."""

    def __init__(self, canales: int, r: int = FACTOR_REDUCCION,
                 ns: int = NS_IDENTIFICACION, nt: int = NT_IDENTIFICACION,
                 kt: int = KT_IDENTIFICACION, ks: int = KS_IDENTIFICACION):
        super().__init__()
        c_red = max(1, canales // r)
        self.ns, self.nt = ns, nt

        self.reduccion = nn.Conv3d(canales, c_red, kernel_size=1, bias=False)

        # Ns x Nt ramas: dilatacion espacial i en (1..Ns), temporal j en (1..Nt).
        self.ramas = nn.ModuleList()
        for i in range(1, ns + 1):
            for j in range(1, nt + 1):
                self.ramas.append(nn.Conv3d(
                    c_red, c_red, kernel_size=(kt, ks, ks),
                    padding=(j * (kt - 1) // 2, i * (ks - 1) // 2, i * (ks - 1) // 2),
                    dilation=(j, i, i),
                    groups=c_red,              # convolucion por grupos (Fig. 5)
                    bias=False))
        # sigma: importancia de cada rama (Ec. 9).
        self.sigma = nn.Parameter(torch.ones(len(self.ramas)) / len(self.ramas))

        self.expansion = nn.Conv3d(c_red, canales, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,T,C,H,W]  ->  M: [B,T,C,H,W]."""
        z = x.permute(0, 2, 1, 3, 4)                 # [B, C, T, H, W] para Conv3d
        z_r = self.reduccion(z)

        z_m = 0.0
        for peso, rama in zip(self.sigma, self.ramas):
            z_m = z_m + peso * rama(z_r)             # Ec. (9)

        m = torch.sigmoid(self.expansion(z_m)) - 0.5  # Ec. (10)
        return m.permute(0, 2, 1, 3, 4)               # [B, T, C, H, W]


# ==============================================================================
# MODULO DE ATENCION TEMPORAL  (Fig. 6, Ecuaciones 12-14)
# ==============================================================================

class ModuloAtencionTemporal(nn.Module):
    """Pondera la contribucion de cada frame del video."""

    def __init__(self, canales: int, r: int = FACTOR_REDUCCION,
                 mt: int = MT_ATENCION, pt: int = PT_ATENCION):
        super().__init__()
        c_red = max(1, canales // r)
        self.reduccion = nn.Conv1d(canales, c_red, kernel_size=1, bias=False)
        self.ramas = nn.ModuleList([
            nn.Conv1d(c_red, c_red, kernel_size=pt,
                      padding=i * (pt - 1) // 2, dilation=i,
                      groups=c_red, bias=False)
            for i in range(1, mt + 1)
        ])
        self.delta = nn.Parameter(torch.ones(mt) / mt)        # Ec. (12)
        self.expansion = nn.Conv1d(c_red, canales, kernel_size=1, bias=True)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """y: [B,T,C,H,W]  ->  U: [B,T,C,1,1]."""
        z = y.mean(dim=(3, 4))                       # pooling espacial -> [B, T, C]
        z = z.transpose(1, 2)                        # [B, C, T]
        z_r = self.reduccion(z)

        z_m = 0.0
        for peso, rama in zip(self.delta, self.ramas):
            z_m = z_m + peso * rama(z_r)             # Ec. (12)

        u = torch.sigmoid(self.expansion(z_m)) - 0.5  # Ec. (13)
        return u.transpose(1, 2)[:, :, :, None, None]  # [B, T, C, 1, 1]


# ==============================================================================
# BLOQUE ST-CORRELATION COMPLETO  (Fig. 2, Ecuaciones 11 y 14)
# ==============================================================================

class BloqueSTCorrelacion(nn.Module):
    """Correlacion e identificacion en paralelo, seguidas de atencion temporal.

        y = x + alpha * (E * M)      Ec. (11)   alpha  inicializado a 0
        z = y + lambda * (y * U)     Ec. (14)   lambda inicializado a 0

    Inicializar alpha y lambda a cero hace que el bloque sea la IDENTIDAD al
    comenzar el entrenamiento. El articulo lo senala explicitamente: "alpha is
    initialized as zero to keep the original spatial features and makes the model
    keep original behaviors". Es ademas una forma de regularizacion: la red
    arranca siendo exactamente la ResNet preentrenada y solo incorpora la
    correlacion si resulta util.
    """

    def __init__(self, canales: int, l_vecinos: int):
        super().__init__()
        self.correlacion = ModuloCorrelacion(canales, l_vecinos)
        self.identificacion = ModuloIdentificacion(canales)
        self.atencion_temporal = ModuloAtencionTemporal(canales)
        self.alfa = nn.Parameter(torch.zeros(1))
        self.lamda = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.correlacion(x)                      # [B,T,C,1,1]
        m = self.identificacion(x)                   # [B,T,C,H,W]
        y = x + self.alfa * (e * m)                  # Ec. (11)
        u = self.atencion_temporal(y)                # [B,T,C,1,1]
        return y + self.lamda * (y * u)              # Ec. (14)


# ==============================================================================
# COLUMNA VISUAL: ResNet-18 + ST-Correlation tras las etapas 2, 3 y 4
# ==============================================================================

class ColumnaCorrNetPlus(nn.Module):
    """Extractor espacial del articulo. Tabla II: insertar los modulos tras las
    etapas 2, 3 Y 4 a la vez es lo que da el optimo 18.0/18.2; cualquier
    subconjunto rinde peor."""

    def __init__(self, arquitectura: str = ARQUITECTURA_CNN,
                 preentrenado: bool = PREENTRENADO,
                 l_por_etapa: Sequence[int] = L_POR_ETAPA,
                 t_frames: int = T_FRAMES):
        super().__init__()
        from torchvision import models as tvm

        catalogo = {
            # arquitectura: (constructor, pesos, dim_salida, canales de las etapas 2/3/4)
            "resnet18": (tvm.resnet18, tvm.ResNet18_Weights.IMAGENET1K_V1, 512,
                         (128, 256, 512)),
            "resnet34": (tvm.resnet34, tvm.ResNet34_Weights.IMAGENET1K_V1, 512,
                         (128, 256, 512)),
            "resnet50": (tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V2, 2048,
                         (512, 1024, 2048)),
        }
        if arquitectura not in catalogo:
            raise ValueError(f"Arquitectura no soportada por CorrNet+: {arquitectura}")
        ctor, pesos, dim, canales = catalogo[arquitectura]
        red = ctor(weights=pesos if preentrenado else None)

        self.vastago = nn.Sequential(red.conv1, red.bn1, red.relu, red.maxpool)
        self.etapa1, self.etapa2 = red.layer1, red.layer2
        self.etapa3, self.etapa4 = red.layer3, red.layer4
        self.dim_salida = dim

        # Adaptacion (c): L no puede superar el numero de frames disponibles.
        self.l_efectivo = [min(l, t_frames) for l in l_por_etapa]
        self.st2 = BloqueSTCorrelacion(canales[0], self.l_efectivo[0])
        self.st3 = BloqueSTCorrelacion(canales[1], self.l_efectivo[1])
        self.st4 = BloqueSTCorrelacion(canales[2], self.l_efectivo[2])

    def parametros_preentrenados(self) -> Iterable[nn.Parameter]:
        """Solo los pesos heredados de ImageNet (no los modulos nuevos)."""
        for m in (self.vastago, self.etapa1, self.etapa2, self.etapa3, self.etapa4):
            yield from m.parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,T,3,H,W] -> [B,T,512]."""
        b, t = x.shape[:2]
        z = x.flatten(0, 1)
        z = self.vastago(z)
        z = self.etapa1(z)

        z = self.etapa2(z)
        z = self.st2(z.unflatten(0, (b, t))).flatten(0, 1)

        z = self.etapa3(z)
        z = self.st3(z.unflatten(0, (b, t))).flatten(0, 1)

        z = self.etapa4(z)
        z = self.st4(z.unflatten(0, (b, t))).flatten(0, 1)

        z = torch.flatten(F.adaptive_avg_pool2d(z, 1), 1)
        return z.unflatten(0, (b, t))                 # [B, T, 512]


# ==============================================================================
# 1D CNN TEMPORAL  (seccion IV-A2: secuencia de capas {K5, P2, K5, P2})
# ==============================================================================

class CNN1DTemporal(nn.Module):
    """K(theta) = conv 1D de nucleo theta;  P(theta) = max-pooling de nucleo theta."""

    def __init__(self, dim_entrada: int, dim_salida: int,
                 conf: Sequence[str] = CONF_1DCNN, dropout: float = 0.1):
        super().__init__()
        capas: List[nn.Module] = []
        c = dim_entrada
        for simbolo in conf:
            tipo, theta = simbolo[0], int(simbolo[1:])
            if tipo == "K":
                capas += [
                    nn.Conv1d(c, dim_salida, kernel_size=theta, padding=theta // 2),
                    nn.BatchNorm1d(dim_salida),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ]
                c = dim_salida
            elif tipo == "P":
                capas.append(nn.MaxPool1d(kernel_size=theta, ceil_mode=True))
            else:
                raise ValueError(f"Simbolo no reconocido en CONF_1DCNN: {simbolo}")
        self.red = nn.Sequential(*capas)
        self.dim_salida = c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D] -> [B, T', D']."""
        return self.red(x.transpose(1, 2)).transpose(1, 2)


# ==============================================================================
# MODELO COMPLETO
# ==============================================================================

class CorrNetPlus(nn.Module):
    """Modelo base del articulo con cabeza de clasificacion aislada."""

    def __init__(self, n_clases: int, cfg: ConfigEntrenamiento,
                 dim_bilstm: int = DIM_BILSTM, capas_bilstm: int = CAPAS_BILSTM):
        super().__init__()
        self.cfg = cfg
        self.columna_cuerpo = ColumnaCorrNetPlus() if cfg.usa_cuerpo() else None
        self.columna_manos = ColumnaCorrNetPlus() if cfg.usa_manos() else None

        dim_visual = sum(c.dim_salida for c in
                         (self.columna_cuerpo, self.columna_manos) if c is not None)

        # 1D CNN: modelado temporal de corto alcance.
        self.cnn1d = CNN1DTemporal(dim_visual, dim_bilstm, CONF_1DCNN,
                                   dropout=cfg.dropout * 0.33)

        # BiLSTM: modelado temporal de largo alcance (2 capas, oculto 1024).
        self.bilstm = nn.LSTM(
            input_size=self.cnn1d.dim_salida,
            hidden_size=dim_bilstm,
            num_layers=capas_bilstm,
            batch_first=True,
            bidirectional=True,
            dropout=cfg.dropout if capas_bilstm > 1 else 0.0,
        )

        # Adaptacion (d): agregacion temporal + una sola clasificacion.
        self.agregacion = AtencionTemporal(dim_bilstm * 2, dropout=0.1)
        self.clasificador = nn.Sequential(
            nn.LayerNorm(dim_bilstm * 2),
            nn.Dropout(cfg.dropout),
            nn.Linear(dim_bilstm * 2, n_clases),
        )

    def parametros_backbone(self) -> List[nn.Parameter]:
        """Pesos de ImageNet: reciben cfg.lr_backbone. Los bloques
        ST-Correlation, el 1D CNN y la BiLSTM aprenden desde cero con cfg.lr."""
        params: List[nn.Parameter] = []
        for col in (self.columna_cuerpo, self.columna_manos):
            if col is not None:
                params.extend(col.parametros_preentrenados())
        return params

    def forward(self, lote: Dict[str, torch.Tensor]) -> torch.Tensor:
        rasgos = []
        if self.columna_cuerpo is not None:
            rasgos.append(self.columna_cuerpo(lote["cuerpo"]))
        if self.columna_manos is not None:
            rasgos.append(self.columna_manos(lote["manos"]))
        x = torch.cat(rasgos, dim=-1)        # [B, T, D]

        x = self.cnn1d(x)                    # [B, T', 1024]
        x, _ = self.bilstm(x)                # [B, T', 2048]
        return self.clasificador(self.agregacion(x))


def construir_modelo(n_clases: int, cfg: ConfigEntrenamiento) -> nn.Module:
    return CorrNetPlus(n_clases, cfg)


# ==============================================================================
# EJECUCION
# ==============================================================================

def main() -> None:
    ap = parser_comun("Modelo 4: CorrNet+ (Hu et al. 2024) sobre LSC70")
    cfg = aplicar_argumentos(CONFIG, leer_argumentos(ap))

    fijar_semillas(cfg.semilla)
    df, clases = indexar_dataset()
    resumen_dataset(df, clases)

    l_ef = [min(l, T_FRAMES) for l in L_POR_ETAPA]
    print(f"[CorrNet+] L del articulo = {list(L_POR_ETAPA)} -> efectivo con "
          f"T={T_FRAMES}: {l_ef}")
    print(f"[CorrNet+] identificacion: Nt={NT_IDENTIFICACION} x Ns={NS_IDENTIFICACION} "
          f"= {NT_IDENTIFICACION * NS_IDENTIFICACION} ramas, r={FACTOR_REDUCCION}")
    print(f"[CorrNet+] atencion temporal: Mt={MT_ATENCION}, Pt={PT_ATENCION}")
    print(f"[CorrNet+] 1D CNN = {list(CONF_1DCNN)}, BiLSTM {CAPAS_BILSTM}x{DIM_BILSTM}")

    ejecutar_validacion_cruzada(cfg, construir_modelo, df, clases)


if __name__ == "__main__":
    main()
