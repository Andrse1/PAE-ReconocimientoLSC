# -*- coding: utf-8 -*-
"""
================================================================================
 MODELO 6 - VISION MAMBA (VMamba) - Modelo de Espacio de Estados Selectivo
================================================================================
Siguiendo el articulo:

    Yayla, R.; Ucgun, H.; Abbas, M.
    "Pose-Based Static Sign Language Recognition with Deep Learning for Turkish,
     Arabic, and American Sign Languages". Sensors 2026, 26, 524.
    Seccion 2.3 (Vision Mamba) y seccion 3.5 (hiperparametros).

Y la arquitectura original:

    Liu, Y. et al. "VMamba: Visual State Space Model", 2024.
    Gu, A.; Dao, T. "Mamba: Linear-Time Sequence Modeling with Selective State
    Spaces", 2023.

--------------------------------------------------------------------------------
QUE DICE EL ARTICULO
--------------------------------------------------------------------------------
* Es el MEJOR de los tres modelos comparados: accuracy 0.98 (ArSL), 0.93 (TSL),
  0.96 (ASL), con F1 0.98 / 0.96 / 0.96. Tablas 4 y resultados de la seccion 3.4.
* El nucleo es el bloque VSS (Visual State Space), que sustituye la autoatencion
  por un mecanismo de espacio de estados SELECTIVO. Seccion 2.3.
* Complejidad LINEAL con el numero de parches, frente a la cuadratica de ViT.
  Por eso, pese a ocupar mas memoria (334.5 MB), es el mas rapido en inferencia:
  14.8 ms/frame y 67.5 FPS, contra 25.1 ms y 39.8 FPS de Swin. Tabla 7.
* Variante Vision Mamba-Tiny con pesos de ImageNet. Seccion 2.4.1.
* Entrenamiento: 50 epocas, lote 32, optimizador Adam, learning rate 0.001,
  validacion cruzada de 5 pliegues. Seccion 3.5. El articulo precisa que con
  20-30 epocas aparece subajuste y a partir de 70 aparece sobreajuste.

--------------------------------------------------------------------------------
COMO FUNCIONA UN MODELO DE ESPACIO DE ESTADOS SELECTIVO
--------------------------------------------------------------------------------
Un SSM continuo h'(t) = A h(t) + B x(t), y(t) = C h(t), discretizado con paso
Delta, se convierte en una recurrencia lineal:

    A_barra = exp(Delta * A)
    B_barra = Delta * B
    h_i     = A_barra_i * h_{i-1} + B_barra_i * x_i
    y_i     = C_i * h_i  +  D * x_i

La clave de Mamba es que Delta, B y C son funcion de la ENTRADA (de ahi
"selectivo"): el modelo decide en cada posicion cuanta informacion propagar y
cuanta olvidar. Eso le da el poder de la atencion con coste lineal, porque la
recurrencia se resuelve con un escaneo asociativo en vez de una matriz L x L.

SS2D (escaneo en cruz, el aporte de VMamba)
--------------------------------------------------------------------------------
Una imagen no es una secuencia 1D. VMamba recorre el mapa de parches en CUATRO
direcciones y suma los resultados, de modo que cada parche recibe contexto de
todas las demas posiciones:

    K=1  filas de izquierda a derecha        K=3  filas de derecha a izquierda
    K=2  columnas de arriba a abajo          K=4  columnas de abajo a arriba

Bloque VSS:   x  ->  LayerNorm  ->  SS2D  ->  DropPath  ->  (+) residual

--------------------------------------------------------------------------------
IMPLEMENTACION AUTOCONTENIDA: POR QUE Y CON QUE CONSECUENCIAS
--------------------------------------------------------------------------------
La implementacion oficial de VMamba depende de un kernel CUDA compilado
(`selective_scan_cuda`, del paquete `mamba-ssm`), que exige compilar extensiones
de C++/CUDA y no esta instalado en este entorno. Este archivo implementa el
escaneo selectivo SOLO con PyTorch, de modo que funciona tal cual en la RTX
A5000 sin compilar nada. Dos consecuencias que conviene tener presentes:

 1. SIN PESOS PREENTRENADOS. El articulo parte de VMamba-Tiny preentrenado en
    ImageNet; no existe ese checkpoint en torchvision y la implementacion
    oficial no es compatible parametro a parametro con esta. Por tanto ESTE
    MODELO SE ENTRENA DESDE CERO, a diferencia de los otros cinco. Es su
    principal desventaja en esta comparacion y hay que decirlo al interpretar
    los resultados: no mide lo mismo que un Swin preentrenado. Si se dispone de
    un checkpoint compatible, la constante RUTA_PESOS permite cargarlo.

 2. ESCANEO FRAGMENTADO. La recurrencia se resuelve por bloques de M=64 pasos
    usando la identidad, valida dentro de cada fragmento,

        h_i = exp(s_i) * ( h_{-1} + sum_{j<=i} exp(-s_j) * b_j ),
        con s_i = cumsum_j<=i (Delta_j * A)   (siempre <= 0, porque A < 0)

    que se calcula con dos `cumsum` vectorizados en lugar de un bucle de L
    pasos. Verificado contra la recurrencia paso a paso: error relativo 6e-8
    (ver _test_rapido.py).

    Para que exp(-s_j) no desborde hay que acotar |s_i|, que crece como
    M * max|Delta * A|. Con Delta <= DELTA_MAXIMO = 0.1 (el mismo tope que usa
    la inicializacion estandar de Mamba) y A >= -d_estado = -8, se tiene
    |s| <= 64 * 0.8 = 51.2, y exp(51.2) ~ 1.7e22, holgadamente dentro del rango
    de float32 (3.4e38). Por eso el escaneo se hace en float32 aunque el resto
    de la red corra en bfloat16. SUBIR M POR ENCIMA DE ~128 DESBORDARIA; si se
    aumenta D_ESTADO hay que bajar TAM_FRAGMENTO en la misma proporcion.

 3. TAMANO REDUCIDO. Sin el kernel CUDA, el escaneo es el cuello de botella y su
    coste crece con el numero de parches. Se usa por defecto una variante
    "nano" (dims 64/128/256/512, profundidades 2/2/4/2, d_state=8) y entradas de
    128 px en lugar de la Tiny a 224 px del articulo. Las constantes DIMS,
    PROFUNDIDADES y d_state permiten escalarlo si se instala `mamba-ssm`.

--------------------------------------------------------------------------------
ARQUITECTURA IMPLEMENTADA
--------------------------------------------------------------------------------
    [B, T=6, 3, 128, 128]
         |
    PatchEmbed: Conv2d(3 -> 64, nucleo 4, paso 4) + LayerNorm   -> 32x32x64
         |
    Etapa 1: 2 bloques VSS            32x32x64
    PatchMerging  ->                  16x16x128
    Etapa 2: 2 bloques VSS
    PatchMerging  ->                   8x8x256
    Etapa 3: 4 bloques VSS
    PatchMerging  ->                   4x4x512
    Etapa 4: 2 bloques VSS
         |
    LayerNorm + pooling global  ->  [B, T, 512] por flujo
         |
    concatenacion si modalidad='dual'  ->  atencion temporal  ->  [B, D]
         |
    LayerNorm -> Dropout(0.3) -> Linear(D, 37)  ->  logits

REGULARIZACION
--------------------------------------------------------------------------------
AdamW con weight decay 0.05 + label smoothing 0.1 + dropout 0.3 + DropPath 0.1
creciente con la profundidad + aumento de datos + early stopping. Como el modelo
entrena desde cero, se usa un calentamiento mas largo (5 epocas) y el learning
rate 1e-3 del articulo, que aqui si aplica a TODA la red por no haber backbone
preentrenado que preservar.

USO
--------------------------------------------------------------------------------
    python 06_vision_mamba.py
    python 06_vision_mamba.py --modalidad ANH
    python 06_vision_mamba.py --rapido
================================================================================
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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
    DropPath,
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

DIMS = (64, 128, 256, 512)        # canales por etapa (variante "nano")
PROFUNDIDADES = (2, 2, 4, 2)      # bloques VSS por etapa
TAM_PARCHE = 4
D_ESTADO = 8                      # N: dimension del estado latente del SSM
RATIO_SSM = 1.0                   # d_inner = ratio * dim
D_CONV = 3                        # convolucion depthwise previa al escaneo
TAM_FRAGMENTO = 64                # M: pasos por fragmento del escaneo
DELTA_MAXIMO = 0.1                # tope de Delta (estabilidad numerica)
DELTA_MINIMO = 1e-4
RUTA_PESOS: Optional[str] = None  # checkpoint compatible, si se dispone de uno

CONFIG = ConfigEntrenamiento(
    nombre="vision_mamba",
    modalidad="dual",
    tam_cuerpo=224,
    tam_manos=120,                # resolucion casi nativa del recorte (120x120)
    epocas=50,                    # seccion 3.5 del articulo
    tam_lote=6,
    lr=1e-3,                      # seccion 3.5: Adam con lr 0.001
    lr_backbone=None,             # entrena desde cero: un unico learning rate
    weight_decay=0.05,
    label_smoothing=0.1,
    dropout=0.3,
    drop_path=0.1,
    recorte_gradiente=5.0,
    planificador="coseno",
    epocas_calentamiento=5,       # mas largo: no hay pesos preentrenados
    paciencia=12,
    metrica_vigilada="recall_macro",
    n_pliegues=5,
)


# ==============================================================================
# ESCANEO SELECTIVO (nucleo del SSM)
# ==============================================================================

def escaneo_selectivo(u: torch.Tensor, delta: torch.Tensor, a: torch.Tensor,
                      b: torch.Tensor, c: torch.Tensor, d: torch.Tensor,
                      tam_fragmento: int = TAM_FRAGMENTO) -> torch.Tensor:
    """Resuelve  h_i = exp(Delta_i A) h_{i-1} + Delta_i B_i u_i ,  y_i = C_i h_i + D u_i

    Formas
    ------
    u, delta : [B, K, D, L]      entrada y paso de discretizacion
    a        : [K, D, N]         matriz de estado (siempre negativa)
    b, c     : [B, K, N, L]      proyecciones dependientes de la entrada
    d        : [K, D]            conexion directa (salto)
    salida   : [B, K, D, L]

    La recurrencia se resuelve por fragmentos de `tam_fragmento` pasos. Dentro de
    cada fragmento, con s_i = cumsum(Delta A) (monotono decreciente y <= 0):

        h_i = exp(s_i) * ( h_carry + sum_{j<=i} exp(-s_j) * b_j )

    Son dos cumsum vectorizados, asi que el bucle de Python solo recorre
    L / tam_fragmento iteraciones en lugar de L. El factor exp(-s_j) esta acotado
    porque Delta se limita a DELTA_MAXIMO antes de llamar a esta funcion.
    """
    lote, k, dim, largo = u.shape
    n = a.shape[-1]

    # El escaneo siempre en float32: en bfloat16 los exponenciales pierden
    # demasiada precision y la recurrencia se degrada.
    u = u.float()
    delta = delta.float()
    a = a.float()
    b = b.float()
    c = c.float()

    salidas: List[torch.Tensor] = []
    h = u.new_zeros(lote, k, dim, n)

    for inicio in range(0, largo, tam_fragmento):
        fin = min(inicio + tam_fragmento, largo)

        du = delta[..., inicio:fin]                              # [B,K,D,m]
        uu = u[..., inicio:fin]                                  # [B,K,D,m]
        bb = b[..., inicio:fin].permute(0, 1, 3, 2).unsqueeze(2)  # [B,K,1,m,N]
        cc = c[..., inicio:fin].permute(0, 1, 3, 2).unsqueeze(2)  # [B,K,1,m,N]

        d_a = du.unsqueeze(-1) * a.unsqueeze(0).unsqueeze(3)     # [B,K,D,m,N]
        s = d_a.cumsum(dim=3)                                    # <= 0, decreciente
        b_j = (du * uu).unsqueeze(-1) * bb                       # [B,K,D,m,N]

        acumulado = (torch.exp(-s) * b_j).cumsum(dim=3)
        estados = torch.exp(s) * (h.unsqueeze(3) + acumulado)    # [B,K,D,m,N]

        salidas.append((estados * cc).sum(dim=-1))               # [B,K,D,m]
        h = estados[:, :, :, -1]                                 # acarreo

    y = torch.cat(salidas, dim=-1)
    return y + u * d.float().unsqueeze(0).unsqueeze(-1)


# ==============================================================================
# SS2D: ESCANEO SELECTIVO EN CRUZ (4 DIRECCIONES)
# ==============================================================================

class SS2D(nn.Module):
    """Modulo de espacio de estados 2D de VMamba.

    Entrada y salida en formato [B, H, W, C].
    """

    def __init__(self, d_modelo: int, d_estado: int = D_ESTADO,
                 ratio_ssm: float = RATIO_SSM, d_conv: int = D_CONV,
                 rango_delta: Optional[int] = None):
        super().__init__()
        self.d_modelo = d_modelo
        self.d_estado = d_estado
        self.d_interno = int(ratio_ssm * d_modelo)
        self.rango_delta = rango_delta or max(1, math.ceil(d_modelo / 16))
        self.k = 4                                   # cuatro direcciones de barrido

        # Proyeccion de entrada: mitad para la rama SSM, mitad para la puerta.
        self.proy_entrada = nn.Linear(d_modelo, self.d_interno * 2, bias=False)

        # Convolucion depthwise: aporta el sesgo inductivo local que el SSM,
        # puramente secuencial, no tiene.
        self.conv = nn.Conv2d(self.d_interno, self.d_interno, kernel_size=d_conv,
                              padding=d_conv // 2, groups=self.d_interno, bias=True)
        self.activacion = nn.SiLU()

        # Proyecciones dependientes de la entrada: de x salen (delta, B, C).
        self.peso_proy_x = nn.Parameter(torch.empty(
            self.k, self.rango_delta + 2 * d_estado, self.d_interno))
        nn.init.normal_(self.peso_proy_x, std=self.d_interno ** -0.5)

        self.peso_proy_delta = nn.Parameter(torch.empty(
            self.k, self.d_interno, self.rango_delta))
        self.sesgo_proy_delta = nn.Parameter(torch.empty(self.k, self.d_interno))
        self._inicializar_delta()

        # A en forma logaritmica para garantizar A = -exp(log_a) < 0 (S4D-real).
        a = torch.arange(1, d_estado + 1, dtype=torch.float32)
        a = a.repeat(self.k * self.d_interno, 1)          # [K*D, N]
        self.log_a = nn.Parameter(torch.log(a))
        self.d_salto = nn.Parameter(torch.ones(self.k * self.d_interno))

        self.norma_salida = nn.LayerNorm(self.d_interno)
        self.proy_salida = nn.Linear(self.d_interno, d_modelo, bias=False)

    def _inicializar_delta(self, delta_min: float = 1e-3, delta_max: float = 1e-1,
                           escala: float = 1.0) -> None:
        """Inicializacion estandar de Mamba: el sesgo se elige para que
        softplus(sesgo) quede repartido logaritmicamente en [delta_min, delta_max]."""
        std = self.rango_delta ** -0.5 * escala
        nn.init.uniform_(self.peso_proy_delta, -std, std)
        delta = torch.exp(
            torch.rand(self.k, self.d_interno)
            * (math.log(delta_max) - math.log(delta_min)) + math.log(delta_min)
        ).clamp(min=1e-4)
        # softplus inversa
        with torch.no_grad():
            self.sesgo_proy_delta.copy_(delta + torch.log(-torch.expm1(-delta)))

    @staticmethod
    def _cuatro_barridos(x: torch.Tensor) -> torch.Tensor:
        """[B, D, H, W] -> [B, 4, D, L] con los cuatro recorridos de la imagen."""
        b, d, h, w = x.shape
        filas = x.flatten(2)                                   # izq -> der
        columnas = x.transpose(2, 3).flatten(2)                # arriba -> abajo
        directo = torch.stack([filas, columnas], dim=1)        # [B, 2, D, L]
        inverso = torch.flip(directo, dims=[-1])               # los dos sentidos opuestos
        return torch.cat([directo, inverso], dim=1)            # [B, 4, D, L]

    def _combinar_barridos(self, y: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """[B, 4, D, L] -> [B, D, L] deshaciendo cada recorrido y sumando."""
        inverso = torch.flip(y[:, 2:4], dims=[-1])             # [B, 2, D, L]
        fila_dir, col_dir = y[:, 0], y[:, 1]
        fila_inv, col_inv = inverso[:, 0], inverso[:, 1]
        # Las dos ramas "por columnas" se devuelven al orden por filas.
        col_dir = col_dir.unflatten(-1, (w, h)).transpose(-2, -1).flatten(-2)
        col_inv = col_inv.unflatten(-1, (w, h)).transpose(-2, -1).flatten(-2)
        return fila_dir + fila_inv + col_dir + col_inv

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # [B, H, W, C]
        b, h, w, _ = x.shape
        xz = self.proy_entrada(x)
        x_ssm, puerta = xz.chunk(2, dim=-1)

        x_ssm = x_ssm.permute(0, 3, 1, 2)                      # [B, D, H, W]
        x_ssm = self.activacion(self.conv(x_ssm))

        xs = self._cuatro_barridos(x_ssm)                      # [B, K, D, L]
        largo = xs.shape[-1]

        proyectado = torch.einsum("bkdl,kcd->bkcl", xs, self.peso_proy_x)
        delta, bb, cc = torch.split(
            proyectado, [self.rango_delta, self.d_estado, self.d_estado], dim=2)
        delta = torch.einsum("bkrl,kdr->bkdl", delta, self.peso_proy_delta)
        delta = F.softplus(delta + self.sesgo_proy_delta[None, :, :, None])
        # Tope necesario para que el escaneo fragmentado no desborde (ver docstring).
        delta = delta.clamp(min=DELTA_MINIMO, max=DELTA_MAXIMO)

        a = -torch.exp(self.log_a).view(self.k, self.d_interno, self.d_estado)
        d_salto = self.d_salto.view(self.k, self.d_interno)

        y = escaneo_selectivo(xs, delta, a, bb, cc, d_salto)   # [B, K, D, L]
        y = self._combinar_barridos(y, h, w)                   # [B, D, L]

        y = y.transpose(1, 2).unflatten(1, (h, w))             # [B, H, W, D]
        y = self.norma_salida(y.to(puerta.dtype)) * F.silu(puerta)
        return self.proy_salida(y)


# ==============================================================================
# BLOQUE VSS Y ETAPAS
# ==============================================================================

class BloqueVSS(nn.Module):
    """Bloque Visual State Space:  x + DropPath(SS2D(LayerNorm(x)))."""

    def __init__(self, dim: int, d_estado: int = D_ESTADO, drop_path: float = 0.0,
                 ratio_mlp: float = 0.0, dropout: float = 0.0):
        super().__init__()
        self.norma = nn.LayerNorm(dim)
        self.ss2d = SS2D(dim, d_estado)
        self.drop_path = DropPath(drop_path)

        self.mlp = None
        if ratio_mlp and ratio_mlp > 0:
            oculto = int(dim * ratio_mlp)
            self.norma_mlp = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, oculto), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(oculto, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # [B, H, W, C]
        x = x + self.drop_path(self.ss2d(self.norma(x)))
        if self.mlp is not None:
            x = x + self.drop_path(self.mlp(self.norma_mlp(x)))
        return x


class FusionParches(nn.Module):
    """PatchMerging de VMamba: agrupa 2x2 parches vecinos y duplica los canales.

    Es el mecanismo que construye la jerarquia multiescala (resolucion /2,
    canales x2 en cada etapa).
    """

    def __init__(self, dim: int, dim_salida: int):
        super().__init__()
        self.norma = nn.LayerNorm(4 * dim)
        self.reduccion = nn.Linear(4 * dim, dim_salida, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # [B, H, W, C]
        b, h, w, c = x.shape
        if h % 2 or w % 2:                                     # relleno si es impar
            x = F.pad(x.permute(0, 3, 1, 2), (0, w % 2, 0, h % 2)).permute(0, 2, 3, 1)
            h, w = x.shape[1], x.shape[2]
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2],
                       x[:, 0::2, 1::2], x[:, 1::2, 1::2]], dim=-1)
        return self.reduccion(self.norma(x))


class IncrustacionParches(nn.Module):
    """Conv2d de nucleo y paso `tam_parche` + LayerNorm -> [B, H', W', C]."""

    def __init__(self, dim: int, tam_parche: int = TAM_PARCHE, canales: int = 3):
        super().__init__()
        self.proyeccion = nn.Conv2d(canales, dim, kernel_size=tam_parche,
                                    stride=tam_parche)
        self.norma = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # [B, 3, H, W]
        return self.norma(self.proyeccion(x).permute(0, 2, 3, 1))


class VMamba(nn.Module):
    """Columna visual completa de VMamba: [B, 3, H, W] -> [B, dim_final]."""

    def __init__(self, dims: Sequence[int] = DIMS,
                 profundidades: Sequence[int] = PROFUNDIDADES,
                 d_estado: int = D_ESTADO, tam_parche: int = TAM_PARCHE,
                 drop_path: float = 0.1):
        super().__init__()
        self.incrustacion = IncrustacionParches(dims[0], tam_parche)

        total = sum(profundidades)
        # Profundidad estocastica creciente: los bloques finales se descartan mas.
        tasas = [drop_path * i / max(1, total - 1) for i in range(total)]

        self.etapas = nn.ModuleList()
        self.fusiones = nn.ModuleList()
        idx = 0
        for e, (dim, prof) in enumerate(zip(dims, profundidades)):
            bloques = [BloqueVSS(dim, d_estado, tasas[idx + i]) for i in range(prof)]
            idx += prof
            self.etapas.append(nn.Sequential(*bloques))
            self.fusiones.append(FusionParches(dim, dims[e + 1])
                                 if e < len(dims) - 1 else nn.Identity())

        self.norma_final = nn.LayerNorm(dims[-1])
        self.dim_salida = dims[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.incrustacion(x)                               # [B, H', W', C]
        for etapa, fusion in zip(self.etapas, self.fusiones):
            z = etapa(z)
            z = fusion(z)
        z = self.norma_final(z)
        return z.mean(dim=(1, 2))                              # pooling global


class ColumnaVMambaTemporal(nn.Module):
    """Aplica VMamba a cada frame: [B,T,3,H,W] -> [B,T,D]."""

    def __init__(self, drop_path: float = 0.1):
        super().__init__()
        self.red = VMamba(DIMS, PROFUNDIDADES, D_ESTADO, TAM_PARCHE, drop_path)
        self.dim_salida = self.red.dim_salida

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        return self.red(x.flatten(0, 1)).unflatten(0, (b, t))


# ==============================================================================
# MODELO
# ==============================================================================

class VisionMambaSecuencias(nn.Module):
    """VMamba por frame + agregacion temporal por atencion + clasificador."""

    def __init__(self, n_clases: int, cfg: ConfigEntrenamiento):
        super().__init__()
        self.cfg = cfg
        self.columna_cuerpo = ColumnaVMambaTemporal(cfg.drop_path) \
            if cfg.usa_cuerpo() else None
        self.columna_manos = ColumnaVMambaTemporal(cfg.drop_path) \
            if cfg.usa_manos() else None

        dim = sum(c.dim_salida for c in
                  (self.columna_cuerpo, self.columna_manos) if c is not None)

        self.agregacion = AtencionTemporal(dim, dropout=0.1)
        self.clasificador = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(cfg.dropout),
            nn.Linear(dim, n_clases),
        )

        if RUTA_PESOS:
            self._cargar_pesos(RUTA_PESOS)

    def _cargar_pesos(self, ruta: str) -> None:
        estado = torch.load(ruta, map_location="cpu")
        estado = estado.get("state_dict", estado)
        for col in (self.columna_cuerpo, self.columna_manos):
            if col is not None:
                faltan, sobran = col.red.load_state_dict(estado, strict=False)
                print(f"[VMamba] pesos cargados de {ruta}: "
                      f"{len(faltan)} ausentes, {len(sobran)} no usados")

    def forward(self, lote: Dict[str, torch.Tensor]) -> torch.Tensor:
        rasgos = []
        if self.columna_cuerpo is not None:
            rasgos.append(self.columna_cuerpo(lote["cuerpo"]))
        if self.columna_manos is not None:
            rasgos.append(self.columna_manos(lote["manos"]))
        x = torch.cat(rasgos, dim=-1)
        return self.clasificador(self.agregacion(x))


def construir_modelo(n_clases: int, cfg: ConfigEntrenamiento) -> nn.Module:
    return VisionMambaSecuencias(n_clases, cfg)


# ==============================================================================
# EJECUCION
# ==============================================================================

def main() -> None:
    ap = parser_comun("Modelo 6: Vision Mamba (Sensors 2026, 26, 524) sobre LSC70")
    cfg = aplicar_argumentos(CONFIG, leer_argumentos(ap))

    fijar_semillas(cfg.semilla)
    df, clases = indexar_dataset()
    resumen_dataset(df, clases)

    parches = (cfg.tam_cuerpo // TAM_PARCHE) ** 2
    print(f"[VMamba] dims={DIMS}  profundidades={PROFUNDIDADES}  "
          f"d_estado={D_ESTADO}  4 direcciones de barrido")
    print(f"[VMamba] etapa 1: {parches} parches; escaneo en fragmentos de "
          f"{TAM_FRAGMENTO} -> {math.ceil(parches / TAM_FRAGMENTO)} iteraciones")
    print("[VMamba] AVISO: se entrena DESDE CERO (no hay checkpoint de ImageNet "
          "compatible). Los otros modelos parten de pesos preentrenados.")

    ejecutar_validacion_cruzada(cfg, construir_modelo, df, clases)


if __name__ == "__main__":
    main()
