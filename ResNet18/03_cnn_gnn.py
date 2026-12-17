# -*- coding: utf-8 -*-
"""
================================================================================
 MODELO 3 - CNN + RED NEURONAL POR GRAFOS (ST-GCN adaptativa)
================================================================================
El extractor convolucional es el mismo de los modelos 01 y 02, pero en lugar de
colapsar cada frame en un vector se CONSERVA su mapa espacial y se construye un
GRAFO ESPACIO-TEMPORAL sobre el que opera una red por grafos.

CONSTRUCCION DEL GRAFO
--------------------------------------------------------------------------------
De la ResNet-18 se toma el mapa de la etapa 4 ([B, T, 512, H', W']) y se reduce
a una rejilla comun de G x G = 4 x 4 celdas por frame y por flujo. Cada celda es
un NODO del grafo:

    N = T  x  (G x G)  x  n_flujos  =  6 x 16 x 2  =  192 nodos   (modo dual)
                                      6 x 16 x 1  =   96 nodos   (modo simple)

Las aristas se agrupan en tres subconjuntos, cada uno con su propia matriz de
pesos (particionado al estilo ST-GCN, Yan et al. 2018):

  A[0] ESPACIAL     vecindario de 8 celdas dentro del mismo frame y flujo,
                    mas lazos propios. Modela la estructura espacial de la postura.
  A[1] TEMPORAL     misma celda (misma posicion, mismo flujo) en t-1 y t+1.
                    Modela la trayectoria del cuerpo entre frames.
  A[2] INTER-FLUJO  misma celda del cuerpo y de la mano en el mismo instante.
                    Solo existe en modalidad 'dual'. Permite que la configuracion
                    fina de los dedos module la interpretacion de la postura
                    global, y viceversa.

ADYACENCIA ADAPTATIVA (2s-AGCN, Shi et al. 2019)
--------------------------------------------------------------------------------
En cada capa la adyacencia efectiva es la suma de tres terminos:

    A_efectiva[k] = A_fija[k]  +  B[k]  +  alpha_k * C[k](x)

  A_fija  normalizada simetricamente, D^-1/2 (A) D^-1/2, fija y no entrenable.
  B       matriz libre entrenable, inicializada a CERO, de modo que al empezar
          el modelo se comporta exactamente como el grafo fijo y solo despues
          descubre conexiones no locales (p. ej. mano derecha <-> cara).
  C(x)    adyacencia dependiente de los datos: similitud tipo gaussiana embebida
          softmax(theta(x) phi(x)^T / sqrt(E)); cambia para cada muestra.
          Su peso alpha_k tambien se inicializa a cero.

ARQUITECTURA COMPLETA
--------------------------------------------------------------------------------
    [B,T,3,H,W] -> ResNet-18 (por frame) -> mapas [B,T,512,H',W']
                -> pool a rejilla 4x4 -> nodos [B, N, 512]
                -> Linear 512->256 + LayerNorm
                -> 3 capas GCN adaptativas (256 -> 256 -> 384 -> 384)
                   cada una: conv de grafo multi-subconjunto + LayerNorm + GELU
                   + residual + DropPath
                -> lectura: media sobre nodos ++ maximo sobre nodos  [B, 768]
                -> Dropout(0.3) -> Linear(768, 37)  ->  logits

POR QUE ESTE DISENO
--------------------------------------------------------------------------------
* Una GNN sobre senas suele construirse con keypoints de MediaPipe/OpenPose,
  pero LSC70 solo contiene imagenes: no hay landmarks. Construir el grafo sobre
  las celdas del mapa convolucional es la alternativa estandar y evita anadir
  una dependencia de estimacion de pose (y su coste, que es justo lo que CorrNet+
  critica de STMC y C2SLR).
* El grafo deja explicita la estructura que LSTM/BiLSTM solo ven implicitamente:
  la relacion espacial entre regiones y su correspondencia entre frames.
* La adyacencia adaptativa es imprescindible aqui: la rejilla fija 4x4 no sabe
  donde esta la mano, asi que el modelo necesita poder conectar celdas distantes.

REGULARIZACION
--------------------------------------------------------------------------------
AdamW (wd=0.05) + label smoothing 0.1 + dropout 0.3 + DropPath 0.1 en las capas
de grafo + aumento de datos con coherencia temporal + recorte de gradiente +
early stopping. B y alpha inicializados a cero actuan ademas como regularizador
estructural: el modelo arranca en el grafo fisicamente plausible.

USO
--------------------------------------------------------------------------------
    python 03_cnn_gnn.py
    python 03_cnn_gnn.py --modalidad AN
    python 03_cnn_gnn.py --rapido
================================================================================
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

try:                           # ejecutandose como script .py
    _RAIZ = Path(__file__).resolve().parent
except NameError:              # en un cuaderno no existe __file__
    _RAIZ = Path.cwd()
sys.path.insert(0, str(_RAIZ))

import torch
import torch.nn as nn
import torch.nn.functional as F

from datos_comun import (
    ConfigEntrenamiento,
    DropPath,
    ExtractorDosFlujos,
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
# CONFIGURACION
# ==============================================================================

ARQUITECTURA_CNN = "resnet18"
PREENTRENADO = True
REJILLA = 4                      # G: la rejilla de nodos es G x G por frame y flujo
DIM_NODO = 256
DIMS_GCN = (256, 384, 384)       # dimensiones de salida de las 3 capas GCN
DIM_EMBEBIDO = 64                # E: dimension de theta/phi en la adyacencia C(x)

CONFIG = ConfigEntrenamiento(
    nombre="cnn_gnn",
    modalidad="dual",
    tam_cuerpo=480,
    tam_manos=120,
    epocas=60,
    tam_lote=16,
    lr=3e-4,
    lr_backbone=3e-5,
    weight_decay=0.05,
    label_smoothing=0.1,
    dropout=0.3,
    drop_path=0.1,
    recorte_gradiente=5.0,
    planificador="coseno",
    epocas_calentamiento=3,
    paciencia=12,
    metrica_vigilada="recall_macro",
    n_pliegues=5,
)


# ==============================================================================
# CONSTRUCCION DE LA ADYACENCIA
# ==============================================================================

def _indice_nodo(t: int, f: int, i: int, j: int, n_flujos: int, g: int) -> int:
    """Aplanado del nodo (frame t, flujo f, celda i,j) a un indice lineal."""
    return ((t * n_flujos + f) * g + i) * g + j


def construir_adyacencias(t_frames: int, g: int, n_flujos: int) -> torch.Tensor:
    """Devuelve el tensor [K, N, N] con los subconjuntos de aristas.

    K = 3 si hay dos flujos (espacial, temporal, inter-flujo), K = 2 si hay uno.
    """
    n = t_frames * n_flujos * g * g
    k = 3 if n_flujos > 1 else 2
    a = torch.zeros(k, n, n)

    for t in range(t_frames):
        for f in range(n_flujos):
            for i in range(g):
                for j in range(g):
                    u = _indice_nodo(t, f, i, j, n_flujos, g)

                    # --- A[0]: espacial (vecindario de 8) + lazo propio ---
                    a[0, u, u] = 1.0
                    for di in (-1, 0, 1):
                        for dj in (-1, 0, 1):
                            ii, jj = i + di, j + dj
                            if 0 <= ii < g and 0 <= jj < g and (di or dj):
                                a[0, u, _indice_nodo(t, f, ii, jj, n_flujos, g)] = 1.0

                    # --- A[1]: temporal (misma celda en t-1 y t+1) ---
                    for dt in (-1, 1):
                        tt = t + dt
                        if 0 <= tt < t_frames:
                            a[1, u, _indice_nodo(tt, f, i, j, n_flujos, g)] = 1.0

                    # --- A[2]: inter-flujo (cuerpo <-> manos en el mismo t) ---
                    if n_flujos > 1:
                        for ff in range(n_flujos):
                            if ff != f:
                                a[2, u, _indice_nodo(t, ff, i, j, n_flujos, g)] = 1.0
    return a


def normalizar_adyacencia(a: torch.Tensor) -> torch.Tensor:
    """Normalizacion simetrica D^-1/2 A D^-1/2 por subconjunto.

    Evita que los nodos con muchos vecinos (los del centro de la rejilla)
    dominen la agregacion frente a los de las esquinas.
    """
    salida = torch.zeros_like(a)
    for k in range(a.size(0)):
        grado = a[k].sum(dim=-1)
        inv = torch.where(grado > 0, grado.pow(-0.5), torch.zeros_like(grado))
        salida[k] = inv.unsqueeze(1) * a[k] * inv.unsqueeze(0)
    return salida


# ==============================================================================
# CAPA DE CONVOLUCION SOBRE GRAFOS
# ==============================================================================

class CapaGCNAdaptativa(nn.Module):
    """Convolucion de grafo multi-subconjunto con adyacencia adaptativa.

        y = GELU( LayerNorm( sum_k  (A_fija[k] + B[k] + alpha_k C_k(x)) x W_k ) )
            + residual(x)
    """

    def __init__(self, c_entrada: int, c_salida: int, a_fija: torch.Tensor,
                 dim_emb: int = DIM_EMBEBIDO, drop_path: float = 0.0,
                 dropout: float = 0.1):
        super().__init__()
        self.k = a_fija.size(0)
        self.register_buffer("a_fija", a_fija)              # [K, N, N], no entrenable

        n = a_fija.size(-1)
        # B: adyacencia libre aprendida. A cero -> el modelo arranca en el grafo fijo.
        self.b = nn.Parameter(torch.zeros(self.k, n, n))
        # alpha: peso de la adyacencia dependiente de los datos, tambien a cero.
        self.alpha = nn.Parameter(torch.zeros(self.k))

        self.theta = nn.ModuleList(nn.Linear(c_entrada, dim_emb) for _ in range(self.k))
        self.phi = nn.ModuleList(nn.Linear(c_entrada, dim_emb) for _ in range(self.k))
        self.w = nn.ModuleList(nn.Linear(c_entrada, c_salida) for _ in range(self.k))
        self.dim_emb = dim_emb

        self.norma = nn.LayerNorm(c_salida)
        self.activacion = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path)
        self.residual = nn.Identity() if c_entrada == c_salida else \
            nn.Linear(c_entrada, c_salida)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # [B, N, C]
        agregado = 0.0
        for k in range(self.k):
            th = self.theta[k](x)                                   # [B, N, E]
            ph = self.phi[k](x)                                     # [B, N, E]
            c_datos = torch.softmax(
                th @ ph.transpose(1, 2) / math.sqrt(self.dim_emb), dim=-1)

            a_ef = self.a_fija[k].unsqueeze(0) + self.b[k].unsqueeze(0) \
                + self.alpha[k] * c_datos                           # [B, N, N]
            agregado = agregado + self.w[k](a_ef @ x)

        y = self.dropout(self.activacion(self.norma(agregado)))
        return self.residual(x) + self.drop_path(y)


# ==============================================================================
# MODELO
# ==============================================================================

class CNN_GNN(nn.Module):
    """ResNet-18 por frame -> grafo espacio-temporal -> ST-GCN adaptativa."""

    def __init__(self, n_clases: int, cfg: ConfigEntrenamiento,
                 rejilla: int = REJILLA, dim_nodo: int = DIM_NODO,
                 dims_gcn: Tuple[int, ...] = DIMS_GCN):
        super().__init__()
        self.cfg = cfg
        self.g = rejilla
        self.extractor = ExtractorDosFlujos(cfg, ARQUITECTURA_CNN, PREENTRENADO,
                                            devolver_mapa=True)
        self.n_flujos = int(cfg.usa_cuerpo()) + int(cfg.usa_manos())

        # Proyeccion de cada celda del mapa convolucional a un vector de nodo.
        c_cnn = self.extractor.dim_canal
        self.proyeccion = nn.Sequential(
            nn.Linear(c_cnn, dim_nodo),
            nn.LayerNorm(dim_nodo),
            nn.GELU(),
            nn.Dropout(cfg.dropout * 0.5),
        )

        # Codificacion posicional aprendida: identifica a cada nodo por su
        # (frame, flujo, celda). Sin ella el grafo seria invariante a permutacion
        # y perderia la nocion de "arriba/abajo" y "antes/despues".
        n_nodos = T_FRAMES * self.n_flujos * rejilla * rejilla
        self.pos = nn.Parameter(torch.randn(1, n_nodos, dim_nodo) * 0.02)

        a = normalizar_adyacencia(
            construir_adyacencias(T_FRAMES, rejilla, self.n_flujos))

        dims = (dim_nodo,) + tuple(dims_gcn)
        profundidades = [cfg.drop_path * i / max(1, len(dims_gcn) - 1)
                         for i in range(len(dims_gcn))]
        self.capas = nn.ModuleList([
            CapaGCNAdaptativa(dims[i], dims[i + 1], a, DIM_EMBEBIDO,
                              drop_path=profundidades[i], dropout=0.1)
            for i in range(len(dims_gcn))
        ])

        dim_lectura = dims_gcn[-1] * 2          # media ++ maximo sobre nodos
        self.clasificador = nn.Sequential(
            nn.LayerNorm(dim_lectura),
            nn.Dropout(cfg.dropout),
            nn.Linear(dim_lectura, n_clases),
        )

    def _mapas_a_nodos(self, mapas: List[torch.Tensor]) -> torch.Tensor:
        """Convierte los mapas [B,T,C,H',W'] de cada flujo en nodos [B, N, C].

        El orden de aplanado coincide con el usado por _indice_nodo:
        (frame t, flujo f, celda i, celda j).
        """
        por_flujo = []
        for m in mapas:
            b, t, c, h, w = m.shape
            z = F.adaptive_avg_pool2d(m.flatten(0, 1), (self.g, self.g))
            z = z.unflatten(0, (b, t))                       # [B,T,C,G,G]
            z = z.flatten(3).transpose(2, 3)                 # [B,T,G*G,C]
            por_flujo.append(z)
        # apila flujos -> [B, T, n_flujos, G*G, C] -> aplana a [B, N, C]
        z = torch.stack(por_flujo, dim=2)
        return z.flatten(1, 3)

    def forward(self, lote: Dict[str, torch.Tensor]) -> torch.Tensor:
        mapas = self.extractor(lote)                 # lista de [B,T,C,H',W']
        x = self._mapas_a_nodos(mapas)               # [B, N, C_cnn]
        x = self.proyeccion(x) + self.pos            # [B, N, dim_nodo]

        for capa in self.capas:
            x = capa(x)

        lectura = torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=-1)
        return self.clasificador(lectura)


def construir_modelo(n_clases: int, cfg: ConfigEntrenamiento) -> nn.Module:
    return CNN_GNN(n_clases, cfg)


# ==============================================================================
# EJECUCION
# ==============================================================================

def main() -> None:
    ap = parser_comun("Modelo 3: CNN (ResNet-18) + GNN espacio-temporal sobre LSC70")
    cfg = aplicar_argumentos(CONFIG, leer_argumentos(ap))

    fijar_semillas(cfg.semilla)
    df, clases = indexar_dataset()
    resumen_dataset(df, clases)

    n_flujos = int(cfg.usa_cuerpo()) + int(cfg.usa_manos())
    print(f"[grafo] {T_FRAMES} frames x {n_flujos} flujo(s) x {REJILLA}x{REJILLA} celdas "
          f"= {T_FRAMES * n_flujos * REJILLA * REJILLA} nodos, "
          f"{3 if n_flujos > 1 else 2} subconjuntos de aristas")

    ejecutar_validacion_cruzada(cfg, construir_modelo, df, clases)


if __name__ == "__main__":
    main()
