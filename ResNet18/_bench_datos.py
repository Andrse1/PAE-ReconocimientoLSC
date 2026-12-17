# -*- coding: utf-8 -*-
"""Mide el rendimiento de la carga de datos (decodificacion + aumento), que es
el verdadero cuello de botella cuando el modelo es pequeno."""
from __future__ import annotations

import sys
import time
from pathlib import Path

try:                           # ejecutandose como script .py
    RAIZ = Path(__file__).resolve().parent
except NameError:              # en un cuaderno no existe __file__
    RAIZ = Path.cwd()
sys.path.insert(0, str(RAIZ))

import numpy as np
import torch
from PIL import Image

from datos_comun import (ConfigEntrenamiento, SecuenciasLSC70, construir_pliegues,
                         fijar_semillas, indexar_dataset, semilla_trabajador)
from torch.utils.data import DataLoader


def medir_decodificacion(df):
    print("=" * 72)
    print("1) Coste de decodificar un JPEG, con y sin draft()")
    print("=" * 72)
    for col, etiqueta, destino in [("frames_cuerpo", "LSC70AN  640x480", 224),
                                   ("frames_manos", "LSC70ANH 120x120", 112)]:
        rutas = [r for fila in df[col].head(40) for r in fila][:200]
        for usar_draft in (False, True):
            t0 = time.time()
            for r in rutas:
                with Image.open(r) as im:
                    if usar_draft:
                        im.draft("RGB", (destino, destino))
                    arr = np.asarray(im.convert("RGB"))
            ms = (time.time() - t0) / len(rutas) * 1000
            print(f"   {etiqueta}  draft={str(usar_draft):<5} "
                  f"{ms:6.2f} ms/img  -> {arr.shape}")
    print()


def medir_cargador(df, cfg, n_lotes=40):
    pliegues = construir_pliegues(df, cfg)
    p = pliegues[0]
    ds = SecuenciasLSC70(df.iloc[p["train"]], cfg, entrenamiento=True)

    # Una muestra suelta, en el proceso principal.
    t0 = time.time()
    for i in range(20):
        _ = ds[i]
    ms_muestra = (time.time() - t0) / 20 * 1000

    for workers in (0, 4, 8):
        car = DataLoader(ds, batch_size=cfg.tam_lote, shuffle=True,
                         num_workers=workers, pin_memory=True,
                         persistent_workers=workers > 0,
                         worker_init_fn=semilla_trabajador,
                         prefetch_factor=4 if workers else None)
        it = iter(car)
        for _ in range(3):              # calentamiento
            next(it)
        t0 = time.time()
        n = 0
        for _ in range(n_lotes):
            try:
                next(it)
                n += 1
            except StopIteration:
                break
        dt = time.time() - t0
        seq_s = n * cfg.tam_lote / dt
        epoca = len(ds) / seq_s / 60
        print(f"   workers={workers:2d}  {dt / n * 1000:6.1f} ms/lote  "
              f"{seq_s:6.1f} seq/s  -> {epoca:5.2f} min/epoca de datos")
        del it, car
    print(f"   (una muestra suelta sin paralelizar: {ms_muestra:.1f} ms)")


if __name__ == "__main__":
    fijar_semillas()
    df, clases = indexar_dataset(verbose=False)
    print(f"{len(df)} secuencias indexadas\n")
    medir_decodificacion(df)

    for modalidad in ("dual", "AN"):
        print("=" * 72)
        print(f"2) Rendimiento del DataLoader - modalidad '{modalidad}' "
              f"(lote 16, {len(df)} secuencias)")
        print("=" * 72)
        cfg = ConfigEntrenamiento(nombre="bench", modalidad=modalidad, tam_lote=16)
        medir_cargador(df, cfg)
        print()
