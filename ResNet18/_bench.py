# -*- coding: utf-8 -*-
"""Mide velocidad y memoria por paso con los lotes configurados, y estima el
tiempo de una validacion cruzada completa."""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import torch

try:                           # ejecutandose como script .py
    RAIZ = Path(__file__).resolve().parent
except NameError:              # en un cuaderno no existe __file__
    RAIZ = Path.cwd()
sys.path.insert(0, str(RAIZ))
from datos_comun import DISPOSITIVO, fijar_semillas


def cargar(nombre):
    ruta = RAIZ / nombre
    spec = importlib.util.spec_from_file_location(ruta.stem.replace("-", "_"), ruta)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MODELOS = [("01_cnn_lstm.py", "CNN+LSTM"), ("02_cnn_bilstm.py", "CNN+BiLSTM"),
           ("03_cnn_gnn.py", "CNN+GNN"), ("04_corrnet_plus.py", "CorrNet+"),
           ("05_swin_transformer.py", "Swin-T"), ("06_vision_mamba.py", "VMamba")]

N_TRAIN = 1774          # secuencias de entrenamiento por pliegue
crit = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

print(f"{'modelo':<12} {'lote':>4} {'ms/paso':>8} {'GiB':>6} {'min/epoca':>10} "
      f"{'h/5 pliegues':>13}")
print("-" * 62)

for archivo, etiqueta in MODELOS:
    mod = cargar(archivo)
    cfg = mod.CONFIG
    fijar_semillas(0)
    modelo = mod.construir_modelo(37, cfg).to(DISPOSITIVO)
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-4)
    b = cfg.tam_lote
    datos = {"objetivo": torch.randint(0, 37, (b,)).to(DISPOSITIVO)}
    if cfg.usa_cuerpo():
        datos["cuerpo"] = torch.randn(b, 6, 3, cfg.tam_cuerpo, cfg.tam_cuerpo).to(DISPOSITIVO)
    if cfg.usa_manos():
        datos["manos"] = torch.randn(b, 6, 3, cfg.tam_manos, cfg.tam_manos).to(DISPOSITIVO)

    try:
        for i in range(8):                      # calentamiento + medicion
            if i == 3:
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                perdida = crit(modelo(datos).float(), datos["objetivo"])
            perdida.backward(); opt.step()
        torch.cuda.synchronize()
        ms = (time.time() - t0) / 5 * 1000
        pico = torch.cuda.max_memory_allocated() / 2**30
        pasos = N_TRAIN / b
        min_ep = ms * pasos / 1000 / 60
        horas = min_ep * cfg.epocas * 5 / 60
        print(f"{etiqueta:<12} {b:>4} {ms:>8.0f} {pico:>6.2f} {min_ep:>10.2f} "
              f"{horas:>13.1f}")
    except torch.cuda.OutOfMemoryError:
        print(f"{etiqueta:<12} {b:>4} {'OOM':>8}")
    del modelo, opt, datos
    torch.cuda.empty_cache()
