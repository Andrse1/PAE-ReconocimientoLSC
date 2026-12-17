# -*- coding: utf-8 -*-
"""Pruebas de humo: correccion del escaneo selectivo y forward/backward de los
seis modelos. No forma parte del entregable; sirve para validar la instalacion.

    python _test_rapido.py
"""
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

from datos_comun import ConfigEntrenamiento, DISPOSITIVO, contar_parametros, fijar_semillas


def cargar(nombre_archivo: str):
    ruta = RAIZ / nombre_archivo
    spec = importlib.util.spec_from_file_location(ruta.stem.replace("-", "_"), ruta)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- escaneo SSM
def probar_escaneo():
    print("=" * 70)
    print("1) Correccion del escaneo selectivo fragmentado vs. recurrencia naive")
    print("=" * 70)
    vm = cargar("06_vision_mamba.py")
    torch.manual_seed(0)
    B, K, D, L, N = 2, 4, 5, 37, 8
    u = torch.randn(B, K, D, L)
    delta = torch.rand(B, K, D, L) * 0.1 + 1e-4
    a = -torch.rand(K, D, N) * 8 - 0.1
    b = torch.randn(B, K, N, L)
    c = torch.randn(B, K, N, L)
    d = torch.randn(K, D)

    # Referencia: recurrencia paso a paso.
    h = torch.zeros(B, K, D, N)
    ref = []
    for i in range(L):
        da = torch.exp(delta[..., i].unsqueeze(-1) * a.unsqueeze(0))
        db = (delta[..., i] * u[..., i]).unsqueeze(-1) * b[..., i].unsqueeze(2)
        h = da * h + db
        ref.append((h * c[..., i].unsqueeze(2)).sum(-1))
    ref = torch.stack(ref, -1) + u * d.unsqueeze(0).unsqueeze(-1)

    for m in (1, 4, 16, 64):
        y = vm.escaneo_selectivo(u, delta, a, b, c, d, tam_fragmento=m)
        err = (y - ref).abs().max().item()
        rel = err / ref.abs().max().item()
        print(f"   fragmento M={m:3d}  error_abs_max={err:.3e}  relativo={rel:.3e}"
              f"   {'OK' if rel < 1e-4 else 'FALLO'}")

    # Ida y vuelta de los cuatro barridos.
    s = vm.SS2D(8, d_estado=4)
    x = torch.randn(2, 8, 6, 7)                     # [B, D, H, W]
    xs = s._cuatro_barridos(x)
    y = s._combinar_barridos(xs, 6, 7)
    esperado = 4 * x.flatten(2)
    print(f"   barridos ida/vuelta: error={torch.abs(y - esperado).max():.3e}  "
          f"{'OK' if torch.allclose(y, esperado, atol=1e-5) else 'FALLO'}")
    print()


# --------------------------------------------------------------- los 6 modelos
MODELOS = [
    ("01_cnn_lstm.py", "CNN + LSTM"),
    ("02_cnn_bilstm.py", "CNN + BiLSTM"),
    ("03_cnn_gnn.py", "CNN + GNN"),
    ("04_corrnet_plus.py", "CorrNet+"),
    ("05_swin_transformer.py", "Swin Transformer"),
    ("06_vision_mamba.py", "Vision Mamba"),
]


def probar_modelos(modalidades=("dual",), n_clases=37, lote=2):
    print("=" * 70)
    print("2) Forward + backward de los seis modelos")
    print("=" * 70)
    criterio = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    for archivo, etiqueta in MODELOS:
        mod = cargar(archivo)
        for modalidad in modalidades:
            fijar_semillas(0)
            cfg: ConfigEntrenamiento = mod.CONFIG
            cfg.modalidad = modalidad
            try:
                modelo = mod.construir_modelo(n_clases, cfg).to(DISPOSITIVO)
                datos = {"objetivo": torch.randint(0, n_clases, (lote,)).to(DISPOSITIVO)}
                if cfg.usa_cuerpo():
                    datos["cuerpo"] = torch.randn(
                        lote, 6, 3, cfg.tam_cuerpo, cfg.tam_cuerpo).to(DISPOSITIVO)
                if cfg.usa_manos():
                    datos["manos"] = torch.randn(
                        lote, 6, 3, cfg.tam_manos, cfg.tam_manos).to(DISPOSITIVO)

                torch.cuda.reset_peak_memory_stats() if DISPOSITIVO.type == "cuda" else None
                t0 = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16,
                                    enabled=DISPOSITIVO.type == "cuda"):
                    logits = modelo(datos)
                    perdida = criterio(logits.float(), datos["objetivo"])
                perdida.backward()
                if DISPOSITIVO.type == "cuda":
                    torch.cuda.synchronize()
                dt = time.time() - t0
                pico = (torch.cuda.max_memory_allocated() / 2**30
                        if DISPOSITIVO.type == "cuda" else 0.0)

                sin_grad = [n for n, p in modelo.named_parameters()
                            if p.requires_grad and p.grad is None]
                tot, ent = contar_parametros(modelo)
                print(f"   {etiqueta:<18} [{modalidad:<4}] salida={tuple(logits.shape)} "
                      f"perdida={perdida.item():.3f}  {tot/1e6:6.1f}M par  "
                      f"{dt*1000:6.0f} ms  {pico:4.2f} GiB  "
                      f"{'OK' if not sin_grad else f'SIN GRAD: {sin_grad[:3]}'}")
                del modelo, datos
                torch.cuda.empty_cache()
            except Exception as exc:  # noqa: BLE001
                print(f"   {etiqueta:<18} [{modalidad:<4}] FALLO: "
                      f"{type(exc).__name__}: {exc}")
                raise
    print()


if __name__ == "__main__":
    print(f"dispositivo: {DISPOSITIVO}\n")
    probar_escaneo()
    probar_modelos(modalidades=("dual", "AN", "ANH"))
    print("Todas las pruebas completadas.")
