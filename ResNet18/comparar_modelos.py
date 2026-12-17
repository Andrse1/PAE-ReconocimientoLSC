# -*- coding: utf-8 -*-
"""
================================================================================
 COMPARACION DE LOS SEIS MODELOS
================================================================================
Lee los archivos resultados/resumen_<modelo>.json que deja cada script de modelo
y produce una tabla y unas graficas comparativas.

No entrena nada: solo agrega lo ya calculado. Ejecutalo despues de haber corrido
los modelos que quieras comparar (no hace falta haberlos corrido todos).

    python comparar_modelos.py
    python comparar_modelos.py --modelos cnn_lstm cnn_bilstm corrnet_plus
================================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

try:                           # ejecutandose como script .py
    _RAIZ = Path(__file__).resolve().parent
except NameError:              # en un cuaderno no existe __file__
    _RAIZ = Path.cwd()
sys.path.insert(0, str(_RAIZ))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from datos_comun import DIR_FIGURAS, DIR_RESULTADOS, leer_argumentos

ORDEN_PREFERIDO = ["cnn_lstm", "cnn_bilstm", "cnn_gnn", "corrnet_plus",
                   "swin_transformer", "vision_mamba"]
NOMBRES = {
    "cnn_lstm": "CNN + LSTM",
    "cnn_bilstm": "CNN + BiLSTM",
    "cnn_gnn": "CNN + GNN",
    "corrnet_plus": "CorrNet+",
    "swin_transformer": "Swin Transformer",
    "vision_mamba": "Vision Mamba",
}
_COLORES = {"accuracy": "#4C72B0", "recall_macro": "#55A868", "wer": "#C44E52"}
_ETIQUETAS = {"accuracy": "Accuracy", "recall_macro": "Recall (macro)", "wer": "WER"}


def cargar_resumenes(modelos: List[str] | None) -> pd.DataFrame:
    filas = []
    for ruta in sorted(DIR_RESULTADOS.glob("resumen_*.json")):
        nombre = ruta.stem.replace("resumen_", "")
        if nombre.endswith("_rapido"):
            continue
        if modelos and nombre not in modelos:
            continue
        with open(ruta, encoding="utf-8") as fh:
            datos = json.load(fh)
        r = datos["resumen"]
        filas.append({
            "clave": nombre,
            "modelo": NOMBRES.get(nombre, nombre),
            "modalidad": r.get("modalidad", "?"),
            "accuracy": r["accuracy_media"], "accuracy_desv": r["accuracy_desv"],
            "recall_macro": r["recall_macro_media"],
            "recall_macro_desv": r["recall_macro_desv"],
            "wer": r["wer_media"], "wer_desv": r["wer_desv"],
            "minutos": r.get("minutos_totales", float("nan")),
        })
    if not filas:
        raise SystemExit(f"No hay resumenes en {DIR_RESULTADOS}. "
                         "Ejecuta primero alguno de los modelos 01-06.")
    df = pd.DataFrame(filas)
    df["orden"] = df["clave"].apply(
        lambda c: ORDEN_PREFERIDO.index(c) if c in ORDEN_PREFERIDO else 99)
    return df.sort_values("orden").drop(columns="orden").reset_index(drop=True)


def graficar_comparacion(df: pd.DataFrame) -> Path:
    """Barras comparativas con barra de error (+-1 desv entre pliegues).
    Eje Y acotado a [0, 1] en las tres metricas."""
    DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    fig, ejes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    x = np.arange(len(df))

    for ax, met in zip(ejes, ("accuracy", "recall_macro", "wer")):
        ax.bar(x, df[met], yerr=df[f"{met}_desv"], capsize=4,
               color=_COLORES[met], edgecolor="black", linewidth=0.5, alpha=0.9)
        for i, (v, s) in enumerate(zip(df[met], df[f"{met}_desv"])):
            ax.text(i, min(v + s + 0.03, 0.97), f"{v:.3f}", ha="center", fontsize=8)
        mejor = df[met].idxmin() if met == "wer" else df[met].idxmax()
        ax.patches[mejor].set_edgecolor("black")
        ax.patches[mejor].set_linewidth(2.2)
        ax.set_xticks(x)
        ax.set_xticklabels(df["modelo"], rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(np.arange(0, 1.01, 0.1))
        ax.set_ylabel(_ETIQUETAS[met])
        ax.set_title(f"{_ETIQUETAS[met]}"
                     f"{'  (menor es mejor)' if met == 'wer' else '  (mayor es mejor)'}")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Comparacion de modelos - LSC70, validacion cruzada "
                 "agrupada por persona", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    ruta = DIR_FIGURAS / "comparacion_modelos.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print(f"[figura] {ruta}")
    return ruta


def graficar_dispersion_pliegues(df: pd.DataFrame) -> Path:
    """Valor de cada pliegue por modelo: muestra la variabilidad, no solo la media."""
    DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    fig, ejes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    for ax, met in zip(ejes, ("accuracy", "recall_macro", "wer")):
        for i, clave in enumerate(df["clave"]):
            ruta = DIR_RESULTADOS / f"pliegues_{clave}.csv"
            if not ruta.exists():
                continue
            valores = pd.read_csv(ruta)[met].to_numpy()
            ax.scatter(np.full_like(valores, i, dtype=float), valores,
                       s=46, color=_COLORES[met], edgecolor="black",
                       linewidth=0.5, zorder=3, alpha=0.85)
            ax.plot([i - 0.25, i + 0.25], [valores.mean()] * 2,
                    color="black", linewidth=2, zorder=4)
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels(df["modelo"], rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(np.arange(0, 1.01, 0.1))
        ax.set_ylabel(_ETIQUETAS[met])
        ax.set_title(f"{_ETIQUETAS[met]} - valor de cada pliegue")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Dispersion entre pliegues (cada punto es un pliegue; "
                 "la raya negra es la media)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    ruta = DIR_FIGURAS / "dispersion_pliegues.png"
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print(f"[figura] {ruta}")
    return ruta


def main() -> None:
    ap = argparse.ArgumentParser(description="Compara los resultados de los modelos")
    ap.add_argument("--modelos", nargs="*", default=None,
                    help="claves a incluir (por defecto, todas las encontradas)")
    args = leer_argumentos(ap)

    df = cargar_resumenes(args.modelos)

    print("=" * 94)
    print("COMPARACION DE MODELOS - LSC70 (validacion cruzada agrupada por persona)")
    print("=" * 94)
    tabla = df[["modelo", "modalidad", "accuracy", "accuracy_desv",
                "recall_macro", "recall_macro_desv", "wer", "wer_desv", "minutos"]]
    print(tabla.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("-" * 94)
    print(f"  Mejor Accuracy : {df.loc[df['accuracy'].idxmax(), 'modelo']} "
          f"({df['accuracy'].max():.4f})")
    print(f"  Mejor Recall   : {df.loc[df['recall_macro'].idxmax(), 'modelo']} "
          f"({df['recall_macro'].max():.4f})")
    print(f"  Mejor WER      : {df.loc[df['wer'].idxmin(), 'modelo']} "
          f"({df['wer'].min():.4f})")
    print("=" * 94)

    df.to_csv(DIR_RESULTADOS / "comparacion_modelos.csv", index=False)
    print(f"[tabla ] {DIR_RESULTADOS / 'comparacion_modelos.csv'}")
    graficar_comparacion(df)
    graficar_dispersion_pliegues(df)


if __name__ == "__main__":
    main()
