# -*- coding: utf-8 -*-
"""
Convierte cada archivo .py de esta carpeta en un cuaderno .ipynb equivalente.

La conversion es MECANICA: no se altera ni una linea de codigo. Lo unico que
hace el script es segmentar el archivo en celdas:

  * el docstring del modulo pasa a una celda markdown, dentro de un bloque de
    codigo cercado para que el arte ASCII y la sangria se conserven intactos;
  * cada banner de seccion (`# ====` / `# TITULO` / `# ====`) pasa a una celda
    markdown con el titulo;
  * cada `def` o `class` de nivel superior va en su propia celda, junto con los
    comentarios que lo preceden;
  * los imports consecutivos se agrupan en una celda, y lo mismo las constantes
    y asignaciones consecutivas;
  * el bloque `if __name__ == "__main__":` va en la ultima celda, tal cual.

Los .py se conservan: los cuadernos de los modelos hacen `from datos_comun
import ...`, asi que `datos_comun.py` debe seguir existiendo (un .ipynb no se
puede importar).

    python _a_cuadernos.py
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import nbformat as nbf

try:                           # ejecutandose como script .py
    RAIZ = Path(__file__).resolve().parent
except NameError:              # en un cuaderno no existe __file__
    RAIZ = Path.cwd()

ANCHO_BANNER = 30              # minimo de '=' para considerar que es un banner


# ------------------------------------------------------------------ utilidades

def _es_linea_banner(linea: str) -> bool:
    cuerpo = linea.strip()
    return cuerpo.startswith("#") and cuerpo.count("=") >= ANCHO_BANNER


def _extraer_banners(lineas: List[str]) -> Tuple[List[str], List[str]]:
    """Separa los banners de seccion de los comentarios normales.

    Devuelve (titulos de banner, lineas de comentario que deben quedarse
    pegadas a la celda de codigo siguiente).
    """
    titulos: List[str] = []
    resto: List[str] = []
    i = 0
    while i < len(lineas):
        if _es_linea_banner(lineas[i]):
            # Un banner son: linea de '=', una o varias de titulo, linea de '='.
            j = i + 1
            titulo: List[str] = []
            while j < len(lineas) and not _es_linea_banner(lineas[j]):
                t = lineas[j].strip().lstrip("#").strip()
                if t:
                    titulo.append(t)
                j += 1
            if j < len(lineas) and titulo:
                titulos.append(" ".join(titulo))
                i = j + 1
                continue
        resto.append(lineas[i])
        i += 1
    return titulos, resto


def _recortar_blancos(lineas: List[str]) -> List[str]:
    while lineas and not lineas[0].strip():
        lineas.pop(0)
    while lineas and not lineas[-1].strip():
        lineas.pop()
    return lineas


def _inicio_real(nodo: ast.AST, lineas: List[str], limite: int) -> int:
    """Linea (0-based) en la que empieza el nodo, decoradores incluidos."""
    inicio = nodo.lineno - 1
    for dec in getattr(nodo, "decorator_list", []):
        inicio = min(inicio, dec.lineno - 1)
    # Absorbe los comentarios pegados inmediatamente encima del nodo.
    i = inicio
    while i - 1 >= limite:
        anterior = lineas[i - 1].strip()
        if anterior.startswith("#") and not _es_linea_banner(lineas[i - 1]):
            i -= 1
        else:
            break
    return i


def _tipo_agrupable(nodo: ast.AST) -> Optional[str]:
    """Nodos consecutivos del mismo tipo se funden en una sola celda."""
    if isinstance(nodo, (ast.Import, ast.ImportFrom)):
        return "imports"
    if isinstance(nodo, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        return "constantes"
    if isinstance(nodo, (ast.Try, ast.Expr)):
        return "sueltos"
    return None


# ------------------------------------------------------------------ conversion

def py_a_celdas(ruta: Path) -> List[nbf.NotebookNode]:
    fuente = ruta.read_text(encoding="utf-8")
    lineas = fuente.splitlines()
    arbol = ast.parse(fuente)
    celdas: List[nbf.NotebookNode] = []

    nodos = list(arbol.body)
    if not nodos:
        return celdas

    # 1) Docstring del modulo -> celda markdown (cercado: conserva el formato).
    inicio_nodos = 0
    doc = ast.get_docstring(arbol, clean=False)
    if doc is not None:
        celdas.append(nbf.v4.new_markdown_cell(
            f"```text\n{doc.strip()}\n```"))
        inicio_nodos = 1

    # 2) Recorrido de los nodos de nivel superior.
    fin_anterior = nodos[inicio_nodos - 1].end_lineno if inicio_nodos else 0
    buffer_codigo: List[str] = []
    grupo_actual: Optional[str] = None

    def volcar() -> None:
        nonlocal buffer_codigo, grupo_actual
        cuerpo = _recortar_blancos(list(buffer_codigo))
        if cuerpo:
            celdas.append(nbf.v4.new_code_cell("\n".join(cuerpo)))
        buffer_codigo = []
        grupo_actual = None

    for nodo in nodos[inicio_nodos:]:
        inicio = _inicio_real(nodo, lineas, fin_anterior)
        hueco = lineas[fin_anterior:inicio]
        titulos, comentarios = _extraer_banners(hueco)

        if titulos:                       # un banner siempre abre celda nueva
            volcar()
            for t in titulos:
                celdas.append(nbf.v4.new_markdown_cell(f"## {t}"))

        tipo = _tipo_agrupable(nodo)
        # Se abre celda nueva si cambia el tipo de bloque o si no es agrupable.
        if tipo is None or tipo != grupo_actual:
            if titulos is not None and not titulos:
                volcar()
            grupo_actual = tipo

        trozo = _recortar_blancos(comentarios) + lineas[inicio:nodo.end_lineno]
        if buffer_codigo:
            buffer_codigo.append("")
        buffer_codigo.extend(trozo)
        fin_anterior = nodo.end_lineno

    volcar()

    # 3) Comentarios sueltos tras el ultimo nodo (raro, pero no se pierden).
    cola = _recortar_blancos(lineas[fin_anterior:])
    if cola:
        celdas.append(nbf.v4.new_code_cell("\n".join(cola)))

    return celdas


def convertir(ruta: Path, destino: Optional[Path] = None) -> Path:
    destino = destino or ruta.with_suffix(".ipynb")
    nb = nbf.v4.new_notebook(cells=py_a_celdas(ruta))
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python",
                       "name": "python3"},
        "language_info": {"name": "python", "version": sys.version.split()[0],
                          "mimetype": "text/x-python",
                          "file_extension": ".py",
                          "pygments_lexer": "ipython3"},
    }
    nbf.validate(nb)
    nbf.write(nb, str(destino))
    return destino


def verificar(ruta_py: Path, ruta_nb: Path) -> Tuple[bool, str]:
    """Comprueba que el codigo del cuaderno es equivalente al del .py.

    Se comparan los arboles sintacticos normalizados: si coinciden, la
    conversion no ha alterado ninguna instruccion (solo se han movido
    comentarios y docstring a celdas markdown).
    """
    nb = nbf.read(str(ruta_nb), as_version=4)
    codigo = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    try:
        arbol_nb = ast.parse(codigo)
    except SyntaxError as e:
        return False, f"el cuaderno no compila: {e}"

    arbol_py = ast.parse(ruta_py.read_text(encoding="utf-8"))
    cuerpo_py = list(arbol_py.body)
    if (cuerpo_py and isinstance(cuerpo_py[0], ast.Expr)
            and isinstance(getattr(cuerpo_py[0], "value", None), ast.Constant)
            and isinstance(cuerpo_py[0].value.value, str)):
        cuerpo_py = cuerpo_py[1:]         # el docstring vive en markdown
    arbol_py.body = cuerpo_py

    a = ast.dump(ast.parse(ast.unparse(arbol_py)))
    b = ast.dump(ast.parse(ast.unparse(arbol_nb)))
    if a != b:
        return False, "el AST del cuaderno NO coincide con el del .py"
    return True, "AST identico"


def main() -> None:
    archivos = sorted(p for p in RAIZ.glob("*.py") if p.name != Path(__file__).name
                      if "_a_cuadernos" not in p.name)
    print(f"Convirtiendo {len(archivos)} archivos de {RAIZ}\n")
    todo_ok = True
    for py in archivos:
        nb = convertir(py)
        n = len(nbf.read(str(nb), as_version=4).cells)
        ok, msg = verificar(py, nb)
        todo_ok &= ok
        print(f"  {py.name:<24} -> {nb.name:<26} {n:3d} celdas   "
              f"{'OK  ' if ok else 'FALLO'} {msg}")
    print("\n" + ("Todos los cuadernos son equivalentes a su .py."
                  if todo_ok else "HAY DIFERENCIAS, revisar."))


if __name__ == "__main__":
    main()
