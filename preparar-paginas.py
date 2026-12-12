"""Índice de páginas de PDF con las cajas de TODAS sus líneas de texto, para entrenar y probar el detector de líneas de Librarius.

Por cada página guarda las cajas (x0, y0, x1, y1) en puntos del PDF (72 por pulgada, origen arriba a la izquierda) y el tamaño de la página.
La imagen no se guarda: el entrenamiento dibuja la página al vuelo con pypdfium2 a un DPI al azar (así ve páginas a muchas escalas).
Particiones: entrenamiento, validacion y banco, las mismas por obra que usa todo el proyecto (el banco nunca se usa para entrenar).

Escribe <destino>/paginas/<particion>.jsonl, un JSON por línea: {"ruta", "pagina", "ancho", "alto", "cajas": [[x0,y0,x1,y1], ...]}
Uso: py preparar-paginas.py [--por-libro 12] [--procesos 14]
"""
import argparse
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import pypdfium2 as pdfium

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
from pdf_lineas import lineas_de_pagina  # noqa: E402
from licencias import aceptable  # noqa: E402

DESTINO = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos'))
MANIFIESTOS = ('manifiesto-editoriales.jsonl', 'manifiesto-ariadna.jsonl', 'manifiesto-openstax.jsonl', 'manifiesto-hal.jsonl')


def paginas_de_libro(argumentos):
    ruta, id_, por_libro, semilla = argumentos
    azar = random.Random(f'{semilla}-{id_}')
    salida = []
    try:
        pdf = pdfium.PdfDocument(str(ruta))
        n = len(pdf)
        if n < 6:
            return []
        candidatas = list(range(2, n - 1))
        azar.shuffle(candidatas)
        for k in candidatas[:por_libro * 3]:
            if len(salida) >= por_libro:
                break
            pagina = pdf[k]
            lineas = lineas_de_pagina(pagina, 1.0, minimo=2)
            if len(lineas) < 5:
                continue
            ancho, alto = pagina.get_size()
            salida.append({'ruta': str(ruta), 'pagina': k, 'ancho': round(ancho, 2), 'alto': round(alto, 2),
                           'cajas': [[round(v, 1) for v in caja] for _, caja in lineas]})
    except Exception:
        pass
    return salida


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--destino', type=Path, default=DESTINO)
    p.add_argument('--por-libro', type=int, default=12)
    p.add_argument('--procesos', type=int, default=14)
    p.add_argument('--semilla', type=int, default=20261114)
    a = p.parse_args()
    por_particion = {'entrenamiento': [], 'validacion': [], 'banco': []}
    for manifiesto in MANIFIESTOS:
        ruta = a.destino / manifiesto
        if not ruta.exists():
            continue
        for linea in open(ruta, encoding='utf-8'):
            r = json.loads(linea)
            if aceptable(r) and r.get('estado') == 'ok' and r.get('ruta', '').endswith('.pdf') and r.get('particion') in por_particion:
                por_particion[r['particion']].append((a.destino / r['ruta'], r['id']))
    carpeta = a.destino / 'paginas'
    carpeta.mkdir(exist_ok=True)
    for particion, lista in por_particion.items():
        t0 = time.time()
        trabajos = [(ruta, id_, a.por_libro, a.semilla) for ruta, id_ in lista]
        total = 0
        with open(carpeta / f'{particion}.jsonl', 'w', encoding='utf-8') as f, mp.Pool(a.procesos) as pool:
            for hecho, paginas in enumerate(pool.imap_unordered(paginas_de_libro, trabajos, chunksize=1), 1):
                for pag in paginas:
                    f.write(json.dumps(pag) + '\n')
                total += len(paginas)
                if hecho % 200 == 0:
                    print(f'  {particion}: {hecho}/{len(lista)} libros, {total} páginas, {time.time() - t0:.0f} s', flush=True)
        print(f'{particion}: {len(lista)} libros -> {total} páginas ({time.time() - t0:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
