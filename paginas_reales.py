"""Páginas escaneadas reales con cajas de línea, para entrenar a Versus (Versus Phone V4).

Cada fuente vive en <LIBRARIUS_DATOS>/paginas-reales/<fuente>/paginas.jsonl, una página por línea: {id, fuente, ruta, ancho, alto, cajas}
(cajas = [x0, y0, x1, y1] de cada línea, en píxeles de la imagen). Las páginas cuyo id está en paginas-reales/reservadas-prueba.json
no se usan para entrenar. Las fuentes que entran se eligen con la variable de entorno VERSUS_FUENTES_REALES (lista separada por comas).
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np

PAGINAS_REALES = Path(os.environ.get('LIBRARIUS_DATOS', 'datos')) / 'paginas-reales'
FUENTES_PERMITIDAS = ('wikisource-pd',)

_pozo = None


def _cargar():
    global _pozo
    if _pozo is None:
        fuentes = os.environ.get('VERSUS_FUENTES_REALES')
        fuentes = [f for f in fuentes.split(',') if f] if fuentes else list(FUENTES_PERMITIDAS)
        reservadas = set()
        r = PAGINAS_REALES / 'reservadas-prueba.json'
        if r.exists():
            reservadas = set(json.loads(r.read_text(encoding='utf-8')))
        _pozo = {}
        for f in fuentes:
            regs = [json.loads(l) for l in open(PAGINAS_REALES / f / 'paginas.jsonl', encoding='utf-8')]
            regs = [x for x in regs if x['id'] not in reservadas]
            if regs:
                _pozo[f] = regs
        if not _pozo:
            raise RuntimeError('p_real > 0 pero no hay páginas reales')
    return _pozo


def pagina_real(rng, lado_largo):
    """(imagen gris, cajas Nx4) de una página real al lado largo pedido. Primero se elige la fuente al azar (todas pesan igual) y luego la página."""
    pozo = _cargar()
    fuentes = sorted(pozo)
    regs = pozo[fuentes[int(rng.integers(len(fuentes)))]]
    rec = regs[int(rng.integers(len(regs)))]
    im = cv2.imread(rec['ruta'], cv2.IMREAD_GRAYSCALE)
    escala = lado_largo / max(im.shape)
    im = cv2.resize(im, (max(1, round(im.shape[1] * escala)), max(1, round(im.shape[0] * escala))),
                    interpolation=cv2.INTER_AREA if escala < 1 else cv2.INTER_LINEAR)
    return im, np.array(rec['cajas'], np.float32) * escala
