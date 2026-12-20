"""Muestras para entrenar el detector de líneas: un recorte de página de PDF dibujada al vuelo, con su máscara de líneas.

La máscara marca la BANDA CENTRAL de cada línea (la mitad del alto de la caja del PDF): así dos líneas pegadas quedan separadas por un hueco
y cada línea es un componente conexo. Para cada línea, el detector solo tiene que decir «aquí hay una línea»; el eje y el largo salen de la forma.

Aumentos: escala (la página mide 700 a 1500 px de lado largo), giros de 90°, 180° y 270° (10 % cada uno), inclinación de ±15° (algo más a veces),
fondo de papel y bordes oscuros de escáner, sombras, desenfoque, ruido, JPEG, 1 bit, transparencia de la hoja de atrás, rayas y motas.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium

DESTINO = Path(__import__('os').environ.get('LIBRARIUS_DATOS', 'datos') + '/paginas')


class Paginas:
    def __init__(self, particion, destino=DESTINO):
        self.registros = [json.loads(l) for l in open(destino / f'{particion}.jsonl', encoding='utf-8')]

    def __len__(self):
        return len(self.registros)

    def dibujar(self, rec, lado_largo):
        """(imagen en gris, cajas Nx4 en píxeles) de la página a la escala pedida (px del lado largo).
        Cada vez se abre y se cierra el documento: las páginas salen al azar de 2.700 libros, así que guardarlos abiertos no sirve y la memoria se llena."""
        escala = lado_largo / max(rec['ancho'], rec['alto'])
        pdf = pdfium.PdfDocument(rec['ruta'])
        try:
            pagina = pdf[rec['pagina']]
            try:
                imagen = np.array(pagina.render(scale=escala, grayscale=True).to_numpy())
            finally:
                pagina.close()
        finally:
            pdf.close()
        if imagen.ndim == 3:
            imagen = imagen[:, :, 0]
        return imagen, np.array(rec['cajas'], np.float32) * escala


def poligonos_banda(cajas, fraccion=0.5):
    """Cajas Nx4 -> polígonos Nx4x2 de la banda central (fraccion del alto)."""
    x0, y0, x1, y1 = cajas[:, 0], cajas[:, 1], cajas[:, 2], cajas[:, 3]
    yc, mitad = (y0 + y1) / 2, (y1 - y0) * fraccion / 2
    return np.stack([np.stack([x0, yc - mitad], 1), np.stack([x1, yc - mitad], 1), np.stack([x1, yc + mitad], 1), np.stack([x0, yc + mitad], 1)], 1)


def girar(imagen, poligonos, grados, relleno):
    """Gira la imagen y los polígonos alrededor del centro, ampliando el lienzo. grados > 0 gira en sentido antihorario."""
    h, w = imagen.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), grados, 1.0)
    cos, sen = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sen + w * cos), int(h * cos + w * sen)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    salida = cv2.warpAffine(imagen, m, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=int(relleno))
    puntos = poligonos.reshape(-1, 2) @ m[:, :2].T + m[:, 2]
    return salida, puntos.reshape(-1, 4, 2).astype(np.float32)


def degradar_pagina(a, rng):
    """Defectos de escáner o de foto sobre un recorte de página en gris (uint8). No mueve nada de lugar."""
    if rng.random() < 0.4:                                            # pocos DPI: baja y sube
        f = rng.uniform(0.4, 0.85)
        h, w = a.shape
        a = cv2.resize(cv2.resize(a, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.4, 1.8))
    x = a.astype(np.float32)
    if rng.random() < 0.5:                                            # tono del papel y tinta gastada
        bajo, alto = rng.uniform(0, 90), rng.uniform(150, 255)
        x = bajo + x / 255.0 * (alto - bajo)
    if rng.random() < 0.45:                                           # luz despareja: degradado lineal o viñeta
        h, w = x.shape
        if rng.random() < 0.5:
            ang = rng.uniform(0, np.pi)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            g = (xx * np.cos(ang) + yy * np.sin(ang))
            g = (g - g.min()) / max(1e-6, g.max() - g.min())
            x = x - g * rng.uniform(10, 90)
        else:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r = np.hypot(yy - h * rng.uniform(0.3, 0.7), xx - w * rng.uniform(0.3, 0.7))
            x = x - (r / r.max()) * rng.uniform(10, 80)
    if rng.random() < 0.5:                                            # ruido del sensor
        x = x + rng.normal(0, rng.uniform(2, 14), x.shape).astype(np.float32)
    if rng.random() < 0.3:                                            # contraste y brillo
        x = (x - 128) * rng.uniform(0.5, 1.2) + 128 + rng.uniform(-30, 30)
    a = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.08:                                           # transparencia de la hoja de atrás
        fantasma = cv2.GaussianBlur(cv2.flip(a, 1), (0, 0), 1.5)
        a = np.minimum(a, (255 - rng.uniform(0.05, 0.25) * (255 - fantasma)).astype(np.uint8))
    if rng.random() < 0.2:                                            # 1 bit
        a = cv2.threshold(a, int(rng.integers(100, 175)), 255, cv2.THRESH_BINARY)[1]
    if rng.random() < 0.25:                                           # trazo engrosado o adelgazado
        a = cv2.erode(a, np.ones((2, 2), np.uint8)) if rng.random() < 0.5 else cv2.dilate(a, np.ones((2, 2), np.uint8))
    if rng.random() < 0.3:                                            # motas de polvo
        for _ in range(int(rng.integers(3, 60))):
            a[int(rng.integers(a.shape[0])), int(rng.integers(a.shape[1]))] = int(rng.integers(0, 90))
    if rng.random() < 0.05:                                           # raya vertical del escáner
        a[:, int(rng.integers(a.shape[1])):][:, :int(rng.integers(1, 4))] = int(rng.integers(100, 200))
    if rng.random() < 0.4:                                            # JPEG
        ok, codigo = cv2.imencode('.jpg', a, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(20, 90))])
        if ok:
            a = cv2.imdecode(codigo, cv2.IMREAD_GRAYSCALE)
    return a


def _borde_entre_lineas(y, cajas, rng, p_ajustar=0.7):
    """Lleva un borde horizontal al hueco entre dos líneas (así lo hace un cartel o una franja de verdad); el resto de las veces lo deja donde cayó."""
    if len(cajas) < 3 or rng.random() > p_ajustar:
        return int(y)
    centros = np.sort((cajas[:, 1] + cajas[:, 3]) / 2)
    huecos = (centros[:-1] + centros[1:]) / 2
    return int(huecos[np.argmin(np.abs(huecos - y))])


def polaridad_mixta(imagen, cajas, rng):
    """Polaridad de la página (EL2): letra clara sobre fondo oscuro, entera o por REGIONES (franjas, recuadros, columnas). Las máscaras de las líneas no cambian.
    35 % la página entera invertida; 50 % una a tres regiones invertidas sobre una página normal; 15 % página invertida con una o dos regiones que vuelven a lo normal."""
    h, w = imagen.shape
    u = rng.random()
    salida = 255 - imagen if (u < 0.35 or u >= 0.85) else imagen.copy()
    if u < 0.35:
        return salida
    for _ in range(int(rng.integers(1, 4)) if u < 0.85 else int(rng.integers(1, 3))):
        tipo = rng.random()
        if tipo < 0.55:                                                 # franja de lado a lado (cabecera, sección, pie)
            y0 = _borde_entre_lineas(rng.uniform(0, 0.85) * h, cajas, rng)
            y1 = _borde_entre_lineas(y0 + rng.uniform(0.08, 0.30) * h, cajas, rng)
            x0, x1 = 0, w
        elif tipo < 0.90:                                               # recuadro
            y0 = _borde_entre_lineas(rng.uniform(0, 0.8) * h, cajas, rng)
            y1 = _borde_entre_lineas(y0 + rng.uniform(0.06, 0.30) * h, cajas, rng)
            x0 = int(rng.uniform(0, 0.55) * w)
            x1 = int(min(w, x0 + rng.uniform(0.25, 0.55) * w))
        else:                                                           # columna entera
            x0 = int(rng.uniform(0, 0.6) * w)
            x1 = int(min(w, x0 + rng.uniform(0.25, 0.50) * w))
            y0, y1 = 0, h
        if y1 - y0 > 4 and x1 - x0 > 4:
            salida[y0:y1, x0:x1] = 255 - salida[y0:y1, x0:x1]
    return salida


DIR_FOTOS = Path(__import__('os').environ.get('FOTOS_OBJETOS', 'fotos-objetos'))   # las de Custos (Commons y Open Images); Banco-libre queda para medir
_fotos = None


def _pozo_fotos(rng, n=300, lado=1024):
    global _fotos
    if _fotos is None:
        rutas = sorted(DIR_FOTOS.glob('*.jpg'))
        elegidas = [rutas[i] for i in np.random.default_rng(int(rng.integers(1 << 30))).choice(len(rutas), size=min(n, len(rutas)), replace=False)]
        _fotos = []
        for r in elegidas:
            im = cv2.imread(str(r), cv2.IMREAD_GRAYSCALE)
            if im is None or min(im.shape) < 128:
                continue
            f = lado / max(im.shape)
            _fotos.append(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else im)
    return _fotos


def sobre_foto(imagen, cajas, rng):
    """EL3 (2026-12-07): la tinta de la página pasada sobre una FOTO, en la página entera (50 %) o en una franja o un recuadro. La letra es oscura
    o clara según el brillo de la foto; a veces la foto se aclara (afiche) o se oscurece. Las máscaras de las líneas no cambian."""
    fotos = _pozo_fotos(rng)
    if not fotos:
        return imagen
    h, w = imagen.shape
    g = imagen.astype(np.float32)
    papel, tinta = np.percentile(g, 90), np.percentile(g, 2)
    if papel - tinta < 40:
        return imagen
    alfa = np.clip((papel - g) / (papel - tinta), 0, 1)
    foto = fotos[int(rng.integers(len(fotos)))]
    escala = max(h / foto.shape[0], w / foto.shape[1]) * rng.uniform(1.0, 1.6)
    foto = cv2.resize(foto, (max(w, int(foto.shape[1] * escala) + 1), max(h, int(foto.shape[0] * escala) + 1)), interpolation=cv2.INTER_LINEAR)
    oy, ox = int(rng.integers(0, foto.shape[0] - h + 1)), int(rng.integers(0, foto.shape[1] - w + 1))
    f = foto[oy:oy + h, ox:ox + w].astype(np.float32)
    u = rng.random()
    if u < 0.35:
        s = rng.uniform(0.3, 0.7); f = f * (1 - s) + 255 * s
    elif u < 0.5:
        f = f * rng.uniform(0.35, 0.7)
    if rng.random() < 0.5:
        y0, y1, x0, x1 = 0, h, 0, w
    else:
        y0 = _borde_entre_lineas(rng.uniform(0, 0.8) * h, cajas, rng)
        y1 = _borde_entre_lineas(y0 + rng.uniform(0.1, 0.4) * h, cajas, rng)
        x0, x1 = (0, w) if rng.random() < 0.6 else (int(rng.uniform(0, 0.5) * w), w)
        x1 = int(min(w, x1 if x0 == 0 else x0 + rng.uniform(0.3, 0.6) * w))
    if y1 - y0 < 8 or x1 - x0 < 8:
        return imagen
    zona = f[y0:y1, x0:x1]
    letra = float(rng.integers(0, 50)) if zona.mean() > 128 else float(rng.integers(205, 256))
    salida = imagen.copy()
    a = alfa[y0:y1, x0:x1]
    salida[y0:y1, x0:x1] = np.clip(a * letra + (1 - a) * zona, 0, 255).astype(np.uint8)
    return salida


def muestra(paginas, rng, lado=512, lado_largo=(700, 1500), p_grande=0.0, lado_largo_grande=(1500, 4500), p_pol=0.0, p_foto=0.0, p_real=0.0):
    """(imagen uint8 lado x lado, máscara uint8 lado/2 x lado/2 con 0 o 1).
    p_pol (EL2): parte de las muestras con la polaridad cambiada (página oscura entera o regiones invertidas; ver polaridad_mixta).
    p_grande (EL1): parte de las muestras tomadas con la página muy ampliada, para que el detector vea letras de títulos (hasta ~4 veces el tamaño normal);
    el recorte sigue siendo de lado x lado, así que muestra pocas palabras con letra enorme y las cajas exactas del PDF."""
    rec = paginas.registros[int(rng.integers(len(paginas.registros)))]
    if p_grande > 0 and rng.random() < p_grande:
        lado_largo = lado_largo_grande
    largo = int(np.exp(rng.uniform(np.log(lado_largo[0]), np.log(lado_largo[1]))))
    if p_real > 0 and rng.random() < p_real:                         # Versus Phone V4: página escaneada real con cajas de línea (paginas_reales.py)
        from paginas_reales import pagina_real
        imagen, cajas = pagina_real(rng, largo)
    else:
        imagen, cajas = paginas.dibujar(rec, largo)
    if p_pol > 0 and rng.random() < p_pol:                           # EL2: parte de las muestras con letra clara sobre oscuro, entera o por regiones (0 = como EL1)
        imagen = polaridad_mixta(imagen, cajas, rng)
    elif p_foto > 0 and rng.random() < p_foto:                       # EL3: letra sobre foto, entera o por regiones (0 = como EL2)
        imagen = sobre_foto(imagen, cajas, rng)
    poligonos = poligonos_banda(cajas)
    papel = int(np.percentile(imagen, 70))
    relleno = papel if rng.random() < 0.6 else int(rng.integers(0, 90) if rng.random() < 0.6 else rng.integers(200, 256))
    # giro: múltiplos de 90° (30 % de las veces) más la inclinación
    angulo = 0.0
    u = rng.random()
    if u < 0.1:
        angulo = 90.0
    elif u < 0.2:
        angulo = 180.0
    elif u < 0.3:
        angulo = 270.0
    inclinacion = rng.uniform(-15, 15) if rng.random() < 0.7 else (rng.uniform(-22, 22) if rng.random() < 0.1 else rng.normal(0, 1.0))
    angulo += inclinacion
    if abs(angulo) > 0.2:
        imagen, poligonos = girar(imagen, poligonos, angulo, relleno)
    # recorte del tamaño de la red, preferentemente sobre texto
    h, w = imagen.shape
    if rng.random() < 0.85 and len(poligonos):
        centro = poligonos[int(rng.integers(len(poligonos)))].mean(0)
        cx, cy = centro[0] + rng.uniform(-lado / 3, lado / 3), centro[1] + rng.uniform(-lado / 3, lado / 3)
    else:
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    x0, y0 = int(round(cx - lado / 2)), int(round(cy - lado / 2))
    lienzo = np.full((lado, lado), relleno, np.uint8)
    ix0, iy0, ix1, iy1 = max(0, x0), max(0, y0), min(w, x0 + lado), min(h, y0 + lado)
    if ix1 > ix0 and iy1 > iy0:
        lienzo[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0] = imagen[iy0:iy1, ix0:ix1]
    poligonos = poligonos - np.array([x0, y0], np.float32)
    mascara = np.zeros((lado, lado), np.uint8)
    for poligono in poligonos:
        if poligono[:, 0].max() < 0 or poligono[:, 1].max() < 0 or poligono[:, 0].min() > lado or poligono[:, 1].min() > lado:
            continue
        cv2.fillPoly(mascara, [np.round(poligono).astype(np.int32)], 1)
    lienzo = degradar_pagina(lienzo, rng)
    reducida = cv2.resize(mascara.astype(np.float32), (lado // 2, lado // 2), interpolation=cv2.INTER_AREA)
    return lienzo, (reducida >= 0.5).astype(np.uint8)


if __name__ == '__main__':
    # Hoja de muestras para mirar con los ojos: py paginas.py salida.png
    p = Paginas('entrenamiento')
    rng = np.random.default_rng(3)
    filas = []
    for _ in range(8):
        im, m = muestra(p, rng)
        m = cv2.resize(m * 255, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        rojo = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        rojo[m > 0] = (0.5 * rojo[m > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        filas.append(np.hstack([cv2.cvtColor(im, cv2.COLOR_GRAY2BGR), rojo]))
    hoja = np.vstack([np.hstack(filas[i:i + 2]) for i in range(0, 8, 2)][:2])
    cv2.imwrite(sys.argv[1] if len(sys.argv) > 1 else 'muestras.png', hoja)
