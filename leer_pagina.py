"""Librarius de página: de una imagen de página a texto en orden de lectura.

  1. Detector (modelo_versus.py): mapa de la banda central de cada línea. Cada componente conexo es una línea; su eje (PCA) da el ángulo
     (cualquiera, no solo ±15°), su largo y su alto.
  2. Cada línea se recorta ENDEREZADA (rotada para que su eje quede horizontal) y se lee con Librarius (modelo.py).
  3. Orientación: para las líneas más largas se lee el recorte normal y el girado 180°, y gana el que Librarius lee con más seguridad
     (la misma red sabe cuándo el texto está al derecho). Así se resuelven 0°/180° y 90°/270° sin un clasificador aparte.
  4. Orden de lectura: se enderezan los centros de las líneas con el ángulo de la página y se hace un corte recursivo X-Y (columnas y bloques).

Uso desde código:  lector = Lector(...);  r = lector.leer(imagen_gris);  r['texto'], r['lineas']
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent))
import alfabeto  # noqa: E402
from modelo import cargar_modelo  # noqa: E402
from modelo_versus import Versus  # noqa: E402

ALTO = 32          # por defecto; el lector usa el alto de su reconocedor (self.alto)


def letra_clara_linea(a):
    """¿La línea tiene letra CLARA sobre fondo oscuro? Igual que letraClaraLinea de librarius-pagina.js: el fondo es la mediana del borde del recorte
    (siempre es margen) y la letra, lo que se aparta de él; si hay más píxeles claros que oscuros alrededor de ese fondo, la letra es clara."""
    alto = a.shape[0]
    borde = np.concatenate([a[:2].ravel(), a[-2:].ravel(), a[2:alto - 2, :2].ravel(), a[2:alto - 2, -2:].ravel()])
    fondo = float(np.median(borde))
    a = a.astype(np.float32)
    return int((a > fondo + 30).sum()) > int((a < fondo - 30).sum())


class Lector:
    def __init__(self, reconocedor, detector, dispositivo=None, lado_det=1024, umbral=0.5, altura_rel=1.8, relleno_rel=0.35, escalas=(512, 256)):
        self.dispositivo = torch.device(dispositivo or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.rec, _ = cargar_modelo(reconocedor, self.dispositivo)
        punto = torch.load(detector, map_location=self.dispositivo, weights_only=False)
        self.det = Versus().to(self.dispositivo)
        self.det.load_state_dict(punto['modelo'])
        self.det.eval()
        self.lado_det, self.umbral, self.altura_rel, self.relleno_rel = lado_det, umbral, altura_rel, relleno_rel
        self.alto = self.rec.alto
        self.escalas = tuple(escalas)       # lados más chicos para los títulos y letras grandes (el detector solo ve bien letras de hasta ~7 % del ancho de la página)

    # ------------------------------------------------------------------ detección
    @torch.no_grad()
    def mapa(self, gris, lado=None):
        h, w = gris.shape
        e = (lado or self.lado_det) / max(h, w)
        pequena = cv2.resize(gris, (max(32, round(w * e)), max(32, round(h * e))), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(pequena)[None, None].to(self.dispositivo).float() / 255
        with torch.autocast(self.dispositivo.type, dtype=torch.bfloat16, enabled=self.dispositivo.type == 'cuda'):
            p = torch.sigmoid(self.det(x).float())[0, 0].cpu().numpy()
        return p, 2.0 / e            # probabilidad a media resolución y píxeles de la página por píxel del mapa

    @staticmethod
    def _forma(pts, f):
        """Eje (PCA), centro, largo y alto de una nube de puntos."""
        media = pts.mean(0)
        _, vec = np.linalg.eigh(np.cov((pts - media).T))
        u = vec[:, 1]
        v = np.array([-u[1], u[0]])
        t, s = (pts - media) @ u, (pts - media) @ v
        largo, alto = t.max() - t.min() + f, s.max() - s.min() + f
        centro = media + u * (t.max() + t.min()) / 2 + v * (s.max() + s.min()) / 2
        if u[0] < 0 or (abs(u[0]) < 1e-9 and u[1] < 0):                     # eje hacia la derecha (o hacia abajo si es vertical)
            u = -u
        return {'centro': centro, 'u': u, 'largo': float(largo), 'alto': float(alto)}

    def lineas(self, gris, minimo_px=3, unir=0.3, lado=None):
        p, f = self.mapa(gris, lado)
        n, etiquetas, est, _ = cv2.connectedComponentsWithStats((p >= self.umbral).astype(np.uint8), connectivity=8)
        nubes = []
        for k in range(1, n):
            if est[k, cv2.CC_STAT_AREA] < 12:
                continue
            ys, xs = np.nonzero(etiquetas == k)
            nubes.append(np.stack([xs, ys], 1).astype(np.float64) * f + f / 2)
        formas = [self._forma(q, f) for q in nubes]
        # Unir trozos de una misma línea (hueco grande entre palabras): mismo eje, mismo renglón y hueco menor que `unir` veces el alto de la caja.
        padre = list(range(len(formas)))

        def raiz(i):
            while padre[i] != i:
                padre[i] = padre[padre[i]]
                i = padre[i]
            return i
        for i in range(len(formas)):
            for j in range(i + 1, len(formas)):
                a, b = formas[i], formas[j]
                if abs(a['u'] @ b['u']) < 0.985:                              # más de ~10° de diferencia
                    continue
                d = b['centro'] - a['centro']
                u = a['u']
                longitudinal, lateral = abs(d @ u), abs(d @ np.array([-u[1], u[0]]))
                caja = 2 * (a['alto'] + b['alto']) / 2
                hueco = longitudinal - (a['largo'] + b['largo']) / 2
                if lateral <= 0.3 * caja and hueco <= unir * caja:
                    padre[raiz(j)] = raiz(i)
        grupos = {}
        for i, q in enumerate(nubes):
            grupos.setdefault(raiz(i), []).append(q)
        salida = []
        for lista in grupos.values():
            forma = self._forma(np.concatenate(lista), f)
            if forma['largo'] < 2.0 * forma['alto'] or forma['alto'] < minimo_px:      # manchas redondas o rayas finas
                continue
            salida.append(forma)
        return salida

    # ------------------------------------------------------------------ recorte y lectura
    def recortar(self, gris, linea, invertir=False, relleno=255):
        u = linea['u']
        v = np.array([-u[1], u[0]])
        if invertir:
            u, v = -u, -v
        alto_real = max(linea['alto'] * self.altura_rel, 8)
        ancho = linea['largo'] + 2 * self.relleno_rel * alto_real
        W, H = max(16, int(round(ancho))), max(8, int(round(alto_real)))
        c = linea['centro']
        m = np.array([[u[0], v[0], c[0] - u[0] * W / 2 - v[0] * H / 2], [u[1], v[1], c[1] - u[1] * W / 2 - v[1] * H / 2]], np.float64)
        a = cv2.warpAffine(gris, m, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=int(relleno))
        if H > self.alto:                                                       # reducir con área para no sacar dientes
            a = cv2.resize(a, (max(8, round(W * self.alto / H)), self.alto), interpolation=cv2.INTER_AREA)
        else:
            a = cv2.resize(a, (max(8, round(W * self.alto / H)), self.alto), interpolation=cv2.INTER_CUBIC)
        return 255 - a if letra_clara_linea(a) else a

    @torch.no_grad()
    def leer_recortes(self, imagenes, lote=64):
        """-> (textos, seguridades): la seguridad es la probabilidad media de los caracteres leídos (0 a 1)."""
        textos, seguridad = [''] * len(imagenes), [0.0] * len(imagenes)
        orden = sorted(range(len(imagenes)), key=lambda i: imagenes[i].shape[1])
        for ini in range(0, len(orden), lote):
            idx = orden[ini:ini + lote]
            ancho = max(imagenes[i].shape[1] for i in idx)
            ancho += (-ancho) % 4
            x = np.empty((len(idx), 1, self.alto, ancho), np.uint8)
            for k, i in enumerate(idx):
                a = imagenes[i]
                x[k, 0, :, :a.shape[1]] = a
                x[k, 0, :, a.shape[1]:] = int(np.median(np.concatenate([a[:, :2].ravel(), a[:, -2:].ravel()])))
            with torch.autocast(self.dispositivo.type, dtype=torch.bfloat16, enabled=self.dispositivo.type == 'cuda'):
                logits = self.rec(torch.from_numpy(x).to(self.dispositivo).float() / 255.0)
            prob = torch.softmax(logits.float(), -1)
            mejor, indice = prob.max(-1)
            mejor, indice = mejor.cpu().numpy(), indice.cpu().numpy()
            for k, i in enumerate(idx):
                t = imagenes[i].shape[1] // 4 + 1
                ind, pr = indice[k][:t], mejor[k][:t]
                textos[i] = alfabeto.decodificar_ctc(ind)
                no_blanco = ind != 0
                seguridad[i] = float(pr[no_blanco].mean()) if no_blanco.any() else 0.0
        return textos, seguridad

    # ------------------------------------------------------------------ títulos y letras grandes
    @staticmethod
    def _alto_tipico(lineas):
        """Alto de una línea normal: percentil 30 ponderado por el largo (los pedacitos de una letra grande pesan poco, y en una página con pocas líneas
        la mediana caería sobre el propio título)."""
        orden = sorted(lineas, key=lambda l: l['alto'])
        acumulado = np.cumsum([l['largo'] for l in orden])
        return float(orden[int(np.searchsorted(acumulado, 0.3 * acumulado[-1]))]['alto'])

    def _letras_grandes(self, gris, lineas, dominante, invertir, relleno):
        """Detecta de nuevo con la página más chica (las letras grandes quedan del tamaño que Versus conoce) y, donde esa lectura sea más segura que la de
        las líneas normales que caen dentro de la misma caja (o donde no hubiera ninguna), la usa en lugar de ellas."""
        normal = self._alto_tipico(lineas) if lineas else 0.02 * max(gris.shape)
        buena = lambda l: l['alto'] >= 0.5 * normal and l['seguridad'] >= 0.7       # línea normal bien leída (los pedazos de un título salen chicos o con lectura al azar)
        for lado in self.escalas:
            candidatas = []
            for c in self.lineas(gris, lado=lado):
                if c['u'] @ dominante < 0:
                    c['u'] = -c['u']
                c['v'] = np.array([-c['u'][1], c['u'][0]])
                candidatas.append(c)
            if not candidatas:
                continue
            normal_chico = self._alto_tipico(candidatas)       # alto de una línea normal a ESTA escala (la caja se redondea al tamaño del mapa)
            textos, seguridad = self.leer_recortes([self.recortar(gris, c, invertir, relleno) for c in candidatas])
            nuevas, quitar = [], set()
            for c, t, sg in zip(candidatas, textos, seguridad):
                if not t.strip():
                    continue
                dentro = []
                for i, l in enumerate(lineas):
                    d = l['centro'] - c['centro']
                    if abs(d @ c['u']) <= c['largo'] / 2 + 0.25 * c['alto'] and abs(d @ c['v']) <= 0.75 * c['alto']:
                        dentro.append(i)
                # Una letra grande que Versus no vio a su escala sale como nada o como pedacitos diminutos (menos de la mitad del alto normal de la página), y su
                # caja a escala chica es bastante más alta que una línea normal. Una línea normal que la caja solo cubre en parte tiene el alto normal y se queda.
                if c['alto'] < 1.25 * normal_chico or any(buena(lineas[i]) for i in dentro):
                    continue
                # Tampoco si choca con una línea normal ya detectada (una caja a escala chica que cae entre las líneas de un párrafo es un trozo de texto, no un título).
                semialto = max(0.0, c['alto'] - 2.0 * max(gris.shape) / lado) / 2
                if any(buena(l) and abs((l['centro'] - c['centro']) @ c['v']) < semialto + l['alto'] / 2
                       and abs((l['centro'] - c['centro']) @ c['u']) < (c['largo'] + l['largo']) / 2 for l in lineas):
                    continue
                if sg < (0.6 if dentro else 0.75):
                    continue
                c['texto'], c['seguridad'] = t, sg
                if invertir:
                    c['u'], c['v'] = -c['u'], -c['v']
                nuevas.append(c)
                quitar.update(dentro)
            lineas = [l for i, l in enumerate(lineas) if i not in quitar] + nuevas
        return lineas

    # ------------------------------------------------------------------ página
    def leer(self, gris, orientar=True, k_orientacion=8, repetir=True):
        """Primera pasada: detectar, decidir la orientación y leer. Si la página estaba girada 90°, 180° o 270°, se endereza (giros exactos) y se
        detecta de nuevo con el texto al derecho, que es como mejor detecta Versus (en entrenamiento la mayor parte del texto va al derecho)."""
        r = self._pasada(gris, orientar, k_orientacion, None)
        if repetir and orientar and r['lineas']:
            k = int(round(r['giro'] / 90.0)) % 4
            if k:
                girada = cv2.rotate(gris, {1: cv2.ROTATE_90_COUNTERCLOCKWISE, 2: cv2.ROTATE_180, 3: cv2.ROTATE_90_CLOCKWISE}[k])
                r2 = self._pasada(girada, False, k_orientacion, np.array([1.0, 0.0]))
                if r2['lineas']:
                    r2['giro_primera_pasada'] = r['giro']
                    return r2
        return r

    def _pasada(self, gris, orientar, k_orientacion, eje):
        relleno = int(np.percentile(gris, 80))
        lineas = self.lineas(gris)
        if not lineas:
            return {'texto': '', 'lineas': [], 'giro': 0.0}
        # Sentido común del eje: en líneas verticales el signo del eje de cada una sale al azar; se alinea con el eje dominante de la página.
        tensor = sum(l['largo'] * np.outer(l['u'], l['u']) for l in lineas)
        dominante = np.linalg.eigh(tensor)[1][:, 1] if eje is None else eje
        for l in lineas:
            if l['u'] @ dominante < 0:
                l['u'] = -l['u']
            l['v'] = np.array([-l['u'][1], l['u'][0]])
        invertir = False
        if orientar:
            # Muestra variada: las más largas y otras repartidas por la página. Cada línea vota por la orientación que lee con más seguridad.
            ordenadas = sorted(lineas, key=lambda l: -l['largo'])[:4 * k_orientacion]
            muestra = ordenadas[:k_orientacion // 2] + ordenadas[k_orientacion // 2::max(1, (len(ordenadas) - k_orientacion // 2) // (k_orientacion // 2 + 1))][:k_orientacion // 2]
            _, s0 = self.leer_recortes([self.recortar(gris, l, False, relleno) for l in muestra])
            _, s1 = self.leer_recortes([self.recortar(gris, l, True, relleno) for l in muestra])
            s0, s1 = np.array(s0), np.array(s1)
            # Cada línea vota con su largo y con cuánto más segura lee en un sentido que en el otro: los pedazos sueltos de una letra grande (cortos y de lectura
            # al azar) ya no pueden dar vuelta una página.
            peso = np.array([l['largo'] for l in muestra])
            invertir = float((peso * (s1 - s0)).sum()) > 0
        recortes = [self.recortar(gris, l, invertir, relleno) for l in lineas]
        textos, seguridad = self.leer_recortes(recortes)
        for l, t, s in zip(lineas, textos, seguridad):
            l['texto'], l['seguridad'] = t, s
            if invertir:
                l['u'], l['v'] = -l['u'], -l['v']
        lineas = self._letras_grandes(gris, lineas, dominante, invertir, relleno)
        # ángulo de la página: dirección media de lectura de las líneas (ya con la orientación decidida), ponderada por el largo
        giro = float(np.arctan2(sum(l['largo'] * l['u'][1] for l in lineas), sum(l['largo'] * l['u'][0] for l in lineas)))   # media circular
        orden_lectura = ordenar(lineas, giro)
        texto = '\n'.join(lineas[i]['texto'] for i in orden_lectura if lineas[i]['texto'].strip())
        return {'texto': texto, 'lineas': [lineas[i] for i in orden_lectura], 'giro': float(np.degrees(giro)), 'invertida': invertir}


def ordenar(lineas, giro):
    """Orden de lectura de las líneas por corte recursivo X-Y en el marco enderezado por `giro` (radianes)."""
    c, s = np.cos(-giro), np.sin(-giro)
    R = np.array([[c, -s], [s, c]])
    centros = np.array([l['centro'] for l in lineas]) @ R.T
    cajas = np.array([[x - l['largo'] / 2, y - l['alto'] / 2, x + l['largo'] / 2, y + l['alto'] / 2] for (x, y), l in zip(centros, lineas)])
    h_med = float(np.median([l['alto'] for l in lineas]))

    def hueco(ini, fin, minimo):
        """Mejor corte de intervalos [ini, fin]: posición de un hueco >= minimo sin ninguna línea que lo cruce, o None."""
        o = np.argsort(ini)
        borde, mejor = fin[o[0]], None
        for k in o[1:]:
            if ini[k] - borde >= minimo and (mejor is None or ini[k] - borde > mejor[0]):
                mejor = (ini[k] - borde, (ini[k] + borde) / 2)
            borde = max(borde, fin[k])
        return None if mejor is None else mejor[1]

    def recursivo(ids):
        if len(ids) <= 1:
            return list(ids)
        sub = cajas[ids]
        corte = hueco(sub[:, 0], sub[:, 2], 0.6 * h_med)                    # columnas: hueco vertical limpio
        if corte is not None:
            izq = [i for i, b in zip(ids, sub) if (b[0] + b[2]) / 2 < corte]
            der = [i for i in ids if i not in set(izq)]
            if izq and der:
                return recursivo(izq) + recursivo(der)
        corte = hueco(sub[:, 1], sub[:, 3], 2.0 * h_med)                    # bloques: hueco mayor que el interlineado normal (~1,4)
        if corte is not None:
            arriba = [i for i, b in zip(ids, sub) if (b[1] + b[3]) / 2 < corte]
            abajo = [i for i in ids if i not in set(arriba)]
            if arriba and abajo:
                return recursivo(arriba) + recursivo(abajo)
        ids = sorted(ids, key=lambda i: centros[i][1])
        filas, actual = [], [ids[0]]
        for i in ids[1:]:
            if abs(centros[i][1] - np.mean([centros[k][1] for k in actual])) <= 0.6 * h_med:
                actual.append(i)
            else:
                filas.append(actual)
                actual = [i]
        filas.append(actual)
        return [i for fila in filas for i in sorted(fila, key=lambda k: centros[k][0])]

    return recursivo(list(range(len(lineas))))


def dibujar(gris, resultado, ruta):
    """Guarda la página con las líneas detectadas, su número de orden y lo leído (para mirar con los ojos)."""
    a = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    for n, l in enumerate(resultado['lineas']):
        u, v = l['u'], np.array([-l['u'][1], l['u'][0]])
        c, L, H = l['centro'], l['largo'] / 2, l['alto']
        p = np.array([c - u * L - v * H, c + u * L - v * H, c + u * L + v * H, c - u * L + v * H]).astype(np.int32)
        cv2.polylines(a, [p], True, (0, 0, 255), 2)
        cv2.putText(a, str(n), tuple(int(t) for t in (c - u * L)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.imwrite(str(ruta), a)
