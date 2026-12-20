"""Entrena el detector de líneas de Librarius desde cero.
Datos: recortes de páginas de PDF de la partición «entrenamiento» dibujadas al vuelo (paginas.py). Validación: partición «validacion», recortes fijos.
Pérdida: entropía cruzada binaria + Dice. Guarda ia/versus/entrenamientos/<nombre>/{mejor.pt,ultimo.pt,registro.jsonl}.
Uso: py entrenar-versus.py --nombre D1 --pasos 15000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent))
from modelo_versus import Versus, parametros  # noqa: E402
import metadatos_modelo  # noqa: E402
from paginas import Paginas, muestra  # noqa: E402


class Lotes(IterableDataset):
    def __init__(self, lote, semilla, lado, p_grande=0.0, p_pol=0.0, p_foto=0.0, p_real=0.0):
        self.lote, self.semilla, self.lado, self.p_grande, self.p_pol, self.p_foto, self.p_real = lote, semilla, lado, p_grande, p_pol, p_foto, p_real

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.semilla, info.id if info else 0])
        paginas = Paginas('entrenamiento')
        while True:
            ims, ms = zip(*(muestra(paginas, rng, self.lado, p_grande=self.p_grande, p_pol=self.p_pol, p_foto=self.p_foto, p_real=self.p_real) for _ in range(self.lote)))
            yield torch.from_numpy(np.stack(ims)[:, None]), torch.from_numpy(np.stack(ms)[:, None])


def perdida(logits, objetivo):
    bce = F.binary_cross_entropy_with_logits(logits, objetivo)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * objetivo).sum() + 1) / (p.sum() + objetivo.sum() + 1)
    return bce + dice


@torch.no_grad()
def validar(modelo, datos, dispositivo):
    modelo.eval()
    tp = fp = fn = 0
    for im, m in datos:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            p = modelo(im.to(dispositivo).float() / 255) > 0
        m = m.to(dispositivo).bool()
        tp += (p & m).sum().item()
        fp += (p & ~m).sum().item()
        fn += (~p & m).sum().item()
    modelo.train()
    return 2 * tp / max(1, 2 * tp + fp + fn)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--nombre', default='D1')
    p.add_argument('--pasos', type=int, default=15000)
    p.add_argument('--lote', type=int, default=16)
    p.add_argument('--lado', type=int, default=512)
    p.add_argument('--procesos', type=int, default=14)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--cada', type=int, default=1000)
    p.add_argument('--semilla', type=int, default=99)
    p.add_argument('--p-grande', type=float, default=0.0, help='EL1: parte de las muestras con la página ampliada (letras de título, hasta ~4 veces el tamaño normal)')
    p.add_argument('--p-pol', type=float, default=0.0, help='EL2: parte de las muestras con letra clara sobre fondo oscuro, entera o por regiones (franjas, recuadros, columnas)')
    p.add_argument('--p-real', type=float, default=0.0, help='Versus Phone V4: parte de las muestras con páginas escaneadas reales con cajas de línea (paginas_reales.py)')
    p.add_argument('--p-foto', type=float, default=0.0, help='EL3: parte de las muestras con la letra sobre una foto (entera o por regiones)')
    p.add_argument('--inicio', default='', help='partir de los pesos de otro entrenamiento (p. ej. D1); el optimizador y el programa empiezan de cero')
    a = p.parse_args()
    salida = AQUI / 'entrenamientos' / a.nombre
    salida.mkdir(parents=True, exist_ok=True)
    dispositivo = torch.device('cuda')
    modelo = Versus().to(dispositivo)
    if a.inicio:
        modelo.load_state_dict(torch.load(AQUI / 'entrenamientos' / a.inicio / 'mejor.pt', map_location=dispositivo, weights_only=False)['modelo'])
        print(f'Pesos iniciales de {a.inicio}', flush=True)
    print(f'{parametros(modelo):,} parámetros; {a.pasos} pasos de {a.lote} recortes de {a.lado} px', flush=True)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=a.lr, weight_decay=1e-2)
    programa = torch.optim.lr_scheduler.OneCycleLR(optimizador, max_lr=a.lr, total_steps=a.pasos, pct_start=0.1)
    # validación fija
    rng = np.random.default_rng(555)
    pv = Paginas('validacion')
    val = []
    for _ in range(40):
        ims, ms = zip(*(muestra(pv, rng, a.lado) for _ in range(8)))
        val.append((torch.from_numpy(np.stack(ims)[:, None]), torch.from_numpy(np.stack(ms)[:, None])))
    val_grande = []
    if a.p_grande > 0:               # EL1: además de la validación normal, una con letras grandes (la que importa para los títulos)
        rng = np.random.default_rng(556)
        for _ in range(40):
            ims, ms = zip(*(muestra(pv, rng, a.lado, p_grande=1.0) for _ in range(8)))
            val_grande.append((torch.from_numpy(np.stack(ims)[:, None]), torch.from_numpy(np.stack(ms)[:, None])))
    val_mixta = []
    if a.p_pol > 0:                  # EL2: validación con polaridad mixta (siempre las mismas muestras)
        rng = np.random.default_rng(557)
        for _ in range(40):
            ims, ms = zip(*(muestra(pv, rng, a.lado, p_pol=1.0) for _ in range(8)))
            val_mixta.append((torch.from_numpy(np.stack(ims)[:, None]), torch.from_numpy(np.stack(ms)[:, None])))
    val_foto = []
    if a.p_foto > 0:                 # EL3: validación con letra sobre fotos (siempre las mismas muestras)
        rng = np.random.default_rng(558)
        for _ in range(40):
            ims, ms = zip(*(muestra(pv, rng, a.lado, p_foto=1.0) for _ in range(8)))
            val_foto.append((torch.from_numpy(np.stack(ims)[:, None]), torch.from_numpy(np.stack(ms)[:, None])))
    cargador = DataLoader(Lotes(a.lote, a.semilla, a.lado, a.p_grande, a.p_pol, a.p_foto, a.p_real), batch_size=None, num_workers=a.procesos, prefetch_factor=4, persistent_workers=True)
    registro = open(salida / 'registro.jsonl', 'a', encoding='utf-8')
    mejor, t0, acumulada = -1.0, time.time(), 0.0
    for paso, (im, m) in enumerate(cargador, 1):
        im, m = im.to(dispositivo, non_blocking=True).float() / 255, m.to(dispositivo, non_blocking=True).float()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = modelo(im)
        l = perdida(logits.float(), m)
        optimizador.zero_grad(set_to_none=True)
        l.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
        optimizador.step()
        programa.step()
        acumulada += l.item()
        if paso % 100 == 0:
            print(f'paso {paso}  pérdida {acumulada / 100:.4f}  {paso / (time.time() - t0):.1f} pasos/s', flush=True)
            acumulada = 0.0
        if paso % a.cada == 0 or paso == a.pasos:
            f1 = validar(modelo, val, dispositivo)
            f1_grande = validar(modelo, val_grande, dispositivo) if val_grande else None
            f1_mixta = validar(modelo, val_mixta, dispositivo) if val_mixta else None
            f1_foto = validar(modelo, val_foto, dispositivo) if val_foto else None
            print(f'  >> paso {paso}: F1 de píxeles en validación {f1:.4f}' + (f'  (letra grande {f1_grande:.4f})' if val_grande else '') + (f'  (polaridad mixta {f1_mixta:.4f})' if val_mixta else '') + (f'  (sobre fotos {f1_foto:.4f})' if val_foto else ''), flush=True)
            extra = [x for x in (f1_grande, f1_mixta, f1_foto) if x is not None]
            if extra:
                f1 = (f1 + sum(extra)) / (1 + len(extra))          # el mejor punto pesa igual lo normal, lo grande y la polaridad mixta
            registro.write(json.dumps({'paso': paso, 'f1': f1, 'f1_grande': f1_grande, 'f1_mixta': f1_mixta, 'f1_foto': f1_foto, 'hora': time.strftime('%Y-%m-%d %H:%M:%S')}) + '\n')
            registro.flush()
            meta = metadatos_modelo.meta('versus', a.nombre)
            torch.save({'modelo': modelo.state_dict(), 'paso': paso, 'meta': meta}, salida / 'ultimo.pt')
            if f1 > mejor:
                mejor = f1
                torch.save({'modelo': modelo.state_dict(), 'paso': paso, 'f1': f1, 'meta': meta}, salida / 'mejor.pt')
        if paso >= a.pasos:
            break
    print('Terminado.', flush=True)


if __name__ == '__main__':
    main()
