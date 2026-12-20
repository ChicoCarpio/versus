# Promedia los pesos de dos entrenamientos de la misma cadena: py promediar-pesos.py A B SALIDA [PESO_B]
# PESO_B (0..1, por defecto 0,5): fracción de B en el promedio, A*(1-PESO_B) + B*PESO_B. Versus Phone V4 se hizo con PESO_B = 0,58.
import sys, torch
from pathlib import Path
AQUI = Path(__file__).resolve().parent / 'entrenamientos'
a, b, s = sys.argv[1:4]
w = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
A = torch.load(AQUI / a / 'mejor.pt', map_location='cpu', weights_only=False)
B = torch.load(AQUI / b / 'mejor.pt', map_location='cpu', weights_only=False)
M = {k: A['modelo'][k].float() * (1 - w) + B['modelo'][k].float() * w if A['modelo'][k].dtype.is_floating_point else A['modelo'][k] for k in A['modelo']}
(AQUI / s).mkdir(exist_ok=True)
torch.save({'modelo': M, 'paso': 0, 'meta': A.get('meta')}, AQUI / s / 'mejor.pt')
print('promedio', a, b, f'(peso de B {w})', '->', s)
