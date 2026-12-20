# Versus

**Versus** (latín: renglón, línea de escritura) encuentra las líneas de texto de una página, con su inclinación, para que **Librarius** las lea. Es parte del reconocimiento de texto (OCR) de [Mini Cookies](https://www.minicookies.net), en las herramientas de OCR de PDF e imágenes escaneadas y en el OCR de Flujos, y corre en el navegador: la página no sale de la computadora. Cómo funciona: [guía de Versus](https://www.minicookies.net/guias/versus-detector-de-lineas).

Versión en el sitio: **Versus Phone V4**. El modelo está en [`modelo/versus-phone-v4.onnx`](modelo/versus-phone-v4.onnx) (2,0 MB, SHA-256 `98e6c0a90aa53a3c6cad0cba7d76250e0e53e48bb29972f553e46d1dfe71c64b`), con los datos de autor y la licencia dentro del archivo (`metadata_props`); solo se puede usar dentro de las herramientas de minicookies.net.

## Cómo es
- **Detector** (`modelo_versus.py`): U-Net pequeña de 508.577 parámetros, entrenada desde cero, sin pesos de terceros. Entra una página en gris y sale un mapa de la banda central de cada línea, a media resolución. Cada mancha es una línea, y su eje da el ángulo, sin límite de inclinación.
- **Lector de página** (`leer_pagina.py`): recorta cada línea enderezada y la lee con Librarius; decide la orientación de la página (0°, 90°, 180° o 270°) por votación, la endereza, vuelve a detectar y ordena la lectura por columnas (corte X-Y). Una línea de letra clara sobre fondo oscuro se invierte antes de leerla.
- **Entrenamiento** (`entrenar-versus.py`, `paginas.py`, `preparar-paginas.py`, `paginas_reales.py`, `promediar-pesos.py`): páginas de PDF digitales con las cajas exactas de sus líneas, dibujadas al vuelo a varias escalas, giradas 90°, 180° o 270°, inclinadas hasta 15° y con defectos de escáner simulados. En parte de los ejemplos cambia la polaridad (página oscura, o franjas, recuadros y columnas oscuras), y en otra parte la letra va sobre una foto. Versus Phone V4 aprendió también de 770 páginas escaneadas de 89 obras de dominio público publicadas hasta 1870, cuyas líneas marcaron modelos propios; sus pesos son el promedio de dos entrenamientos propios (`promediar-pesos.py`).
- Las fuentes y sus licencias están en los [créditos del sitio](https://www.minicookies.net/creditos).
- Las páginas y las fotos no se publican en este repositorio.

## Resultados
Tasa de error por carácter del OCR del sitio (Versus Phone V4 con Librarius Phone V5), en 300 páginas escaneadas en idiomas latinos: 4,20 % (4,23 % con Versus Phone V3). En el cirílico, con Librarius Phone C V2, 7,29 % en 111 páginas (8,32 % con V3). Con texto impreso sobre una foto, 12,38 % en 40 páginas (13,07 % con V3).

## Dependencia de Librarius
Versus usa el alfabeto, la red y el código de líneas de PDF de Librarius, que tiene su propio repositorio público (`alfabeto.py`, `modelo.py`, `pdf_lineas.py`, `licencias.py`, `metadatos_modelo.py` y `corpus/comun.py`): se coloca dentro de la carpeta `ia/` de Librarius, como `ia/versus/`. Las rutas de los datos se leen de variables de entorno (`LIBRARIUS_DATOS`, `FOTOS_OBJETOS`). Los nombres D y EL del código son los de los entrenamientos internos; las versiones publicadas llevan nombre con V.

## Licencia
[Licencia de Código Fuente y Modelos de Mini Cookies 1.3](LICENSE.md). El código se puede leer y estudiar; **los modelos solo se pueden usar dentro de las herramientas de minicookies.net**. Para pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

La licencia es la misma del sitio; sus menciones a `vendor/` y `creditos.html` se refieren al repositorio [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) y a los [créditos del sitio](https://www.minicookies.net/creditos). Este repositorio no incluye código de terceros: las librerías que usa (PyTorch, ONNX y otras) se instalan aparte, cada una con su licencia.

Este repositorio no acepta contribuciones: los *pull requests* se cierran sin revisarlos. Para avisar de un error o pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

© 2026 Daniels Torres Solano (Mini Cookies). Todos los derechos reservados.

---

## English
**Versus** finds the text lines of a page, with their slant, so **Librarius** can read them. It is part of Mini Cookies' text recognition (OCR) and runs fully inside the browser. Version on the site: **Versus Phone V4** (the model is in [`modelo/versus-phone-v4.onnx`](modelo/versus-phone-v4.onnx), 2.0 MB, SHA-256 `98e6c0a90aa53a3c6cad0cba7d76250e0e53e48bb29972f553e46d1dfe71c64b`, with the author data and the license inside the file in `metadata_props`; it may only be used inside the tools of minicookies.net).

- Small U-Net, 508,577 parameters, trained from scratch on digital PDF pages with exact line boxes, rendered at several scales, rotated, slanted and with simulated scanner defects, dark backgrounds and text over photos; Versus Phone V4 also learned from 770 scanned pages of 89 public domain works published up to 1870, whose lines were marked by our own models, and its weights are the average of two of our own training runs.
- Sources and licenses are in the [site credits](https://www.minicookies.net/en/creditos).
- The page reader straightens each line, reads it with Librarius, decides the page orientation by vote and orders the reading by columns (X-Y cut).
- Character error rate (with Librarius Phone V5): 4.20 % on 300 scanned Latin-script pages (4.23 % with Versus Phone V3); Cyrillic, with Librarius Phone C V2: 7.29 % on 111 pages (8.32 % with V3). Text printed over a photo: 12.38 % on 40 pages (13.07 % with V3).
- Depends on the Librarius code (its own public repository). License: [Mini Cookies Source Code and Models License 1.3](LICENSE.md) (source-available).
- The license is the same as the site's; its references to `vendor/` and `creditos.html` point to the [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) repository and the [site credits](https://www.minicookies.net/en/creditos). This repository includes no third-party code: the libraries it uses (PyTorch, ONNX and others) are installed separately, each under its own license.
- This repository does not accept contributions: pull requests are closed without review. To report a bug or ask for a permission: [minicookies.net/contacto](https://www.minicookies.net/en/contacto).
