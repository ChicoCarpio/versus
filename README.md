# Versus

**Versus** (latín: renglón, línea de escritura) encuentra las líneas de texto de una página, con su inclinación, para que **Librarius** las lea. Es parte del reconocimiento de texto (OCR) de [Mini Cookies](https://www.minicookies.net), en las herramientas de OCR de PDF e imágenes escaneadas y en el OCR de Flujos, y corre en el navegador: la página no sale de la computadora. Cómo funciona: [guía de Versus](https://www.minicookies.net/guias/versus-detector-de-lineas).

Versión en el sitio: **Versus Phone V3** (unos 2 MB). El archivo del modelo no está en este repositorio por ahora; se usa desde las herramientas del sitio.

## Cómo es
- **Detector** (`modelo_versus.py`): U-Net pequeña de 508.577 parámetros, entrenada desde cero, sin pesos de terceros. Entra una página en gris y sale un mapa de la banda central de cada línea, a media resolución. Cada mancha es una línea, y su eje da el ángulo, sin límite de inclinación.
- **Lector de página** (`leer_pagina.py`): recorta cada línea enderezada y la lee con Librarius; decide la orientación de la página (0°, 90°, 180° o 270°) por votación, la endereza, vuelve a detectar y ordena la lectura por columnas (corte X-Y). Una línea de letra clara sobre fondo oscuro se invierte antes de leerla.
- **Entrenamiento** (`entrenar-versus.py`, `paginas.py`, `preparar-paginas.py`): páginas de PDF digitales con las cajas exactas de sus líneas, dibujadas al vuelo a varias escalas, giradas 90°, 180° o 270°, inclinadas hasta 15° y con defectos de escáner simulados. En un 35 % de los ejemplos cambia la polaridad (página oscura, o franjas, recuadros y columnas oscuras), y en otro 25 % la letra va sobre una foto.
- La versión publicada usó además material con licencia CC BY-SA, que figura en los [créditos del sitio](https://www.minicookies.net/creditos); la próxima se entrena sin él.
- Las páginas y las fotos no se publican en este repositorio.

## Resultados
Tasa de error por carácter del OCR del sitio (Versus Phone V3 con Librarius Phone V4), en 40 páginas escaneadas reales de Wikisource: 5,76 % en las páginas originales (con las versiones anteriores, 5,99 %). El texto impreso sobre una foto bajó de 25,48 % a 15,65 %.

## Dependencia de Librarius
Versus usa el alfabeto, la red y el código de líneas de PDF de Librarius, que tiene su propio repositorio público (`alfabeto.py`, `modelo.py`, `pdf_lineas.py`, `licencias.py`, `metadatos_modelo.py` y `corpus/comun.py`): se coloca dentro de la carpeta `ia/` de Librarius, como `ia/versus/`. Las rutas de los datos se leen de variables de entorno (`LIBRARIUS_DATOS`, `FOTOS_OBJETOS`). Los nombres D y EL del código son los de los entrenamientos internos; las versiones publicadas llevan nombre con V.

## Licencia
[Licencia de Código Fuente y Modelos de Mini Cookies 1.2](LICENSE.md). El código se puede leer y estudiar; **los modelos solo se pueden usar dentro de las herramientas de minicookies.net**. Para pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

La licencia es la misma del sitio; sus menciones a `vendor/` y `creditos.html` se refieren al repositorio [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) y a los [créditos del sitio](https://www.minicookies.net/creditos). Este repositorio no incluye código de terceros: las librerías que usa (PyTorch, ONNX y otras) se instalan aparte, cada una con su licencia.

Este repositorio no acepta contribuciones: los *pull requests* se cierran sin revisarlos. Para avisar de un error o pedir un permiso: [minicookies.net/contacto](https://www.minicookies.net/contacto).

© 2026 Daniels Torres Solano (Mini Cookies). Todos los derechos reservados.

---

## English
**Versus** finds the text lines of a page, with their slant, so **Librarius** can read them. It is part of Mini Cookies' text recognition (OCR) and runs fully inside the browser. Version on the site: **Versus Phone V3** (the model file is not in this repository for now).

- Small U-Net, 508,577 parameters, trained from scratch on digital PDF pages with exact line boxes, rendered at several scales, rotated, slanted and with simulated scanner defects, dark backgrounds and text over photos.
- The published version also used CC BY-SA material, listed in the [site credits](https://www.minicookies.net/en/creditos); the next one is trained without it.
- The page reader straightens each line, reads it with Librarius, decides the page orientation by vote and orders the reading by columns (X-Y cut).
- Character error rate on 40 real scanned Wikisource pages (with Librarius Phone V4): 5.76 %.
- Depends on the Librarius code (its own public repository). License: [Mini Cookies Source Code and Models License 1.2](LICENSE.md) (source-available).
- The license is the same as the site's; its references to `vendor/` and `creditos.html` point to the [MiniCookies-Home](https://github.com/ChicoCarpio/MiniCookies-Home) repository and the [site credits](https://www.minicookies.net/en/creditos). This repository includes no third-party code: the libraries it uses (PyTorch, ONNX and others) are installed separately, each under its own license.
- This repository does not accept contributions: pull requests are closed without review. To report a bug or ask for a permission: [minicookies.net/contacto](https://www.minicookies.net/en/contacto).
