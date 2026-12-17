# Monitor de Abeja Reina

Detección acústica de colmenas sin reina en el Valle Inferior del Río Chubut (VIRCh).
Trabajo Final de la Licenciatura en Ciencia de Datos, Universidad Gran Rosario.

![Códigos QR: app, página web y repositorio](docs/figuras/qr_monitor_abeja_reina.png)

| | Enlace |
|---|---|
| Aplicación Android (última versión) | [descargas/monitor-abeja-reina.apk](https://github.com/coyotetw/QueenDetect/raw/main/descargas/monitor-abeja-reina.apk) |
| Página web | <https://monitor-abeja-reina.streamlit.app/> |
| Trabajo final (versión breve) | [Word](informe/Trabajo%20Final%20-%20Monitor%20de%20Abeja%20Reina%20%28versi%C3%B3n%20breve%29.docx) · [PDF](informe/Trabajo%20Final%20-%20Monitor%20de%20Abeja%20Reina%20%28versi%C3%B3n%20breve%29.pdf) |
| Recorrido del trabajo | [Word](informe/Recorrido%20del%20trabajo%20-%20Monitor%20de%20Abeja%20Reina.docx) · [PDF](informe/Recorrido%20del%20trabajo%20-%20Monitor%20de%20Abeja%20Reina.pdf) |
| **Informe final** | [Word](informe/Informe%20final%20-%20Monitor%20de%20Abeja%20Reina.docx) · [PDF](informe/Informe%20final%20-%20Monitor%20de%20Abeja%20Reina.pdf) |

## Las cuatro versiones del modelo

| Versión | Datos | Resultado con colmenas que el modelo no vio |
|---|---|---|
| 1 · Primer notebook | BeeAudio, 4 colmenas de California | No se medía; en el valle da alerta en 21 de 49 colmenas con reina |
| 2 · California corregida | BeeAudio, 963 grabaciones | AUROC 0,39 en California; en el valle, 7 falsas alarmas en 49 |
| 3 · Modelo del valle | 130 audios del valle (51 colmenas, 4 sin reina), todavía con segundos de voz | AUROC 0,85; detecta 3 de 4 colmenas sin reina, 6 falsas alarmas en 49 |
| 4 · Valle sin voz (la que usan la app y la web) | 130 audios del valle sin voz en ningún tramo (16/12) | AUROC 0,82; detecta 4 de 4 colmenas sin reina, 19 falsas alarmas en 49 |

## Presentación

| Presentación | PowerPoint | PDF |
|---|---|---|
| Primera presentación (14/12): 13 diapositivas, con notas del orador | [pptx](informe/Presentaci%C3%B3n%20-%20Monitor%20de%20Abeja%20Reina.pptx) | [pdf](informe/Presentaci%C3%B3n%20-%20Monitor%20de%20Abeja%20Reina.pdf) |
| Presentación para la defensa (17/12): de menos a más, 27 diapositivas y un anexo, con notas del orador | [pptx](informe/Presentaci%C3%B3n%20-%20Monitor%20de%20Abeja%20Reina%20%28defensa%29.pptx) | [pdf](informe/Presentaci%C3%B3n%20-%20Monitor%20de%20Abeja%20Reina%20%28defensa%29.pdf) |

## Guía de los notebooks

[Word](informe/Gu%C3%ADa%20de%20los%20notebooks%20-%20Monitor%20de%20Abeja%20Reina.docx) · [PDF](informe/Gu%C3%ADa%20de%20los%20notebooks%20-%20Monitor%20de%20Abeja%20Reina.pdf) · qué hace cada notebook paso a paso, por qué cambió de una versión a otra y cómo se fueron armando los informes.

## Contenido

| Carpeta | Qué hay |
|---|---|
| `streamlit_app.py` | Página web (Streamlit Cloud la ejecuta desde la raíz) |
| `informe/` | El trabajo final (versión breve), el informe final, el recorrido del trabajo, las dos presentaciones (la primera y la de la defensa) y la guía de los notebooks |
| `notebooks/` | Notebooks separados por versión: `version1_primer_notebook`, `version2_california_corregida` y `version3_modelo_del_valle` (ya ejecutado). Ver `notebooks/README.md` |
| `src/` | Código: características acústicas, modelos, entrenamiento de la Versión 3, figuras y experimentos |
| `colab/` | Entrenamiento del modelo de referencia (California) en Google Colab |
| `app/` | Aplicación Android (Capacitor): `app/www` es la app y `app/android` el proyecto |
| `descargas/` | APK de la última versión de la app |
| `data/` | Etiquetas del valle, planilla del dataset de 130 audios, características de cada toma y resultados |
| `docs/` | Notas de método, figuras y audios ilustrativos |
| `models/` | Modelo de la Versión 1 |

Los audios originales no están en el repositorio por su tamaño. La planilla
`data/sintetico/v2_2026-12-13/metadatos.csv` tiene las 49 características de cada uno de los 130 audios.

## Cómo reproducir

```
pip install -r requirements_completo.txt
python src/sintetizar.py            # arma el set de 130 audios a partir de las grabaciones
python src/entrenar_version3.py     # entrena y valida la Versión 3, exporta app/www/modelos/modelo_virch.json
python src/experimento_sintetico.py # compara regresión logística, Random Forest, XGBoost y red neuronal
python src/comparar_evolucion.py    # aplica las tres versiones a los mismos audios
streamlit run streamlit_app.py
```
