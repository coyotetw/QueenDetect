"""Colmena Reina en la web: mismas funciones que la app del celular, más la comparación de la investigación.

Uso (desde la carpeta del proyecto):
    .venv\\Scripts\\streamlit run web\\streamlit_app.py
"""
import hashlib
import json
import sys
import tempfile
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import bee_features as bf  # noqa: E402
import nucleo as nu  # noqa: E402

st.set_page_config(page_title="Colmena Reina", page_icon=":material/hive:", layout="wide")

PROCESADOS = nu.RAIZ / "data" / "processed"
FIG_EVOLUCION = nu.RAIZ / "docs" / "figuras" / "evolucion_modelos.png"


# ---------------------------------------------------------------- datos y modelos (en caché)
@st.cache_resource
def modelo_referencia():
    return nu.cargar_json("modelo_referencia.json")


@st.cache_data
def tomas_del_valle(_version):
    return nu.leer_tomas()


@st.cache_data(max_entries=200)
def evaluar_bytes(contenido, nombre, perfil_json):
    """Evalúa un audio subido con todos los modelos. Se cachea por contenido."""
    perfil = json.loads(perfil_json) if perfil_json else None
    with tempfile.TemporaryDirectory() as d:
        ruta = Path(d) / ("audio" + Path(nombre).suffix.lower())
        ruta.write_bytes(contenido)
        ev = nu.evaluar(ruta, perfil=perfil, referencia=modelo_referencia())
    return ev


@st.cache_data
def huellas(_version):
    return nu.huellas_conocidas(nu.leer_tomas())


def version_tomas():
    """Cambia cuando se agregan o quitan tomas, para refrescar la caché."""
    return tuple(sorted(p.name for p in nu.TOMAS.glob("*.json")))


def espectrograma(x):
    S = bf_espectro(x)
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.imshow(S, origin="lower", aspect="auto", cmap="magma", extent=[0, len(x) / bf.SR, 0, 2000])
    for f in (250, 500, 1000, 1500):
        ax.axhline(f, color="white", lw=0.4, alpha=0.4)
    ax.set_xlabel("segundos")
    ax.set_ylabel("Hz")
    fig.tight_layout()
    return fig


def bf_espectro(x, n_fft=1024, hop=512):
    x = np.asarray(x, float)[: bf.SR * 30]
    n = 1 + (len(x) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    P = np.abs(np.fft.rfft(x[idx] * np.hanning(n_fft), axis=1)) ** 2
    k = int(2000 / (bf.SR / n_fft))
    return 10 * np.log10(P[:, :k].T + 1e-12)


# ---------------------------------------------------------------- encabezado
st.title(":material/hive: Colmena Reina")
st.caption("Detección acústica de colmenas sin reina · Valle Inferior del Río Chubut · Trabajo Final, "
           "Licenciatura en Ciencia de Datos, Universidad Gran Rosario")

seccion = st.segmented_control(
    "Sección", ["Evolución de la investigación", "Analizar audios", "Dataset y modelo del valle"],
    default="Analizar audios", required=True, key="seccion", label_visibility="collapsed")

regs = tomas_del_valle(version_tomas())
perfil_actual, tabla_perfil = nu.armar_perfil(regs)

# ================================================================ 1. evolución
if seccion == "Evolución de la investigación":
    st.header("Cómo evolucionó la investigación")
    st.markdown("Cuatro enfoques sobre la misma pregunta: **¿se puede saber por el sonido si una colmena perdió la reina?**")
    ev = pd.DataFrame(nu.EVOLUCION).rename(columns={
        "trabajo": "Trabajo", "datos": "Datos", "modelo": "Modelo", "particion": "Cómo se evaluó",
        "reportaba": "Qué reportaba", "errores": "Problemas", "colmena_no_vista": "Con una colmena que no vio"})
    st.table(ev.set_index("Trabajo").T)

    st.subheader("Los mismos audios con cada modelo")
    res_path = PROCESADOS / "evolucion_resumen.json"
    if res_path.exists():
        res = json.loads(res_path.read_text(encoding="utf-8"))
        p = res["puesto_colmena_sin_reina_del_valle"]
        lugares = lambda c: ", ".join(str(v) for v in sorted(p[c].values()))
        ayuda = (f"Lugar de cada colmena sin reina al ordenar las {p['de']} colmenas del valle de más a menos 'sin reina'. "
                 f"1 = la primera. Si el modelo funcionara, las {len(p['p_trabajo1'])} estarían en los primeros lugares.")
        with st.container(horizontal=True):
            st.metric("Trabajo 1: lugares de las colmenas sin reina", f"{lugares('p_trabajo1')} de {p['de']}", border=True, help=ayuda)
            st.metric("Trabajo 2: lugares de las colmenas sin reina", f"{lugares('p_trabajo2')} de {p['de']}", border=True, help=ayuda)
            st.metric("Modelo del valle: lugares de las colmenas sin reina", f"{lugares('percentil_valle')} de {p['de']}", border=True, help=ayuda)
            st.metric("Falsas alarmas en colmenas con reina (T1 / T2 / valle)",
                      f"{res['Valle con reina']['p_trabajo1']['alertas']} / {res['Valle con reina']['p_trabajo2']['alertas']} / "
                      f"{res['Valle con reina']['percentil_valle']['alertas']}", border=True,
                      help=f"Sobre {res['Valle con reina']['n']} tomas de colmenas con reina del valle.")
        if FIG_EVOLUCION.exists():
            st.image(str(FIG_EVOLUCION), alt="Puntajes de los tres modelos para las tomas del valle y los audios de California. "
                     "Ningún modelo pone a las tres colmenas sin reina del valle por encima de las que tienen reina.")
        s = res["simuladas"]
        st.warning(
            f"Si los diez audios de California se cargan como si fueran colmenas sin reina del valle, el clasificador "
            f"'aprende' con AUROC {s['auroc_colmena_no_vista']:.2f}, pero lo que separa es **California de Chubut**, no la reina. "
            "Por eso la web y la app marcan como *simulados* los archivos que dicen 'Simulada' y no los usan para el modelo real.",
            title="Prueba con colmenas simuladas")
        st.info(
            "**Detector YAMNet (Kaggle).** El autor no publicó el modelo entrenado, así que no se puede aplicar a estos audios. "
            "Reportó AUROC 0,97 con partición al azar, el mismo escenario donde un modelo sin audio llega a 0,999.",
            title="Por qué no aparece el Trabajo 3 en el gráfico")
        pred = PROCESADOS / "evolucion_predicciones.csv"
        if pred.exists():
            with st.expander("Ver el puntaje de cada audio"):
                st.dataframe(pd.read_csv(pred), hide_index=True, column_config={
                    c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.2f")
                    for c in ("p_trabajo1", "p_trabajo2", "percentil_valle")})
    else:
        st.info("Todavía no se corrió la comparación: `python src/comparar_evolucion.py`.")

# ================================================================ 2. analizar audios
elif seccion == "Analizar audios":
    st.header("Analizar varios audios")
    st.markdown("Subí uno o varios audios. La colmena y si tiene reina se leen del **nombre del archivo**, por ejemplo "
                "`Colmena 10 Sin Reina.wav` o `colmena_3_con_reina.wav`. Podés corregirlos en la tabla.")
    archivos = st.file_uploader("Audios de colmenas (WAV, MP3, M4A, FLAC u OGG)", type=["wav", "mp3", "m4a", "flac", "ogg"],
                                accept_multiple_files=True, key="archivos")
    if archivos:
        filas = []
        for a in archivos:
            n = nu.leer_nombre(a.name)
            filas.append({"archivo": a.name, "colmena": n["colmena"], "reina": {"sin": "Sin reina", "con": "Con reina"}.get(n["reina"]),
                          "simulada": n["simulada"]})
        tabla = st.data_editor(
            pd.DataFrame(filas), hide_index=True, key="etiquetas", disabled=["archivo", "simulada"],
            column_config={
                "archivo": st.column_config.TextColumn("Archivo"),
                "colmena": st.column_config.NumberColumn("Colmena", min_value=1, max_value=9999, step=1, required=True),
                "reina": st.column_config.SelectboxColumn("Reina", options=["Con reina", "Sin reina"], required=True),
                "simulada": st.column_config.CheckboxColumn("Simulada", help="El nombre dice 'Simulada': no se usa para el modelo real."),
            })
        faltan = tabla[tabla.colmena.isna() | tabla.reina.isna()]
        if len(faltan):
            st.warning(f"Completá la colmena y la reina de: {', '.join(faltan.archivo)}.", title="Faltan datos")

        perfil_json = json.dumps(perfil_actual) if perfil_actual else None
        resultados = []
        barra = st.progress(0.0, text="Analizando…")
        for i, a in enumerate(archivos):
            barra.progress((i + 1) / len(archivos), text=f"Analizando {a.name}")
            try:
                ev = evaluar_bytes(a.getvalue(), a.name, perfil_json)
            except Exception as e:  # noqa: BLE001
                st.error(f"{a.name}: no se pudo leer ({e}).")
                continue
            resultados.append((a, ev))
        barra.empty()

        umbral2 = modelo_referencia()["umbral"]
        res = pd.DataFrame([{
            "archivo": a.name, "duracion_s": ev["duracion_s"],
            "calidad": "OK" if not ev["calidad"] else "; ".join(ev["calidad"]),
            "p_trabajo1": ev["p_trabajo1"], "p_trabajo2": ev["p_trabajo2"],
            "rareza_valle": ev.get("percentil_valle"),
            "fuera_de_dominio": round(ev["ood_trabajo2"]),
        } for a, ev in resultados])
        if len(res):
            st.subheader("Resultados")
            st.dataframe(res, hide_index=True, column_config={
                "archivo": "Archivo", "duracion_s": st.column_config.NumberColumn("Duración (s)", format="%.0f"),
                "calidad": "Calidad",
                "p_trabajo1": st.column_config.ProgressColumn("Trabajo 1: P(sin reina)", min_value=0, max_value=1, format="%.2f",
                                                              help=f"Notebook original. Alerta desde {nu.UMBRAL_ORIGINAL:.2f}."),
                "p_trabajo2": st.column_config.ProgressColumn("Trabajo 2: P(sin reina)", min_value=0, max_value=1, format="%.2f",
                                                              help=f"Modelo de California corregido (el del celular). Alerta desde {umbral2:.2f}."),
                "rareza_valle": st.column_config.ProgressColumn("Valle: qué tan distinta suena", min_value=0, max_value=1, format="%.2f",
                                                                help=f"Percentil frente a las colmenas con reina del VIRCh. Alerta desde {nu.UMBRAL_PERFIL:.2f}."),
                "fuera_de_dominio": st.column_config.NumberColumn("% fuera de California", format="%d %%",
                                                                  help="Medidas fuera de lo que vio el modelo de California. Más de 20 %: no confiable."),
            })
            st.caption("Ninguno de estos puntajes es un diagnóstico. El modelo de California, con colmenas que no conoce, acierta "
                       "como tirar una moneda; el del valle avisa si la colmena suena distinta a lo normal, por la reina o por otra causa.")

            elegido = st.selectbox("Ver espectrograma de", [a.name for a, _ in resultados], key="espectro")
            x = next(ev["x"] for a, ev in resultados if a.name == elegido)
            fig = espectrograma(x)
            st.pyplot(fig, alt=f"Espectrograma de los primeros 30 segundos de {elegido}, de 0 a 2.000 Hz.")
            plt.close(fig)

            st.subheader("Sumar al dataset del valle")
            etq = tabla.drop_duplicates("archivo").set_index("archivo")
            reales = [(a, ev, etq.loc[a.name]) for a, ev in resultados]
            st.markdown("Se guardan con el mismo formato que las tomas del celular. Las tomas **simuladas** se guardan marcadas "
                        "y no entran al modelo real.")
            if st.button("Agregar al dataset del valle", icon=":material/add:", type="primary", key="agregar",
                         disabled=bool(len(faltan))):
                existentes = huellas(version_tomas())
                apiario = f"Web{date.today():%Y%m%d}"
                agregadas, repetidas = 0, []
                for a, ev, fila in reales:
                    huella = hashlib.md5(a.getvalue()).hexdigest()
                    if huella in existentes:
                        repetidas.append(a.name)
                        continue
                    nu.guardar_toma(ev["x"], a.name, apiario, int(fila.colmena), "sin" if fila.reina == "Sin reina" else "con",
                                    simulada=bool(fila.simulada), hash_archivo=huella)
                    existentes.add(huella)
                    agregadas += 1
                tomas_del_valle.clear()
                huellas.clear()
                st.success(f"{agregadas} {'toma agregada' if agregadas == 1 else 'tomas agregadas'} al apiario {apiario}.", title="Listo")
                if repetidas:
                    st.info("Ya estaban en el dataset y no se repitieron: " + ", ".join(repetidas))
    else:
        st.info("Esperando audios. Podés subir varios a la vez.")

# ================================================================ 3. dataset y modelo del valle
else:
    st.header("Dataset y modelo del valle")
    tomas = pd.DataFrame([{
        "apiario": r["apiario"], "colmena": r["colmena"],
        "reina": "sin" if r["estado"] in nu.SIN_REINA else "con" if r["estado"] == "con_reina" else r["estado"],
        "simulada": bool(r.get("simulada")), "calidad_ok": bool(r.get("qc_ok")),
        "origen": "web" if str(r.get("origen", "")).startswith("carga_web") else "importada/app",
    } for r in regs])
    reales = tomas[~tomas.simulada & tomas.calidad_ok]
    col = reales.drop_duplicates(["apiario", "colmena"])
    with st.container(horizontal=True):
        st.metric("Tomas", len(tomas), border=True)
        st.metric("Colmenas con reina", int((col.reina == "con").sum()), border=True, help="Meta: 20")
        st.metric("Colmenas sin reina", int((col.reina == "sin").sum()), border=True, help="Meta: 20")
        st.metric("Tomas simuladas (no entran)", int(tomas.simulada.sum()), border=True)
    st.progress(min(1.0, (col.reina == "sin").sum() / 20), text=f"Colmenas sin reina: {int((col.reina == 'sin').sum())} de 20")

    incluir = st.toggle("Incluir tomas simuladas (solo para demostrar el problema)", key="incluir_sim")
    perfil, tabla_p = nu.armar_perfil(regs, incluir_simuladas=incluir)
    clf = nu.clasificador_valle(regs, incluir_simuladas=incluir)

    st.subheader("Clasificador con y sin reina")
    if clf["auroc"] is None:
        st.info(f"Hacen falta al menos 3 colmenas sin reina para entrenarlo y validarlo dejando colmenas afuera. "
                f"Hay {clf['n']['sin']}.", title="Todavía no se puede entrenar")
    else:
        st.metric("AUROC con colmena no vista", f"{clf['auroc']:.2f}", border=True,
                  help=f"{clf['n']['con']} colmenas con reina y {clf['n']['sin']} sin reina; cada colmena se predice sin haberla visto.")
        if incluir:
            st.warning("Este número incluye audios simulados de otro lugar: mide la diferencia de origen, no la reina.",
                       title="Resultado engañoso")

    st.subheader("Perfil de colmenas con reina")
    if perfil is None:
        st.info("Hacen falta al menos 10 colmenas con reina.")
    else:
        tp = pd.DataFrame(tabla_p).sort_values("distancia", ascending=False)
        st.dataframe(tp, hide_index=True, column_config={
            "percentil": st.column_config.ProgressColumn("Qué tan distinta suena", min_value=0, max_value=1, format="%.2f"),
            "distancia": st.column_config.NumberColumn("Distancia al perfil", format="%.2f")})
        with st.container(horizontal=True):
            st.download_button("Descargar modelo para el celular", json.dumps(perfil, ensure_ascii=False),
                               file_name="modelo_virch.json", mime="application/json", icon=":material/download:",
                               disabled=incluir, key="bajar_perfil")
            if st.button("Usarlo en la app (app/www/modelos)", icon=":material/save:", disabled=incluir, key="guardar_perfil"):
                (nu.MODELOS / "modelo_virch.json").write_text(json.dumps(perfil, ensure_ascii=False), encoding="utf-8")
                st.success("Guardado. Entra en la próxima versión de la app; en el celular se instala desde Modelos.")

    st.subheader("Tomas")
    st.dataframe(tomas, hide_index=True)
    st.download_button("Descargar planilla (CSV)", tomas.to_csv(index=False).encode("utf-8-sig"),
                       file_name="tomas_virch.csv", mime="text/csv", icon=":material/table:", key="bajar_csv")
    web = [r for r in regs if str(r.get("origen", "")).startswith("carga_web")]
    if web:
        with st.expander(f"Quitar las {len(web)} tomas cargadas desde la web"):
            if st.button("Quitar tomas cargadas desde la web", icon=":material/delete:", key="quitar_web"):
                for r in web:
                    for ext in ("json", "wav"):
                        (nu.TOMAS / f"{r['id']}.{ext}").unlink(missing_ok=True)
                tomas_del_valle.clear()
                st.rerun()
