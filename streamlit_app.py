"""Monitor de Abeja Reina en la web: mismas funciones que la app del celular, más la comparación de la investigación.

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

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import bee_features as bf  # noqa: E402
import nucleo as nu  # noqa: E402
import diseno_web as dw  # noqa: E402
import simulacion_colmena as sim  # noqa: E402

st.set_page_config(page_title=dw.NOMBRE, page_icon=str(nu.RAIZ / "app" / "www" / "img" / "icono.svg"), layout="wide")

PROCESADOS = nu.RAIZ / "data" / "processed"
FIG_EVOLUCION = nu.RAIZ / "docs" / "figuras" / "evolucion_modelos.png"


# ---------------------------------------------------------------- datos y modelos (en caché)
@st.cache_resource
def modelo_referencia():
    return nu.cargar_json("modelo_referencia.json")


@st.cache_resource
def modelo_version3():
    m = nu.cargar_json("modelo_virch.json")
    return m if m and "arboles" in m else None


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
        ev = nu.evaluar(ruta, perfil=perfil, referencia=modelo_referencia(), version3=modelo_version3())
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
st.html(dw.cabecera("Detección acústica de colmenas sin reina · Valle Inferior del Río Chubut"))

SECCIONES = ["¿Cómo suena una colmena?", "Analizar audios", "Versiones del modelo", "Dataset del valle"]
seccion = st.segmented_control("Sección", SECCIONES, default=SECCIONES[0], required=True, key="seccion",
                               label_visibility="collapsed")

regs = tomas_del_valle(version_tomas())
perfil_actual, tabla_perfil = nu.armar_perfil(regs)

# ================================================================ 0. introducción
@st.cache_data(max_entries=50)
def simular(aleteo, abejas, sin_reina):
    return sim.colmena(aleteo=aleteo, abejas=abejas, sin_reina=sin_reina, segundos=6)


def figura_simulada(y):
    S = sim.espectrograma_db(y)
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=-45, vmax=0, extent=[0, len(y) / sim.SR, 0, 1000])
    for f0, f1, c, et in ((180, 285, "#4FC3F7", "180–285 Hz «rugido»"), (300, 500, "#9CCC65", "300–500 Hz zumbido estable")):
        ax.axhline(f0, color=c, lw=0.9, ls="--"); ax.axhline(f1, color=c, lw=0.9, ls="--")
        ax.text(0.08, f1 - 25, et, color="white", fontsize=8, va="top", bbox=dict(facecolor="#1F1A14", alpha=.75, edgecolor=c, boxstyle="round,pad=0.25"))
    ax.set_xlabel("segundos"); ax.set_ylabel("Hz (veces por segundo)")
    fig.tight_layout()
    return fig


if seccion == "¿Cómo suena una colmena?":
    st.header("¿Cómo suena una colmena?")
    st.markdown(
        "Un **hertz (Hz)** es *una vez por segundo*. Una abeja obrera bate las alas unas **230 a 250 veces por segundo**: "
        "por eso su aleteo suena a unos **250 Hz**, y ese es el «tono» del zumbido. El aleteo no es un tono puro: también suena "
        "más débil al doble y al triple (**500 y 750 Hz**), que se llaman *armónicos*. Una colmena es la suma de miles de abejas "
        "aleteando casi al mismo ritmo.")
    with st.container(horizontal=True):
        st.metric("1 Hz", "1 vez por segundo", border=True)
        st.metric("Aleteo de una obrera", "≈ 250 Hz", border=True)
        st.metric("Armónicos", "500 y 750 Hz", border=True)
    st.markdown("**Lo que describe la literatura**")
    st.table(pd.DataFrame({
        "Estado": ["Con reina", "Sin reina, primeras horas («rugido»)", "Sin reina, días después («lamento»)"],
        "Banda": ["≈ 300–500 Hz y el tono base de ≈ 250 Hz", "≈ 225–285 Hz", "≈ 180–225 Hz"],
        "Cómo suena": ["Zumbido estable, parejo en volumen y tono", "Más fuerte y desordenado, el volumen sube y baja",
                       "Un tono más grave y quejoso"]}).set_index("Estado"))

    with st.container(border=True):
        st.subheader("Probá vos: armá tu colmena")
        c1, c2, c3 = st.columns([1.2, 1.2, 1])
        aleteo = c1.slider("Velocidad del aleteo (Hz)", 150, 350, 250, 10, help="Cuántas veces por segundo bate las alas cada abeja.")
        abejas = c2.slider("Cantidad de abejas", 1, 300, 120, help="Con una sola abeja se oye un tono; con muchas, el zumbido de la colmena.")
        sin_reina = c3.toggle("Colmena sin reina", help="Simula el «rugido»: frecuencias más desordenadas y volumen que sube y baja.")
        y = simular(aleteo, abejas, sin_reina)
        st.audio(y, sample_rate=sim.SR)
        st.pyplot(figura_simulada(y), clear_figure=True)
        st.caption("Espectrograma: el tiempo va a la derecha y la frecuencia hacia arriba; lo más claro tiene más energía. "
                   "Con reina se ven franjas limpias en el aleteo y sus armónicos; sin reina se desordenan y se engrosan cerca de 180–285 Hz.")
    st.warning("Esto es una **simulación ilustrativa** de lo que dice la literatura, no una grabación. En las grabaciones del valle "
               "ese patrón no aparece tan claro: el apiario, el teléfono y los golpes pesan más que la reina.", icon=":material/science:")
    fig_real = nu.RAIZ / "docs" / "figuras" / "espectrograma_simulado_vs_real.png"
    if fig_real.exists():
        st.image(str(fig_real), caption="Arriba, simulado; abajo, la colmena 18 (con reina) y la 19 (sin reina) de la chacra 230, "
                 "grabadas el mismo día con el mismo teléfono.")

# ================================================================ 1. evolución
elif seccion == "Versiones del modelo":
    st.header("Cómo evolucionó el modelo: tres versiones")
    st.markdown("Tres versiones para la misma pregunta: **¿se puede saber por el sonido si una colmena perdió la reina?**")
    ev = pd.DataFrame(nu.EVOLUCION).rename(columns={
        "trabajo": "Versión", "datos": "Datos", "modelo": "Modelo", "particion": "Cómo se evaluó",
        "reportaba": "Qué reportaba", "errores": "Problemas", "colmena_no_vista": "Con una colmena que no vio"})
    st.table(ev.set_index("Versión").T)

    st.subheader("Los mismos audios con cada modelo")
    res_path = PROCESADOS / "evolucion_resumen.json"
    if res_path.exists():
        res = json.loads(res_path.read_text(encoding="utf-8"))
        p = res["puesto_colmena_sin_reina_del_valle"]
        lugares = lambda c: ", ".join(str(v) for v in sorted(p[c].values()))
        ayuda = (f"Lugar de cada colmena sin reina al ordenar las {p['de']} colmenas del valle de más a menos 'sin reina'. "
                 f"1 = la primera. Si el modelo funcionara, las {len(p['p_trabajo1'])} estarían en los primeros lugares.")
        with st.container(horizontal=True):
            st.metric("Versión 1: lugares de las colmenas sin reina", f"{lugares('p_trabajo1')} de {p['de']}", border=True, help=ayuda)
            st.metric("Versión 2: lugares de las colmenas sin reina", f"{lugares('p_trabajo2')} de {p['de']}", border=True, help=ayuda)
            st.metric("Versión 3: lugares de las colmenas sin reina", f"{lugares('p_version3')} de {p['de']}", border=True, help=ayuda)
            st.metric("Falsas alarmas en colmenas con reina (V1 / V2 / V3)",
                      f"{res['Valle con reina']['p_trabajo1']['alertas']} / {res['Valle con reina']['p_trabajo2']['alertas']} / "
                      f"{res['Valle con reina']['p_version3']['alertas']}", border=True,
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
        pred = PROCESADOS / "evolucion_predicciones.csv"
        if pred.exists():
            with st.expander("Ver el puntaje de cada audio"):
                st.dataframe(pd.read_csv(pred), hide_index=True, column_config={
                    c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.2f")
                    for c in ("p_trabajo1", "p_trabajo2", "p_version3")})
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
            "p_version3": ev.get("p_version3"),
            "fuera_de_dominio": round(ev["ood_trabajo2"]),
        } for a, ev in resultados])
        if len(res):
            st.subheader("Resultados")
            st.dataframe(res, hide_index=True, column_config={
                "archivo": "Archivo", "duracion_s": st.column_config.NumberColumn("Duración (s)", format="%.0f"),
                "calidad": "Calidad",
                "p_trabajo1": st.column_config.ProgressColumn("Versión 1: P(sin reina)", min_value=0, max_value=1, format="%.2f",
                                                              help=f"Primer notebook. Alerta desde {nu.UMBRAL_ORIGINAL:.2f}."),
                "p_trabajo2": st.column_config.ProgressColumn("Versión 2: P(sin reina)", min_value=0, max_value=1, format="%.2f",
                                                              help=f"Modelo de California corregido (el del celular). Alerta desde {umbral2:.2f}."),
                "p_version3": st.column_config.ProgressColumn("Versión 3 (valle): P(sin reina)", min_value=0, max_value=1, format="%.2f",
                                                              help="Modelo del valle. Alerta desde "
                                                                   f"{(modelo_version3() or {}).get('umbral', 0):.2f}."),
                "fuera_de_dominio": st.column_config.NumberColumn("% fuera de California", format="%d %%",
                                                                  help="Medidas fuera de lo que vio el modelo de California. Más de 20 %: no confiable."),
            })
            st.caption("Ninguno de estos puntajes es un diagnóstico. La Versión 3 se entrenó con colmenas del valle y es la más "
                       "confiable aquí, pero se validó con solo 3 colmenas sin reina: ante una alerta, revisar la colmena.")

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

st.html(dw.PIE)
