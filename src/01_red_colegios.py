#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
La red escolar de Bogotá: desempeño en Saber 11 frente a la geografía de la delincuencia.
Laura A. Pulecio Barbosa, Juan C. Quintero Vasquez - Universidad Nacional de Colombia.
"""

# %% Configuración

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
import networkx as nx
from shapely.geometry import box
from sklearn.neighbors import BallTree
from scipy import stats

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
sns.set_theme(style="whitegrid")

# Raíz del repositorio: funciona en Spyder (corriendo el archivo) y en Jupyter (desde notebooks/)
try:
    RAIZ = Path(__file__).resolve().parents[1]
except NameError:
    RAIZ = Path.cwd().parent if Path.cwd().name in ("notebooks", "src") else Path.cwd()
DATA = RAIZ / "data"
RUTA_ICFES = DATA / "Saber_11°_2020-2_20260922.csv"
RUTA_GEO = DATA / "colegios_bogota_georreferenciados.csv"
RUTA_LOCALIDADES = DATA / "loca" / "loca.shp"
CARPETA_RESULTADOS = RAIZ / "resultados" / "colegios"
CARPETA_FIGURAS = RAIZ / "figures" / "colegios"
CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
CARPETA_FIGURAS.mkdir(parents=True, exist_ok=True)

# Parámetros del modelo
RADIO_KM = 1.5
RADIO_TIERRA_KM = 6371.0
N_PERMUTACIONES = 999
SEMILLA = 42
rng = np.random.default_rng(SEMILLA)


def guardar(fig, nombre):
    fig.savefig(CARPETA_FIGURAS / f"{nombre}.png", dpi=200, bbox_inches="tight")
    fig.savefig(CARPETA_FIGURAS / f"{nombre}.pdf", bbox_inches="tight")


# %% 1. Carga y limpieza

icfes = pd.read_csv(
    RUTA_ICFES,
    usecols=[
        "COLE_COD_DANE_ESTABLECIMIENTO", "COLE_COD_DANE_SEDE",
        "COLE_NOMBRE_ESTABLECIMIENTO", "COLE_NATURALEZA", "COLE_JORNADA",
        "COLE_COD_MCPIO_UBICACION", "COLE_MCPIO_UBICACION", "PUNT_GLOBAL",
    ],
    dtype={"COLE_COD_DANE_ESTABLECIMIENTO": "string", "COLE_COD_DANE_SEDE": "string"},
    low_memory=False,
)
geo = pd.read_csv(RUTA_GEO, dtype={"COLE_COD_DANE_ESTABLECIMIENTO": "string"}, low_memory=False)
localidades = gpd.read_file(RUTA_LOCALIDADES)

print("ICFES:", icfes.shape, "| Geo:", geo.shape, "| Localidades:", localidades.shape)

icfes["COLE_COD_DANE_ESTABLECIMIENTO"] = icfes["COLE_COD_DANE_ESTABLECIMIENTO"].str.strip()
geo["COLE_COD_DANE_ESTABLECIMIENTO"] = geo["COLE_COD_DANE_ESTABLECIMIENTO"].str.strip()
icfes["COLE_COD_MCPIO_UBICACION"] = icfes["COLE_COD_MCPIO_UBICACION"].astype("string").str.strip()

icfes_bogota = icfes[icfes["COLE_COD_MCPIO_UBICACION"] == "11001"].copy()
icfes_bogota["PUNT_GLOBAL"] = pd.to_numeric(icfes_bogota["PUNT_GLOBAL"], errors="coerce")
icfes_bogota = icfes_bogota.dropna(
    subset=["COLE_COD_DANE_ESTABLECIMIENTO", "COLE_NATURALEZA", "PUNT_GLOBAL"]
)

print("Estudiantes en Bogotá:", len(icfes_bogota))
print("Establecimientos:", icfes_bogota["COLE_COD_DANE_ESTABLECIMIENTO"].nunique())

resumen_naturaleza = (
    icfes_bogota.groupby("COLE_NATURALEZA")
    .agg(
        ESTUDIANTES=("PUNT_GLOBAL", "size"),
        ESTABLECIMIENTOS=("COLE_COD_DANE_ESTABLECIMIENTO", "nunique"),
        PUNTAJE_PROMEDIO=("PUNT_GLOBAL", "mean"),
        PUNTAJE_MEDIANO=("PUNT_GLOBAL", "median"),
        DESVIACION=("PUNT_GLOBAL", "std"),
    )
    .reset_index()
)
display(resumen_naturaleza)


# %% 2. Base por establecimiento y georreferenciación

# Promedio institucional, ec. (2) del informe
colegios = (
    icfes_bogota.groupby("COLE_COD_DANE_ESTABLECIMIENTO")
    .agg(
        COLE_NOMBRE_ESTABLECIMIENTO=("COLE_NOMBRE_ESTABLECIMIENTO", "first"),
        COLE_NATURALEZA=("COLE_NATURALEZA", "first"),
        PUNT_GLOBAL=("PUNT_GLOBAL", "mean"),
        N_ESTUDIANTES=("PUNT_GLOBAL", "size"),
        N_SEDES=("COLE_COD_DANE_SEDE", "nunique"),
        N_JORNADAS=("COLE_JORNADA", "nunique"),
    )
    .reset_index()
)

geo_valido = geo[geo["ESTADO_ESPACIAL"] == "Valido (Geocodificado)"].copy()
geo_valido["LATITUD"] = pd.to_numeric(geo_valido["LATITUD"], errors="coerce")
geo_valido["LONGITUD"] = pd.to_numeric(geo_valido["LONGITUD"], errors="coerce")
geo_valido = geo_valido.dropna(subset=["LATITUD", "LONGITUD"])

if geo_valido["COLE_COD_DANE_ESTABLECIMIENTO"].duplicated().any():
    raise ValueError("Hay códigos DANE duplicados en la base geográfica.")

colegios_geo = colegios.merge(
    geo_valido[["COLE_COD_DANE_ESTABLECIMIENTO", "DIRECCION", "LATITUD", "LONGITUD"]],
    on="COLE_COD_DANE_ESTABLECIMIENTO",
    how="left",
    validate="one_to_one",
    indicator=True,
)
colegios_sin_geo = colegios_geo[colegios_geo["_merge"] == "left_only"].copy()
colegios_geo = colegios_geo[colegios_geo["_merge"] == "both"].drop(columns="_merge").copy()

print(f"Georreferenciados: {len(colegios_geo)} de {len(colegios)} "
      f"({len(colegios_geo) / len(colegios):.1%})")

top_20_colegios = (
    colegios.sort_values("PUNT_GLOBAL", ascending=False)
    [["COLE_COD_DANE_ESTABLECIMIENTO", "COLE_NOMBRE_ESTABLECIMIENTO", "COLE_NATURALEZA",
      "PUNT_GLOBAL", "N_ESTUDIANTES", "N_SEDES", "N_JORNADAS"]]
    .head(20)
    .reset_index(drop=True)
)
top_20_colegios.index += 1
display(top_20_colegios)


# %% 3. Asignación de localidad (unión espacial)

gdf_colegios = gpd.GeoDataFrame(
    colegios_geo,
    geometry=gpd.points_from_xy(colegios_geo["LONGITUD"], colegios_geo["LATITUD"]),
    crs="EPSG:4326",
)

if localidades.crs is None:
    raise ValueError("El shapefile de localidades no tiene CRS definido.")

# Se recorta Sumapaz (rural) para quedarse con las 19 localidades urbanas
localidades = localidades.to_crs("EPSG:4326")
localidades = localidades.clip(gpd.GeoDataFrame(geometry=[box(-180, 4.45, 180, 90)], crs="EPSG:4326"))
localidades = localidades[["LocNombre", "geometry"]].copy()

gdf_colegios = (
    gpd.sjoin(gdf_colegios, localidades, how="left", predicate="within")
    .drop(columns=["index_right"], errors="ignore")
    .rename(columns={"LocNombre": "LOCALIDAD"})
)
print("Sin localidad asignada:", gdf_colegios["LOCALIDAD"].isna().sum())

# Promedio por localidad ponderado por estudiantes, no promedio de promedios
icfes_localidad = icfes_bogota.merge(
    gdf_colegios[["COLE_COD_DANE_ESTABLECIMIENTO", "LOCALIDAD"]].drop_duplicates(),
    on="COLE_COD_DANE_ESTABLECIMIENTO",
    how="inner",
    validate="many_to_one",
)

resumen_localidad = (
    icfes_localidad.groupby(["LOCALIDAD", "COLE_NATURALEZA"])
    .agg(
        ESTUDIANTES=("PUNT_GLOBAL", "size"),
        ESTABLECIMIENTOS=("COLE_COD_DANE_ESTABLECIMIENTO", "nunique"),
        PROMEDIO_ICFES=("PUNT_GLOBAL", "mean"),
        MEDIANA_ICFES=("PUNT_GLOBAL", "median"),
        DESVIACION=("PUNT_GLOBAL", "std"),
    )
    .reset_index()
)

tabla_consolidada = resumen_localidad.pivot(
    index="LOCALIDAD", columns="COLE_NATURALEZA",
    values=["ESTUDIANTES", "ESTABLECIMIENTOS", "PROMEDIO_ICFES"],
)
display(tabla_consolidada.round(2))


# %% 4. Mapas descriptivos

fig, ax = plt.subplots(figsize=(11, 11))
localidades.plot(ax=ax, facecolor="whitesmoke", edgecolor="black", linewidth=0.7)
for naturaleza, color, alpha in [("OFICIAL", "royalblue", 0.75), ("NO OFICIAL", "darkorange", 0.65)]:
    gdf_colegios[gdf_colegios["COLE_NATURALEZA"] == naturaleza].plot(
        ax=ax, color=color, markersize=12, alpha=alpha, label=naturaleza.capitalize()
    )
for _, fila in localidades.assign(geometry=localidades.representative_point()).iterrows():
    ax.annotate(fila["LocNombre"], xy=(fila.geometry.x, fila.geometry.y), ha="center", fontsize=7)
ax.set(title="Distribución espacial de establecimientos educativos en Bogotá",
       xlabel="Longitud", ylabel="Latitud")
ax.legend(title="Naturaleza")
ax.set_aspect("equal")
guardar(fig, "mapa_naturaleza")
plt.show()

fig, ax = plt.subplots(figsize=(11, 11))
localidades.plot(ax=ax, facecolor="whitesmoke", edgecolor="gray", linewidth=0.6)
gdf_colegios.plot(
    ax=ax, column="PUNT_GLOBAL", cmap="RdYlGn", markersize=18, alpha=0.85, legend=True,
    legend_kwds={"label": "Promedio ICFES del establecimiento", "shrink": 0.7},
)
ax.set(title="Distribución espacial del desempeño académico - Saber 11",
       xlabel="Longitud", ylabel="Latitud")
ax.set_aspect("equal")
guardar(fig, "mapa_puntaje")
plt.show()


# %% 5. Caracterización por localidad y sector

tabla_establecimientos = (
    resumen_localidad.pivot(index="LOCALIDAD", columns="COLE_NATURALEZA", values="ESTABLECIMIENTOS")
    .fillna(0)
)
tabla_estudiantes = (
    resumen_localidad.pivot(index="LOCALIDAD", columns="COLE_NATURALEZA", values="ESTUDIANTES")
    .fillna(0)
)
tabla_promedios = resumen_localidad.pivot(
    index="LOCALIDAD", columns="COLE_NATURALEZA", values="PROMEDIO_ICFES"
)

for tabla, titulo, ylabel in [
    (tabla_establecimientos, "Establecimientos por localidad y naturaleza", "Establecimientos"),
    (tabla_estudiantes, "Estudiantes por localidad y naturaleza", "Estudiantes"),
    (tabla_promedios, "Promedio ICFES por localidad y naturaleza", "Puntaje global promedio"),
]:
    ax = tabla.plot(kind="bar", figsize=(14, 5), width=0.8)
    ax.set(title=titulo, xlabel="Localidad", ylabel=ylabel)
    ax.legend(title="Naturaleza")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()

diferencia = (tabla_promedios["NO OFICIAL"] - tabla_promedios["OFICIAL"]).sort_values()
ax = diferencia.plot(kind="barh", figsize=(10, 7))
ax.axvline(0, color="black", linewidth=0.8)
ax.set(title="Diferencia de puntaje promedio entre sectores por localidad",
       xlabel="No oficial - Oficial", ylabel="Localidad")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.histplot(data=icfes_localidad, x="PUNT_GLOBAL", hue="COLE_NATURALEZA", kde=True,
             stat="density", common_norm=False, element="step", bins=30, ax=axes[0])
axes[0].set(title="Distribución de puntajes individuales Saber 11",
            xlabel="Puntaje global", ylabel="Densidad")
sns.boxplot(data=icfes_localidad, x="COLE_NATURALEZA", y="PUNT_GLOBAL", ax=axes[1])
axes[1].set(title="Puntajes por naturaleza", xlabel="Naturaleza", ylabel="Puntaje global")
plt.tight_layout()
guardar(fig, "distribucion_puntajes")
plt.show()

estadisticas_sector = (
    icfes_localidad.groupby("COLE_NATURALEZA")["PUNT_GLOBAL"]
    .describe()
    .round(2)
)
display(estadisticas_sector)

tabla_establecimientos.to_csv(CARPETA_RESULTADOS / "establecimientos_por_localidad.csv", encoding="utf-8-sig")
tabla_estudiantes.to_csv(CARPETA_RESULTADOS / "estudiantes_por_localidad.csv", encoding="utf-8-sig")
tabla_promedios.to_csv(CARPETA_RESULTADOS / "promedios_icfes_por_localidad.csv", encoding="utf-8-sig")
estadisticas_sector.to_csv(CARPETA_RESULTADOS / "estadisticas_por_sector.csv", encoding="utf-8-sig")
tabla_consolidada.to_csv(CARPETA_RESULTADOS / "tabla_consolidada_localidades.csv", encoding="utf-8-sig")


# %% 6. Construcción de las redes espaciales

def construir_red(datos, radio_km):
    """Red geométrica aleatoria: A_ij = 1 si d_ij <= r (Haversine, ecs. 4-5)."""
    datos = datos.dropna(subset=["LATITUD", "LONGITUD"]).reset_index(drop=True)
    if datos["COLE_COD_DANE_ESTABLECIMIENTO"].duplicated().any():
        raise ValueError("Hay códigos DANE duplicados.")

    # Z-score dentro de cada red para comparar sectores en la misma escala
    z = (datos["PUNT_GLOBAL"] - datos["PUNT_GLOBAL"].mean()) / datos["PUNT_GLOBAL"].std()

    G = nx.Graph()
    for i, fila in datos.iterrows():
        G.add_node(
            str(fila["COLE_COD_DANE_ESTABLECIMIENTO"]),
            nombre=fila["COLE_NOMBRE_ESTABLECIMIENTO"],
            naturaleza=fila["COLE_NATURALEZA"],
            puntaje=float(fila["PUNT_GLOBAL"]),
            z=float(z.iloc[i]),
            estudiantes=int(fila["N_ESTUDIANTES"]),
            latitud=float(fila["LATITUD"]),
            longitud=float(fila["LONGITUD"]),
            localidad=fila.get("LOCALIDAD"),
        )

    coords = np.radians(datos[["LATITUD", "LONGITUD"]].to_numpy())
    vecinos, distancias = BallTree(coords, metric="haversine").query_radius(
        coords, r=radio_km / RADIO_TIERRA_KM, return_distance=True
    )
    codigos = datos["COLE_COD_DANE_ESTABLECIMIENTO"].astype(str).to_numpy()
    G.add_edges_from(
        (codigos[i], codigos[j], {"distancia_km": d * RADIO_TIERRA_KM})
        for i in range(len(datos))
        for j, d in zip(vecinos[i], distancias[i])
        if j > i
    )
    return G


def caracterizar_red(G, nombre):
    grados = np.array([k for _, k in G.degree()])
    gigante = max(nx.connected_components(G), key=len)
    return {
        "RED": nombre,
        "N": G.number_of_nodes(),
        "E": G.number_of_edges(),
        "<k>": grados.mean(),
        "k_max": grados.max(),
        "COMPONENTES": nx.number_connected_components(G),
        "S_max": len(gigante),
        "S_max/N": len(gigante) / G.number_of_nodes(),
        "AISLADOS": int((grados == 0).sum()),
        "DENSIDAD": nx.density(G),
        "CLUSTERING_PROMEDIO": nx.average_clustering(G),
        "TRANSITIVIDAD": nx.transitivity(G),
    }


redes = {
    "OFICIAL": construir_red(gdf_colegios[gdf_colegios["COLE_NATURALEZA"] == "OFICIAL"], RADIO_KM),
    "NO OFICIAL": construir_red(gdf_colegios[gdf_colegios["COLE_NATURALEZA"] == "NO OFICIAL"], RADIO_KM),
}

resumen_redes = pd.DataFrame([caracterizar_red(G, n) for n, G in redes.items()])
display(resumen_redes.round(4))
resumen_redes.to_csv(CARPETA_RESULTADOS / "resumen_redes_espaciales.csv", index=False, encoding="utf-8-sig")


# %% 7. Distribución de grado y mapas de las redes

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for nombre, G in redes.items():
    grados = np.sort([k for _, k in G.degree()])
    sns.histplot(grados, bins=25, ax=axes[0], label=nombre, element="step", stat="density")
    axes[1].plot(grados, np.arange(1, len(grados) + 1) / len(grados), label=nombre)
axes[0].set(title="Distribución de grado", xlabel="k", ylabel="P(k)")
axes[1].set(title="Distribución acumulada del grado", xlabel="k", ylabel="P(K ≤ k)")
for ax in axes:
    ax.legend()
plt.tight_layout()
guardar(fig, "distribucion_grado")
plt.show()


def dibujar_red(G, ax, valores, cmap="plasma", vmin=-3, vmax=3, titulo=""):
    localidades.plot(ax=ax, facecolor="whitesmoke", edgecolor="gray", linewidth=0.5)
    for u, v in G.edges():
        ax.plot([G.nodes[u]["longitud"], G.nodes[v]["longitud"]],
                [G.nodes[u]["latitud"], G.nodes[v]["latitud"]],
                color="steelblue", alpha=0.18, linewidth=0.5)
    lon = [G.nodes[n]["longitud"] for n in G.nodes]
    lat = [G.nodes[n]["latitud"] for n in G.nodes]
    sc = ax.scatter(lon, lat, c=valores, cmap=cmap, vmin=vmin, vmax=vmax, s=14, zorder=3)
    ax.set(title=titulo, xlabel="Longitud", ylabel="Latitud")
    ax.set_aspect("equal")
    return sc


fig, axes = plt.subplots(1, 2, figsize=(18, 10))
for ax, (nombre, G) in zip(axes, redes.items()):
    z = [G.nodes[n]["z"] for n in G.nodes]
    sc = dibujar_red(G, ax, z, titulo=f"Red espacial {nombre.lower()} (r = {RADIO_KM} km)")
fig.colorbar(sc, ax=axes, label="Puntaje global normalizado (Z-score)", shrink=0.7)
guardar(fig, "redes_zscore")
plt.show()

for nombre, G in redes.items():
    sufijo = nombre.lower().replace(" ", "_")
    pd.DataFrame.from_dict(dict(G.nodes(data=True)), orient="index").rename_axis("COD_DANE").to_csv(
        CARPETA_RESULTADOS / f"nodos_{sufijo}.csv", encoding="utf-8-sig")
    nx.to_pandas_edgelist(G).to_csv(
        CARPETA_RESULTADOS / f"aristas_{sufijo}.csv", index=False, encoding="utf-8-sig")


# %% 8. ¿La estructura de la red está correlacionada con el puntaje?
#
# Pearson entre dos columnas supone observaciones independientes; aquí los colegios
# vecinos no son independientes (autocorrelación espacial), así que sus p-valores
# no son confiables. Usamos estadísticos definidos SOBRE la red y los contrastamos
# con un modelo nulo de permutación: se mantiene la red fija y se barajan los
# puntajes entre nodos. Si el valor observado se sale de la distribución nula,
# la homofilia en el puntaje no es azar.
#
#   (a) Asortatividad numérica de Newman  r = sum_ij (A_ij - k_i k_j / 2E) x_i x_j / sum_ij (k_i d_ij - k_i k_j / 2E) x_i x_j
#       (equivale a la correlación de Pearson entre los puntajes de los dos extremos de cada arista)
#   (b) I de Moran global                 I = (N / W) * sum_ij A_ij z_i z_j / sum_i z_i^2
#   (c) LISA (Moran local)                I_i = z_i * sum_j w_ij z_j / m_2   (w fila-estandarizada)
#   (d) Spearman entre C_i (clustering local) y k_i con el puntaje
#   (e) Comunidades (Louvain): eta^2 = SS_entre / SS_total del puntaje

def moran_global(x, A):
    z = x - x.mean()
    return len(x) / A.sum() * (z @ (A @ z)) / (z @ z)


def asortatividad(x, A):
    # Equivale a nx.numeric_assortativity_coefficient pero vectorizado para las permutaciones
    i, j = A.nonzero()
    return np.corrcoef(x[i], x[j])[0, 1]


def prueba_permutacion(estadistico, x, A, n_perm=N_PERMUTACIONES):
    observado = estadistico(x, A)
    nulos = np.array([estadistico(rng.permutation(x), A) for _ in range(n_perm)])
    p = (np.sum(np.abs(nulos - nulos.mean()) >= abs(observado - nulos.mean())) + 1) / (n_perm + 1)
    z = (observado - nulos.mean()) / nulos.std()
    return observado, nulos, z, p


def eta_cuadrado(x, etiquetas):
    media = x.mean()
    ss_total = ((x - media) ** 2).sum()
    ss_entre = sum(
        (etiquetas == c).sum() * (x[etiquetas == c].mean() - media) ** 2
        for c in np.unique(etiquetas)
    )
    return ss_entre / ss_total


resultados_correlacion = []
nulos_por_red = {}

for nombre, G in redes.items():
    nodos = list(G.nodes)
    x = np.array([G.nodes[n]["puntaje"] for n in nodos])
    A = nx.to_scipy_sparse_array(G, nodelist=nodos, format="csr").astype(float)

    r_obs, r_nulos, r_z, r_p = prueba_permutacion(asortatividad, x, A)
    I_obs, I_nulos, I_z, I_p = prueba_permutacion(moran_global, x, A)
    nulos_por_red[nombre] = {"r": (r_obs, r_nulos), "I": (I_obs, I_nulos)}

    k = np.array([G.degree(n) for n in nodos])
    C = np.array([nx.clustering(G, n) for n in nodos])
    rho_k, p_k = stats.spearmanr(k, x)
    rho_C, p_C = stats.spearmanr(C[k > 1], x[k > 1])

    resultados_correlacion.append({
        "RED": nombre,
        "r_asort": r_obs, "z(r)": r_z, "p(r)": r_p,
        "I_Moran": I_obs, "E[I]": -1 / (len(x) - 1), "z(I)": I_z, "p(I)": I_p,
        "rho(k, P)": rho_k, "p(k)": p_k,
        "rho(C, P)": rho_C, "p(C)": p_C,
    })

tabla_correlacion = pd.DataFrame(resultados_correlacion)
display(tabla_correlacion.round(4))
tabla_correlacion.to_csv(CARPETA_RESULTADOS / "correlacion_red_puntaje.csv", index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for ax, (nombre, d) in zip(axes, nulos_por_red.items()):
    obs, nulos = d["r"]
    ax.hist(nulos, bins=40, color="lightgray", edgecolor="gray", label="Nulo (puntajes permutados)")
    ax.axvline(obs, color="crimson", linewidth=2, label=f"Observado r = {obs:.3f}")
    ax.set(title=f"Asortatividad por puntaje - {nombre.lower()}", xlabel="r", ylabel="Frecuencia")
    ax.legend()
plt.tight_layout()
guardar(fig, "asortatividad_nulo")
plt.show()


# %% 9. Puntaje vs grado y coeficiente de clustering local

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for fila, (nombre, G) in enumerate(redes.items()):
    df = pd.DataFrame({
        "k": dict(G.degree()),
        "C": nx.clustering(G),
        "z": nx.get_node_attributes(G, "z"),
    })
    for col, variable, etiqueta in [(0, "k", "Grado k_i"), (1, "C", "Clustering local C_i")]:
        ax = axes[fila, col]
        ax.scatter(df[variable], df["z"], s=10, alpha=0.4)
        bins = pd.qcut(df[variable].rank(method="first"), q=8, labels=False)
        medias = df.groupby(bins).agg(xm=(variable, "mean"), zm=("z", "mean"), ze=("z", "sem"))
        ax.errorbar(medias["xm"], medias["zm"], yerr=medias["ze"], color="crimson",
                    marker="o", capsize=3, label="Media por octil")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set(title=f"{nombre.capitalize()}", xlabel=etiqueta, ylabel="Z-score")
        ax.legend()
plt.tight_layout()
guardar(fig, "puntaje_vs_k_C")
plt.show()


# %% 10. LISA: clústeres locales de alto y bajo desempeño

def lisa(G, n_perm=N_PERMUTACIONES, alpha=0.05):
    nodos = list(G.nodes)
    x = np.array([G.nodes[n]["puntaje"] for n in nodos])
    z = (x - x.mean()) / x.std()
    m2 = (z ** 2).mean()
    indice = {n: i for i, n in enumerate(nodos)}

    I_local = np.zeros(len(nodos))
    p_local = np.ones(len(nodos))
    tipo = np.array(["No significativo"] * len(nodos), dtype=object)

    for i, n in enumerate(nodos):
        vecinos = [indice[v] for v in G.neighbors(n)]
        k = len(vecinos)
        if k == 0:
            tipo[i] = "Aislado"
            continue
        lag = z[vecinos].mean()
        I_local[i] = z[i] * lag / m2

        # Permutación condicional: se fija z_i y se sortean k vecinos entre los demás nodos
        otros = np.delete(z, i)
        lags_nulos = np.array([rng.choice(otros, size=k, replace=False).mean() for _ in range(n_perm)])
        I_nulos = z[i] * lags_nulos / m2
        p_local[i] = (np.sum(np.abs(I_nulos) >= abs(I_local[i])) + 1) / (n_perm + 1)

        if p_local[i] < alpha:
            tipo[i] = {(True, True): "Alto-Alto", (False, False): "Bajo-Bajo",
                       (True, False): "Alto-Bajo", (False, True): "Bajo-Alto"}[(z[i] > 0, lag > 0)]

    return pd.DataFrame({"COD_DANE": nodos, "z": z, "I_local": I_local,
                         "p": p_local, "TIPO_LISA": tipo}).set_index("COD_DANE")


colores_lisa = {"Alto-Alto": "#d7191c", "Bajo-Bajo": "#2c7bb6", "Alto-Bajo": "#fdae61",
                "Bajo-Alto": "#abd9e9", "No significativo": "#d9d9d9", "Aislado": "#ffffff"}

resultados_lisa = {}
fig, axes = plt.subplots(1, 2, figsize=(18, 10))
for ax, (nombre, G) in zip(axes, redes.items()):
    res = lisa(G)
    resultados_lisa[nombre] = res
    localidades.plot(ax=ax, facecolor="whitesmoke", edgecolor="gray", linewidth=0.5)
    for u, v in G.edges():
        ax.plot([G.nodes[u]["longitud"], G.nodes[v]["longitud"]],
                [G.nodes[u]["latitud"], G.nodes[v]["latitud"]],
                color="gray", alpha=0.12, linewidth=0.4)
    for tipo_lisa, color in colores_lisa.items():
        sub = res[res["TIPO_LISA"] == tipo_lisa].index
        ax.scatter([G.nodes[n]["longitud"] for n in sub], [G.nodes[n]["latitud"] for n in sub],
                   c=color, edgecolor="black", linewidth=0.2, s=18, zorder=3,
                   label=f"{tipo_lisa} ({len(sub)})")
    ax.set(title=f"LISA del puntaje - red {nombre.lower()}", xlabel="Longitud", ylabel="Latitud")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()
guardar(fig, "lisa_redes")
plt.show()

for nombre, res in resultados_lisa.items():
    loc = pd.Series(nx.get_node_attributes(redes[nombre], "localidad"), name="LOCALIDAD")
    print(f"\nLISA - {nombre}")
    display(pd.crosstab(loc.reindex(res.index), res["TIPO_LISA"]))
    res.to_csv(CARPETA_RESULTADOS / f"lisa_{nombre.lower().replace(' ', '_')}.csv", encoding="utf-8-sig")


# %% 11. Comunidades de la red y varianza del puntaje que explican

resultados_comunidades = []
for nombre, G in redes.items():
    comunidades = nx.community.louvain_communities(G, seed=SEMILLA)
    etiqueta = {n: c for c, grupo in enumerate(comunidades) for n in grupo}
    nodos = [n for n in G.nodes if len(comunidades[etiqueta[n]]) >= 3]
    x = np.array([G.nodes[n]["puntaje"] for n in nodos])
    e = np.array([etiqueta[n] for n in nodos])

    eta2 = eta_cuadrado(x, e)
    eta2_nulos = np.array([eta_cuadrado(rng.permutation(x), e) for _ in range(N_PERMUTACIONES)])
    H, p_kw = stats.kruskal(*[x[e == c] for c in np.unique(e)])

    resultados_comunidades.append({
        "RED": nombre,
        "COMUNIDADES (>=3 nodos)": len(np.unique(e)),
        "MODULARIDAD Q": nx.community.modularity(G, comunidades),
        "eta2": eta2,
        "eta2_nulo_medio": eta2_nulos.mean(),
        "z(eta2)": (eta2 - eta2_nulos.mean()) / eta2_nulos.std(),
        "p(eta2)": (np.sum(eta2_nulos >= eta2) + 1) / (N_PERMUTACIONES + 1),
        "H Kruskal-Wallis": H,
        "p(KW)": p_kw,
    })

tabla_comunidades = pd.DataFrame(resultados_comunidades)
display(tabla_comunidades.round(4))
tabla_comunidades.to_csv(CARPETA_RESULTADOS / "comunidades_puntaje.csv", index=False, encoding="utf-8-sig")


# %% 12. Sensibilidad al radio de conexión r

radios = np.arange(0.5, 4.01, 0.25)
filas = []
for nombre in redes:
    datos = gdf_colegios[gdf_colegios["COLE_NATURALEZA"] == nombre]
    for r in radios:
        G = construir_red(datos, r)
        nodos = list(G.nodes)
        x = np.array([G.nodes[n]["puntaje"] for n in nodos])
        A = nx.to_scipy_sparse_array(G, nodelist=nodos, format="csr").astype(float)
        r_obs, _, r_z, _ = prueba_permutacion(asortatividad, x, A, n_perm=199)
        car = caracterizar_red(G, nombre)
        filas.append({"RED": nombre, "r_km": r, "<k>": car["<k>"], "S_max/N": car["S_max/N"],
                      "C": car["CLUSTERING_PROMEDIO"], "r_asort": r_obs, "z(r_asort)": r_z})

barrido = pd.DataFrame(filas)
barrido.to_csv(CARPETA_RESULTADOS / "barrido_radio.csv", index=False, encoding="utf-8-sig")

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
for nombre, df in barrido.groupby("RED"):
    axes[0].plot(df["r_km"], df["S_max/N"], marker="o", label=nombre)
    axes[1].plot(df["r_km"], df["<k>"], marker="o", label=nombre)
    axes[2].plot(df["r_km"], df["r_asort"], marker="o", label=nombre)
for ax in axes:
    ax.axvline(RADIO_KM, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Radio de conexión r (km)")
    ax.legend()
axes[0].set(title="Componente gigante", ylabel="S_max / N")
axes[1].set(title="Grado promedio", ylabel="<k>")
axes[2].set(title="Asortatividad por puntaje", ylabel="r")
plt.tight_layout()
guardar(fig, "barrido_radio")
plt.show()
