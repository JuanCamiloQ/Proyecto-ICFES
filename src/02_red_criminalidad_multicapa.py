#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Red de criminalidad por sector catastral y red multicapa colegios-criminalidad.
Laura A. Pulecio Barbosa, Juan C. Quintero Vasquez - Universidad Nacional de Colombia.

Requiere haber corrido antes 01_red_colegios.py: usa los nodos, aristas y LISA que ese
script exporta a la carpeta de resultados.

Fuente de criminalidad: incidentes reportados a la línea 123 en 2020 por sector catastral
(Secretaría Distrital de Seguridad, Convivencia y Justicia, servicio CifrasSCJ capa 7).
Son llamadas ciudadanas, no denuncias; en 2020 (pandemia) entre el 71 % y el 82 % de las
llamadas quedaron con ubicación.
"""

# %% Configuración

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import geopandas as gpd
import networkx as nx
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon as MplPolygon
from shapely.geometry import box
from scipy import sparse, stats
from sklearn.neighbors import BallTree

pd.set_option("display.max_columns", None)
pd.set_option("display.float_format", lambda x: f"{x:,.3f}")
sns.set_theme(style="whitegrid")

# Raíz del repositorio: funciona en Spyder (corriendo el archivo) y en Jupyter (desde notebooks/)
try:
    RAIZ = Path(__file__).resolve().parents[1]
except NameError:
    RAIZ = Path.cwd().parent if Path.cwd().name in ("notebooks", "src") else Path.cwd()
DATA = RAIZ / "data"
RUTA_SECTORES_LOCAL = DATA / "incidentes_123_sector_catastral_2020.csv"
NOMBRE_BOLETIN = "Boletin_Bogota_Diciembre_2020"
RUTA_LOCALIDADES = DATA / "loca" / "loca.shp"
RESULTADOS_COLEGIOS = RAIZ / "resultados" / "colegios"

SALIDA = RAIZ / "resultados" / "criminalidad"
FIGURAS = RAIZ / "figures" / "criminalidad"
SALIDA.mkdir(parents=True, exist_ok=True)
FIGURAS.mkdir(parents=True, exist_ok=True)

URL_SECTORES = "https://oaiee.scj.gov.co/agc/rest/services/Tematicos_Pub/CifrasSCJ/MapServer/7/query"

# Parámetros del modelo (el mismo radio que la red de colegios)
RADIO_KM = 1.5
RADIO_TIERRA_KM = 6371.0
N_PERMUTACIONES = 999
SEMILLA = 42
rng = np.random.default_rng(SEMILLA)

TIPOS = {
    "hurto": "CMH20CONT", "rinas": "CMR20CONT", "disparos": "CMD20CONT",
    "porte_armas": "CMPIA20CONT", "narcoticos": "CMN20CONT",
    "maltrato_mujer": "CMMM20CONT", "maltrato": "CMM20CONT",
}
NOMBRE_TIPO = {
    "total": "Total", "hurto": "Hurto", "rinas": "Riñas", "disparos": "Disparos",
    "porte_armas": "Porte ilegal de armas", "narcoticos": "Narcóticos",
    "maltrato_mujer": "Maltrato a mujer", "maltrato": "Maltrato",
}
TOT = list(TIPOS)

# Escala de color parecida a la de los mapas de calor del boletín
CMAP_BOLETIN = LinearSegmentedColormap.from_list(
    "boletin", ["#ffffff", "#a6f0ff", "#00c8ff", "#1aa34a", "#b8d93b",
                "#ffd23f", "#f28c28", "#e3342f", "#9e0b0b"])


def guardar(fig, nombre):
    fig.savefig(FIGURAS / f"{nombre}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGURAS / f"{nombre}.pdf", bbox_inches="tight")


# %% 1. Sectores catastrales con incidentes 2020

def centroide_area(anillos):
    """Centroide y área (km²) de un polígono por la fórmula de Gauss (shoelace)."""
    A = Cx = Cy = 0.0
    for a in anillos:
        a = np.asarray(a)
        x, y = a[:, 0], a[:, 1]
        x1, y1 = np.roll(x, -1), np.roll(y, -1)
        c = x * y1 - x1 * y
        A += c.sum() / 2
        Cx += ((x + x1) * c).sum() / 6
        Cy += ((y + y1) * c).sum() / 6
    cx, cy = Cx / A, Cy / A
    km2 = abs(A) * (np.radians(1) * RADIO_TIERRA_KM) ** 2 * np.cos(np.radians(cy))
    return cx, cy, km2


def descargar_sectores():
    import requests
    params = {
        "where": "1=1", "outFields": "CMIUSCAT,CMNOMSCAT," + ",".join(TIPOS.values()),
        "returnGeometry": "true", "outSR": 4326, "geometryPrecision": 6,
        "orderByFields": "CMIUSCAT", "f": "json",
    }
    js = requests.get(URL_SECTORES, params=params, timeout=60).json()
    filas = []
    for f in js["features"]:
        a = f["attributes"]
        cx, cy, km2 = centroide_area(f["geometry"]["rings"])
        filas.append({"CMIUSCAT": a["CMIUSCAT"], "nombre": a["CMNOMSCAT"],
                      "lon": cx, "lat": cy, "area_km2": km2,
                      **{k: a[v] for k, v in TIPOS.items()}})
    return pd.DataFrame(filas)


# Si no hay internet o el servicio falla, se usa la copia local
try:
    sec = descargar_sectores()
    sec.to_csv(RUTA_SECTORES_LOCAL, index=False, encoding="utf-8-sig")
    origen = "servicio SDSCJ (en línea)"
except Exception as e:
    print("No se pudo descargar:", e)
    sec = pd.read_csv(RUTA_SECTORES_LOCAL, dtype={"CMIUSCAT": str})
    origen = f"copia local {RUTA_SECTORES_LOCAL.name}"

sec["CMIUSCAT"] = sec["CMIUSCAT"].astype(str).str.zfill(6)
print(f"{len(sec)} sectores catastrales · fuente: {origen}")
display(sec[TOT].sum().rename("incidentes_2020").to_frame())


# %% 2. Nodos de la capa de criminalidad: sectores urbanos

localidades = gpd.read_file(RUTA_LOCALIDADES).to_crs("EPSG:4326")
localidades = localidades.clip(gpd.GeoDataFrame(geometry=[box(-180, 4.45, 180, 90)], crs="EPSG:4326"))
localidades = localidades[["LocNombre", "geometry"]].rename(columns={"LocNombre": "localidad"})

# Se conservan los sectores cuyo centroide cae en las 19 localidades urbanas (sin Sumapaz)
gsec = gpd.GeoDataFrame(sec, geometry=gpd.points_from_xy(sec["lon"], sec["lat"]), crs="EPSG:4326")
gsec = gpd.sjoin(gsec, localidades, how="inner", predicate="within").drop(columns="index_right")

nodos = pd.DataFrame(gsec.drop(columns="geometry")).reset_index(drop=True)
nodos["total"] = nodos[TOT].sum(axis=1)
nodos["densidad_km2"] = nodos["total"] / nodos["area_km2"]
nodos["log_densidad"] = np.log1p(nodos["densidad_km2"])

pct = 100 * nodos["total"].sum() / sec[TOT].to_numpy().sum()
print(f"Nodos urbanos: {len(nodos)} de {len(sec)} sectores · concentran el {pct:.1f} % de los incidentes")
display(nodos[["area_km2", "total", "densidad_km2"] + TOT].describe().T)


# %% 3. Validación con el boletín de diciembre 2020 (SIEDCO)
#
# Si las llamadas al 123 son un buen indicador de criminalidad, al sumarlas por localidad deben
# ordenar las localidades igual que los delitos oficiales del boletín (Spearman, n = 19).
# Formato esperado: tabla larga con columnas localidad, indicador, ene_dic_2020.

candidatos = sorted(DATA.glob(f"{NOMBRE_BOLETIN}*"))
boletin = None
if not candidatos:
    print(f"No se encontró {NOMBRE_BOLETIN} en {DATA}; se omite la validación.")
else:
    ruta_boletin = candidatos[0]
    print("Boletín:", ruta_boletin.name)
    if ruta_boletin.suffix.lower() == ".csv":
        boletin = pd.read_csv(ruta_boletin)
    elif ruta_boletin.suffix.lower() in (".xlsx", ".xls"):
        hojas = pd.read_excel(ruta_boletin, sheet_name=None)
        for nombre_hoja, hoja in hojas.items():
            print(f"  hoja '{nombre_hoja}': {list(hoja.columns)[:8]}")
        boletin = next((h for h in hojas.values()
                        if {"localidad", "indicador", "ene_dic_2020"}.issubset(h.columns)), None)
    else:
        print("Formato no tabular (p. ej. PDF); se omite la validación.")

if boletin is not None and {"localidad", "indicador", "ene_dic_2020"}.issubset(boletin.columns):
    b = boletin.assign(localidad=boletin["localidad"].str.upper().str.strip()).pivot_table(
        index="localidad", columns="indicador", values="ene_dic_2020", aggfunc="sum")
    j = nodos.groupby("localidad")[TOT].sum().join(b, how="inner")
    pares = [("hurto", "Hurto a personas"), ("hurto", "Hurto de celulares"),
             ("disparos", "Homicidios"), ("porte_armas", "Homicidios"),
             ("rinas", "Lesiones personales"), ("maltrato", "Violencia intrafamiliar"),
             ("maltrato_mujer", "Violencia intrafamiliar")]
    validacion = pd.DataFrame([
        {"llamadas_123": NOMBRE_TIPO[a], "boletin": c,
         "rho_Spearman": stats.spearmanr(j[a], j[c])[0], "p": stats.spearmanr(j[a], j[c])[1]}
        for a, c in pares if c in j.columns
    ])
    print(f"Localidades comparadas: {len(j)}")
    display(validacion)
    validacion.to_csv(SALIDA / "validacion_boletin.csv", index=False, encoding="utf-8-sig")
elif candidatos:
    print("El boletín no tiene el formato esperado; revisa las columnas impresas arriba.")


# %% 4. Concentración del delito: Lorenz y Gini

def lorenz_gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    gini = (2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum())
    return np.concatenate([[0], np.cumsum(x) / x.sum()]), gini


filas = []
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for t in ["total"] + TOT:
    curva, g = lorenz_gini(nodos[t])
    desc = np.sort(nodos[t].to_numpy())[::-1]
    n50 = int(np.searchsorted(np.cumsum(desc) / desc.sum(), 0.5) + 1)
    filas.append({"tipo": NOMBRE_TIPO[t], "Gini": g,
                  "%_sectores_con_50%_incidentes": 100 * n50 / len(nodos),
                  "%_incidentes_en_top_10%": 100 * desc[: len(desc) // 10].sum() / desc.sum()})
    axes[0].plot(np.linspace(0, 1, len(curva)), curva, lw=2.2 if t == "total" else 1,
                 color="k" if t == "total" else None, label=NOMBRE_TIPO[t])
axes[0].plot([0, 1], [0, 1], ls=":", color="grey")
axes[0].set(title="Curvas de Lorenz por tipo de incidente",
            xlabel="Fracción acumulada de sectores", ylabel="Fracción acumulada de incidentes")
axes[0].legend(fontsize=8, frameon=False)
dens_pos = nodos.loc[nodos["densidad_km2"] > 0, "densidad_km2"]
axes[1].hist(dens_pos, bins=np.logspace(np.log10(dens_pos.min()), np.log10(dens_pos.max()), 40),
             color="#c0392b", alpha=0.8)
axes[1].set_xscale("log")
axes[1].set(title="Distribución de la densidad de incidentes",
            xlabel="Incidentes por km² (log)", ylabel="Sectores")
plt.tight_layout()
guardar(fig, "concentracion_lorenz")
plt.show()

concentracion = pd.DataFrame(filas)
display(concentracion)
concentracion.to_csv(SALIDA / "concentracion_gini.csv", index=False, encoding="utf-8-sig")


# %% 5. Capa de criminalidad: red espacial de sectores (A_ij = 1 si d_ij <= r)

def red_radio(lat, lon, ids, radio_km):
    coords = np.radians(np.column_stack([lat, lon]))
    vec, dist = BallTree(coords, metric="haversine").query_radius(
        coords, r=radio_km / RADIO_TIERRA_KM, return_distance=True)
    G = nx.Graph()
    G.add_nodes_from(ids)
    G.add_edges_from(
        (ids[i], ids[j], {"distancia_km": d * RADIO_TIERRA_KM})
        for i in range(len(ids)) for j, d in zip(vec[i], dist[i]) if j > i
    )
    return G


def indicadores(G, nombre):
    k = np.array([d for _, d in G.degree()])
    gigante = max(nx.connected_components(G), key=len)
    return {"RED": nombre, "N": G.number_of_nodes(), "E": G.number_of_edges(),
            "<k>": k.mean(), "k_max": k.max(), "COMPONENTES": nx.number_connected_components(G),
            "S_max/N": len(gigante) / G.number_of_nodes(), "AISLADOS": int((k == 0).sum()),
            "DENSIDAD": nx.density(G), "CLUSTERING": nx.average_clustering(G)}


ids_sec = nodos["CMIUSCAT"].tolist()
G_crimen = red_radio(nodos["lat"], nodos["lon"], ids_sec, RADIO_KM)
display(pd.DataFrame([indicadores(G_crimen, "CRIMINALIDAD (sectores)")]))


# %% 6. Puntos calientes sobre la red: Getis-Ord Gi*
#
#   G_i* = (sum_j w_ij x_j - xbar sum_j w_ij) / ( s * sqrt([n sum_j w_ij^2 - (sum_j w_ij)^2] / (n-1)) )
#   con w_ij = A_ij + delta_ij y x = log(1 + densidad). G_i* es un z-score: >0 punto caliente,
#   <0 punto frío. Se controla la tasa de falsos descubrimientos (Benjamini-Hochberg, 5 %).

W_crimen = nx.to_scipy_sparse_array(G_crimen, nodelist=ids_sec, format="csr").astype(float)
W_crimen = W_crimen + sparse.identity(len(ids_sec), format="csr")


def getis_ord(x, W):
    x = np.asarray(x, float)
    n = len(x)
    xb, s = x.mean(), x.std()
    wi = np.asarray(W.sum(axis=1)).ravel()
    wi2 = np.asarray(W.multiply(W).sum(axis=1)).ravel()
    z = (W @ x - xb * wi) / (s * np.sqrt((n * wi2 - wi ** 2) / (n - 1)))
    return z, 2 * stats.norm.sf(np.abs(z))


def clasificar(z, p):
    q = stats.false_discovery_control(p, method="bh")
    return np.where(q >= 0.05, "no significativo", np.where(z > 0, "punto caliente", "punto frío"))


nodos["Gi_z"], nodos["Gi_p"] = getis_ord(nodos["log_densidad"], W_crimen)
nodos["Gi_tipo"] = clasificar(nodos["Gi_z"].to_numpy(), nodos["Gi_p"].to_numpy())
display(nodos["Gi_tipo"].value_counts().to_frame())

caliente = nodos[nodos["Gi_tipo"] == "punto caliente"]
print(f"{len(caliente)} sectores calientes ({100 * len(caliente) / len(nodos):.1f} % de los sectores, "
      f"{100 * caliente['area_km2'].sum() / nodos['area_km2'].sum():.1f} % del área) concentran el "
      f"{100 * caliente['total'].sum() / nodos['total'].sum():.1f} % de los incidentes")

# Núcleos calientes: componentes conexas del subgrafo de puntos calientes
nucleos = sorted(nx.connected_components(G_crimen.subgraph(caliente["CMIUSCAT"])), key=len, reverse=True)
nodos["nucleo_caliente"] = 0
filas = []
for i, c in enumerate(nucleos, start=1):
    m = nodos["CMIUSCAT"].isin(c)
    nodos.loc[m, "nucleo_caliente"] = i
    sub = nodos[m]
    filas.append({"nucleo": i, "sectores": len(c), "area_km2": sub["area_km2"].sum(),
                  "incidentes": int(sub["total"].sum()),
                  "%_ciudad": 100 * sub["total"].sum() / nodos["total"].sum(),
                  "localidades": ", ".join(f"{l.title()} ({n})" for l, n in sub["localidad"].value_counts().items())})
tabla_nucleos = pd.DataFrame(filas)
display(tabla_nucleos.head(10))
tabla_nucleos.to_csv(SALIDA / "nucleos_calientes.csv", index=False, encoding="utf-8-sig")

# Puntos calientes por tipo de incidente
resumen_tipo = []
for t in TOT:
    z, p = getis_ord(np.log1p(nodos[t] / nodos["area_km2"]), W_crimen)
    nodos[f"Gi_tipo_{t}"] = clasificar(z, p)
    h = nodos[f"Gi_tipo_{t}"] == "punto caliente"
    resumen_tipo.append({"tipo": NOMBRE_TIPO[t], "sectores_calientes": int(h.sum()),
                         "%_incidentes_del_tipo": 100 * nodos.loc[h, t].sum() / nodos[t].sum(),
                         "localidades_principales": ", ".join(nodos.loc[h, "localidad"].value_counts().head(4).index.str.title())})
display(pd.DataFrame(resumen_tipo))


# %% 7. Mapa de la capa de criminalidad

lon_min, lon_max = nodos["lon"].min() - 0.02, nodos["lon"].max() + 0.02
lat_min, lat_max = nodos["lat"].min() - 0.02, nodos["lat"].max() + 0.02
PASO, BW_KM = 0.001, 0.4
gx, gy = np.meshgrid(np.arange(lon_min, lon_max, PASO), np.arange(lat_min, lat_max, PASO))
KM_X = np.radians(1) * RADIO_TIERRA_KM * np.cos(np.radians(4.65))
KM_Y = np.radians(1) * RADIO_TIERRA_KM


def superficie(pesos):
    """Densidad por núcleo gaussiano (ancho de banda 400 m) ponderada por incidentes."""
    Z = np.zeros(gx.shape)
    for lo, la, w in zip(nodos["lon"], nodos["lat"], pesos):
        if w > 0:
            Z += w * np.exp(-(((gx - lo) * KM_X) ** 2 + ((gy - la) * KM_Y) ** 2) / (2 * BW_KM ** 2))
    Z /= 2 * np.pi * BW_KM ** 2
    return np.ma.masked_where(Z < 1e-3 * Z.max(), Z)


Z_total = superficie(nodos["total"].to_numpy())
pos_sec = dict(zip(nodos["CMIUSCAT"], zip(nodos["lon"], nodos["lat"])))
es_hot = nodos["Gi_tipo"].eq("punto caliente").to_numpy()

fig, ax = plt.subplots(figsize=(10, 12))
localidades.plot(ax=ax, facecolor="#f4f6f6", edgecolor="#922b21", linewidth=0.9, zorder=0)
im = ax.imshow(Z_total, extent=[lon_min, lon_max, lat_min, lat_max], origin="lower",
               cmap=CMAP_BOLETIN, alpha=0.85, zorder=1,
               vmin=0, vmax=np.percentile(Z_total.compressed(), 99.5))
ax.add_collection(LineCollection([[pos_sec[u], pos_sec[v]] for u, v in G_crimen.edges()],
                                 colors="#2c3e50", linewidths=0.3, alpha=0.25, zorder=2))
tam = 4 + 120 * nodos["total"] / nodos["total"].max()
ax.scatter(nodos.loc[~es_hot, "lon"], nodos.loc[~es_hot, "lat"], s=tam[~es_hot],
           color="#34495e", alpha=0.45, lw=0, zorder=3, label="Sector catastral")
ax.scatter(nodos.loc[es_hot, "lon"], nodos.loc[es_hot, "lat"], s=tam[es_hot],
           facecolor="#e3342f", edgecolor="k", lw=0.5, zorder=4, label="Punto caliente (Gi*, FDR 5 %)")
fig.colorbar(im, ax=ax, shrink=0.45, pad=0.01, label="Concentración de incidentes (por km²)")
ax.set(title=f"Red de criminalidad por sector catastral, Bogotá 2020 (r = {RADIO_KM} km)",
       xlim=(lon_min, lon_max), ylim=(lat_min, lat_max), xlabel="Longitud", ylabel="Latitud")
ax.set_aspect(1 / np.cos(np.radians(4.65)))
ax.legend(loc="lower left", fontsize=8)
guardar(fig, "mapa_red_criminalidad")
plt.show()


# %% 8. Capa escolar (exportada por red_colegios_bogota.py)

partes = []
for sufijo in ["oficial", "no_oficial"]:
    n = pd.read_csv(RESULTADOS_COLEGIOS / f"nodos_{sufijo}.csv", dtype={"COD_DANE": str})
    lisa = pd.read_csv(RESULTADOS_COLEGIOS / f"lisa_{sufijo}.csv", dtype={"COD_DANE": str})
    partes.append(n.merge(lisa[["COD_DANE", "TIPO_LISA"]], on="COD_DANE", how="left"))
colegios = pd.concat(partes, ignore_index=True)

redes_colegios = {}
for sufijo, nombre in [("oficial", "OFICIAL"), ("no_oficial", "NO OFICIAL")]:
    sub = colegios[colegios["naturaleza"] == nombre]
    G = nx.Graph()
    G.add_nodes_from(sub["COD_DANE"])
    aristas = pd.read_csv(RESULTADOS_COLEGIOS / f"aristas_{sufijo}.csv", dtype={"source": str, "target": str})
    G.add_edges_from(zip(aristas["source"], aristas["target"]))
    redes_colegios[nombre] = G

colegios["k_escolar"] = [redes_colegios[nat].degree(c) for c, nat in zip(colegios["COD_DANE"], colegios["naturaleza"])]
print("Colegios en la capa escolar:", len(colegios))
display(colegios.groupby("naturaleza")[["puntaje", "k_escolar"]].mean())


# %% 9. Red multicapa colegios-criminalidad
#
# Supra-adyacencia de dos capas:
#       | A_E   B  |      A_E: colegios (d_ij <= r),  A_C: sectores (d_st <= r)
#   A = |          |      B_is = 1 si d_is <= r  (acople espacial colegio-sector)
#       | B^T  A_C |
# Exposición del colegio i a cada tipo de incidente:
#   X_i = sum_s B_is n_s                   (incidentes a <= r)
#   rho_i = sum_s B_is n_s / sum_s B_is a_s (densidad de incidentes alrededor, por km²)

arbol_sec = BallTree(np.radians(nodos[["lat", "lon"]].to_numpy()), metric="haversine")
vecinos_inter = arbol_sec.query_radius(
    np.radians(colegios[["latitud", "longitud"]].to_numpy()), r=RADIO_KM / RADIO_TIERRA_KM)

filas_B = np.repeat(np.arange(len(colegios)), [len(v) for v in vecinos_inter])
cols_B = np.concatenate(vecinos_inter)
B = sparse.csr_matrix((np.ones(len(filas_B)), (filas_B, cols_B)), shape=(len(colegios), len(nodos)))

area = nodos["area_km2"].to_numpy()
area_vecindad = B @ area
colegios["n_sectores"] = np.asarray(B.sum(axis=1)).ravel()
for t in ["total"] + TOT:
    conteo = B @ nodos[t].to_numpy()
    colegios[f"X_{t}"] = conteo
    colegios[f"dens_{t}"] = np.divide(conteo, area_vecindad, out=np.full(len(colegios), np.nan),
                                      where=area_vecindad > 0)
colegios["cerca_punto_caliente"] = np.asarray(B @ es_hot.astype(float)).ravel() > 0
colegios["Gi_z_vecindad"] = np.divide(B @ nodos["Gi_z"].to_numpy(), colegios["n_sectores"],
                                      out=np.full(len(colegios), np.nan), where=colegios["n_sectores"] > 0)

# Supra-adyacencia completa (colegios oficiales + no oficiales en la capa escolar)
A_E = sparse.lil_matrix((len(colegios), len(colegios)))
indice_col = {c: i for i, c in enumerate(colegios["COD_DANE"])}
for G in redes_colegios.values():
    for u, v in G.edges():
        A_E[indice_col[u], indice_col[v]] = A_E[indice_col[v], indice_col[u]] = 1
A_C = nx.to_scipy_sparse_array(G_crimen, nodelist=ids_sec, format="csr")
A_supra = sparse.bmat([[A_E.tocsr(), B], [B.T, A_C]], format="csr")

resumen_multicapa = pd.DataFrame([
    {"capa": "Escolar", "nodos": A_E.shape[0], "aristas": int(A_E.sum() / 2)},
    {"capa": "Criminalidad", "nodos": A_C.shape[0], "aristas": int(A_C.sum() / 2)},
    {"capa": "Entre capas (B)", "nodos": "-", "aristas": int(B.sum())},
    {"capa": "Supra-red", "nodos": A_supra.shape[0], "aristas": int(A_supra.sum() / 2)},
])
display(resumen_multicapa)
print(f"Colegios con al menos un punto caliente a <= {RADIO_KM} km: "
      f"{colegios['cerca_punto_caliente'].sum()} de {len(colegios)} ({colegios['cerca_punto_caliente'].mean():.1%})")
print("Colegios sin sectores cercanos:", (colegios["n_sectores"] == 0).sum())


# %% 10. Visualización de la red multicapa

def plano(lon, lat, z, shear=0.5, flat=0.42):
    x = (np.asarray(lon) - lon_min) / (lon_max - lon_min)
    y = (np.asarray(lat) - lat_min) / (lat_max - lat_min)
    return x + shear * y, flat * y + z


fig, ax = plt.subplots(figsize=(12, 13))
zE, zC = 0.0, 0.8
for z, nombre in [(zE, "Capa escolar · colegios"), (zC, "Capa de criminalidad · sectores catastrales")]:
    esquinas = np.array([plano(x, y, z) for x, y in
                         [(lon_min, lat_min), (lon_max, lat_min), (lon_max, lat_max), (lon_min, lat_max)]])
    ax.add_patch(MplPolygon(esquinas, closed=True, facecolor="#fbfcfc", edgecolor="#aab7b8", zorder=0))
    ax.text(*plano(lon_max + 0.005, (lat_min + lat_max) / 2, z), nombre, fontsize=10, va="center")
    for geom in localidades.geometry:
        for poly in getattr(geom, "geoms", [geom]):
            xs, ys = poly.exterior.xy
            ax.plot(*plano(xs, ys, z), color="#d5d8dc", lw=0.5, zorder=1)

ys_, xs_ = np.where(~Z_total.mask)
sel = (ys_ % 2 == 0) & (xs_ % 2 == 0)
px, py = plano(gx[ys_[sel], xs_[sel]], gy[ys_[sel], xs_[sel]], zC)
ax.scatter(px, py, c=Z_total[ys_[sel], xs_[sel]], cmap=CMAP_BOLETIN, s=1.6, marker="s", lw=0,
           vmin=0, vmax=np.percentile(Z_total.compressed(), 99.5), zorder=1.5)
xyC = np.column_stack(plano(nodos["lon"], nodos["lat"], zC))
ax.scatter(xyC[~es_hot, 0], xyC[~es_hot, 1], s=3, color="#34495e", alpha=0.5, zorder=3)
ax.scatter(xyC[es_hot, 0], xyC[es_hot, 1], s=9, facecolor="#e3342f", edgecolor="k", lw=0.3, zorder=4)

xyE = np.column_stack(plano(colegios["longitud"], colegios["latitud"], zE))
sc = ax.scatter(xyE[:, 0], xyE[:, 1], c=colegios["z"], cmap="plasma", vmin=-3, vmax=3, s=7, zorder=3)

muestra = colegios.sample(120, random_state=3).index
segmentos = [[xyE[i], xyC[s]] for i in muestra for s in vecinos_inter[i][:: max(1, len(vecinos_inter[i]) // 4)]]
ax.add_collection(LineCollection(segmentos, colors="#d4ac0d", linewidths=0.3, alpha=0.35, zorder=2))
ax.plot([], [], color="#d4ac0d", lw=1, label=f"Arista colegio-sector (d ≤ {RADIO_KM} km, muestra)")
ax.scatter([], [], s=20, facecolor="#e3342f", edgecolor="k", label="Sector caliente (Gi*)")
ax.legend(loc="upper left", frameon=False, fontsize=8)
fig.colorbar(sc, ax=ax, orientation="horizontal", shrink=0.45, pad=0.01, aspect=35,
             label="Puntaje Saber 11 normalizado (Z-score)")
ax.set_title("Red multicapa: colegios acoplados a la red de criminalidad por sector catastral", fontsize=12)
ax.set_aspect("equal")
ax.axis("off")
guardar(fig, "red_multicapa")
plt.show()


# %% 11. ¿La criminalidad alrededor del colegio se relaciona con su puntaje?
#
# Spearman (por rangos) entre el puntaje y la densidad de incidentes alrededor del colegio.
# Como ambas variables tienen autocorrelación espacial, el p-valor usual sobreestima la
# significancia. Se corrige con un tamaño de muestra efectivo (aproximación de Clifford et al. 1989):
#       N_eff ≈ N (1 - I_x I_y) / (1 + I_x I_y)
# donde I_x, I_y son los I de Moran de cada variable sobre la red escolar.
# También se reporta la correlación parcial controlando por la densidad de colegios (k_i),
# que separa el efecto "zona densa" del efecto "zona violenta".

def moran(x, A):
    """I de Moran con pesos estandarizados por fila (w_ij = A_ij / k_i)."""
    k = np.asarray(A.sum(axis=1)).ravel()
    W = sparse.diags(np.divide(1.0, k, out=np.zeros_like(k), where=k > 0)) @ A
    z = x - x.mean()
    return (k > 0).sum() / W.sum() * (z @ (W @ z)) / (z @ z)


def spearman_parcial(x, y, control):
    rx, ry, rc = (stats.rankdata(v) for v in (x, y, control))
    res_x = rx - np.polyval(np.polyfit(rc, rx, 1), rc)
    res_y = ry - np.polyval(np.polyfit(rc, ry, 1), rc)
    return stats.pearsonr(res_x, res_y)[0]


def p_corregido(rho, n_eff):
    t = rho * np.sqrt(max(n_eff - 2, 1) / (1 - rho ** 2))
    return 2 * stats.t.sf(abs(t), df=max(n_eff - 2, 1))


filas = []
for nombre, G in redes_colegios.items():
    sub = colegios[(colegios["naturaleza"] == nombre) & colegios["dens_total"].notna()]
    nodos_g = sub["COD_DANE"].tolist()
    A = nx.to_scipy_sparse_array(G.subgraph(nodos_g), nodelist=nodos_g, format="csr").astype(float)
    P = sub["puntaje"].to_numpy()
    I_P = moran(P, A)
    for t in ["total"] + TOT:
        x = np.log1p(sub[f"dens_{t}"].to_numpy())
        rho, p_ingenuo = stats.spearmanr(P, x)
        I_x = moran(x, A)
        n_eff = len(P) * (1 - I_P * I_x) / (1 + I_P * I_x)
        filas.append({
            "RED": nombre, "tipo": NOMBRE_TIPO[t], "N": len(P),
            "rho": rho, "p_ingenuo": p_ingenuo,
            "I_Moran_P": I_P, "I_Moran_delito": I_x, "N_eff": n_eff,
            "p_corregido": p_corregido(rho, n_eff),
            "rho_parcial_k": spearman_parcial(P, x, sub["k_escolar"].to_numpy()),
        })

tabla_corr = pd.DataFrame(filas)
display(tabla_corr)
tabla_corr.to_csv(SALIDA / "correlacion_puntaje_criminalidad.csv", index=False, encoding="utf-8-sig")

matriz = tabla_corr.pivot(index="tipo", columns="RED", values="rho").reindex(
    [NOMBRE_TIPO[t] for t in ["total"] + TOT])
signif = tabla_corr.pivot(index="tipo", columns="RED", values="p_corregido").reindex(matriz.index)
etiquetas = matriz.round(2).astype(str) + np.where(signif < 0.05, "*", "")
fig, ax = plt.subplots(figsize=(6, 6))
sns.heatmap(matriz, annot=etiquetas, fmt="", cmap="RdBu_r", center=0, vmin=-0.6, vmax=0.6,
            cbar_kws={"label": "ρ de Spearman"}, ax=ax)
ax.set(title="Puntaje Saber 11 vs densidad de incidentes a ≤ 1.5 km\n(* p < 0.05 con N efectivo)",
       xlabel="", ylabel="")
plt.tight_layout()
guardar(fig, "heatmap_correlacion_criminalidad")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for ax, (nombre, sub) in zip(axes, colegios.dropna(subset=["dens_total"]).groupby("naturaleza")):
    x = np.log1p(sub["dens_total"])
    ax.scatter(x, sub["puntaje"], s=10, alpha=0.35)
    bins = pd.qcut(x, q=10, duplicates="drop")
    medias = sub.groupby(bins, observed=True)["puntaje"].agg(["mean", "sem"])
    centros = x.groupby(bins, observed=True).mean()
    ax.errorbar(centros, medias["mean"], yerr=medias["sem"], color="crimson", marker="o",
                capsize=3, label="Media por decil")
    fila = tabla_corr[(tabla_corr["RED"] == nombre) & (tabla_corr["tipo"] == "Total")].iloc[0]
    ax.set(title=f"{nombre.capitalize()}: ρ = {fila['rho']:.2f} (p_corr = {fila['p_corregido']:.3f})",
           xlabel="log(1 + incidentes/km² a ≤ 1.5 km)", ylabel="Puntaje global promedio")
    ax.legend()
plt.tight_layout()
guardar(fig, "puntaje_vs_criminalidad")
plt.show()


# %% 12. Colegios junto a puntos calientes y clústeres LISA

def delta_cliff(a, b):
    """Tamaño del efecto no paramétrico: P(a > b) - P(a < b), entre -1 y 1."""
    a, b = np.asarray(a), np.asarray(b)
    return (np.sign(a[:, None] - b[None, :])).mean()


filas = []
for nombre, sub in colegios.groupby("naturaleza"):
    cerca = sub.loc[sub["cerca_punto_caliente"], "puntaje"]
    lejos = sub.loc[~sub["cerca_punto_caliente"], "puntaje"]
    U, p = stats.mannwhitneyu(cerca, lejos)
    filas.append({"RED": nombre, "n_cerca": len(cerca), "n_lejos": len(lejos),
                  "P_medio_cerca": cerca.mean(), "P_medio_lejos": lejos.mean(),
                  "diferencia": cerca.mean() - lejos.mean(),
                  "delta_Cliff": delta_cliff(cerca, lejos), "p_MannWhitney": p})
tabla_hot = pd.DataFrame(filas)
display(tabla_hot)
tabla_hot.to_csv(SALIDA / "puntaje_cerca_puntos_calientes.csv", index=False, encoding="utf-8-sig")

orden_lisa = ["Alto-Alto", "Bajo-Alto", "No significativo", "Alto-Bajo", "Bajo-Bajo"]
lisa_sub = colegios[colegios["TIPO_LISA"].isin(orden_lisa)].dropna(subset=["dens_total"])
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
filas = []
for ax, (nombre, sub) in zip(axes, lisa_sub.groupby("naturaleza")):
    sns.boxplot(data=sub, x="TIPO_LISA", y=np.log1p(sub["dens_total"]),
                order=[o for o in orden_lisa if o in sub["TIPO_LISA"].unique()], ax=ax)
    grupos = [np.log1p(g["dens_total"]) for _, g in sub.groupby("TIPO_LISA") if len(g) >= 3]
    H, p = stats.kruskal(*grupos)
    aa = sub.loc[sub["TIPO_LISA"] == "Alto-Alto", "dens_total"]
    bb = sub.loc[sub["TIPO_LISA"] == "Bajo-Bajo", "dens_total"]
    filas.append({"RED": nombre, "H_Kruskal": H, "p": p,
                  "dens_mediana_Alto-Alto": aa.median(), "dens_mediana_Bajo-Bajo": bb.median(),
                  "delta_Cliff(BB vs AA)": delta_cliff(bb, aa) if len(aa) and len(bb) else np.nan})
    ax.set(title=f"{nombre.capitalize()} (Kruskal-Wallis p = {p:.3g})",
           xlabel="Clúster LISA del puntaje", ylabel="log(1 + incidentes/km² a ≤ 1.5 km)")
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
guardar(fig, "criminalidad_por_lisa")
plt.show()

tabla_lisa = pd.DataFrame(filas)
display(tabla_lisa)
tabla_lisa.to_csv(SALIDA / "criminalidad_por_lisa.csv", index=False, encoding="utf-8-sig")


# %% 13. Escala de localidad (n = 19)

por_localidad = (
    colegios.groupby(["localidad", "naturaleza"])["puntaje"].mean().unstack()
    .join(nodos.groupby("localidad").agg(incidentes=("total", "sum"), area_km2=("area_km2", "sum")))
)
por_localidad["densidad_incidentes"] = por_localidad["incidentes"] / por_localidad["area_km2"]
display(por_localidad)

fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
filas = []
for ax, nombre in zip(axes, ["OFICIAL", "NO OFICIAL"]):
    d = por_localidad.dropna(subset=[nombre])
    rho, p = stats.spearmanr(d["densidad_incidentes"], d[nombre])
    filas.append({"RED": nombre, "n_localidades": len(d), "rho": rho, "p": p})
    ax.scatter(d["densidad_incidentes"], d[nombre])
    for loc, fila in d.iterrows():
        ax.annotate(loc.title(), (fila["densidad_incidentes"], fila[nombre]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set(title=f"{nombre.capitalize()}: ρ = {rho:.2f} (p = {p:.3f})",
           xlabel="Incidentes por km² en la localidad (log)", ylabel="Puntaje promedio de los colegios")
plt.tight_layout()
guardar(fig, "localidades_puntaje_criminalidad")
plt.show()

tabla_localidad = pd.DataFrame(filas)
display(tabla_localidad)
tabla_localidad.to_csv(SALIDA / "correlacion_localidades.csv", index=False, encoding="utf-8-sig")


# %% 14. Exportar

nodos.round(5).to_csv(SALIDA / "nodos_red_sectores.csv", index=False, encoding="utf-8-sig")
nx.to_pandas_edgelist(G_crimen).to_csv(SALIDA / "aristas_red_sectores.csv", index=False, encoding="utf-8-sig")
colegios.to_csv(SALIDA / "colegios_exposicion_criminalidad.csv", index=False, encoding="utf-8-sig")
sparse.save_npz(SALIDA / "supra_adyacencia.npz", A_supra)
print("Archivos en", SALIDA)
print(sorted(p.name for p in SALIDA.iterdir()))
