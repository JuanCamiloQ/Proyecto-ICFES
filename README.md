# Proyecto-ICFES
# La red escolar de Bogotá: desempeño en Saber 11 frente a la geografía de la delincuencia

**Laura A. Pulecio Barbosa · Juan C. Quintero Vasquez**
Introducción a la Sociofísica · Universidad Nacional de Colombia · 2026

## Resultados principales

**1. Los colegios cercanos tienen puntajes parecidos.** La asortatividad de Newman en el puntaje es positiva y significativa frente a un modelo nulo de permutación (999 réplicas):

| Red | N | ⟨k⟩ | S_max/N | r (asortatividad) | z | I de Moran |
|---|---|---|---|---|---|---|
| Oficial | 361 | 7.7 | 0.70 | **0.22** | 8.2 | 0.21 |
| No oficial | 760 | 18.6 | 0.95 | **0.09** | 8.0 | 0.09 |

El clustering local no se asocia con el puntaje (ρ ≈ 0). Lo que importa es *con quién* está conectado un colegio, no *qué tan agrupado* está. Las comunidades de la red explican el 22 % (oficial) y el 14 % (no oficial) de la varianza del puntaje, frente a un 5 % y un 2 % esperados por azar.

**2. La homofilia tiene una escala característica.** En los colegios oficiales, la asortatividad alcanza su máximo en r ≈ 1.5 km, cerca del umbral de percolación. En los no oficiales es de muy corto alcance.

<p align="center">
  <img src="figures/colegios/barrido_radio.png" width="90%">
</p>

**3. Los clústeres de bajo desempeño coinciden con los puntos calientes del delito.** Los colegios con un sector caliente (Getis–Ord Gi*) a ≤ 1.5 km obtienen 16 puntos menos (no oficiales, δ de Cliff = −0.32) y 5 puntos menos (oficiales, δ = −0.21). Los clústeres LISA Bajo-Bajo tienen alrededor una densidad de incidentes 4 veces (no oficial) y 1.5 veces (oficial) mayor que los Alto-Alto.

**4. La escala importa.** Agregada por localidad (n = 19), la relación se debilita e incluso cambia de signo en los colegios oficiales (ρ = +0.50). Es un caso de falacia ecológica / problema de la unidad de área modificable (MAUP), y motiva trabajar a escala de barrio.

> Estos resultados describen **coincidencia espacial, no causalidad**: puntaje y criminalidad siguen el mismo gradiente socioeconómico norte–sur de la ciudad.

## Método

| Paso | Detalle |
|---|---|
| Datos escolares | Saber 11 2020-2 (ICFES), Bogotá (DANE 11001), promedio por establecimiento |
| Georreferenciación | Directorios MEN y SED, con OpenStreetMap / ArcGIS como respaldo; localidad por unión espacial |
| Capa escolar | Hay una arista si d_ij ≤ r = 1.5 km (Haversine, BallTree); una red oficial y otra no oficial |
| Correlación red–puntaje | Asortatividad de Newman, I de Moran, LISA, Spearman (k_i, C_i), comunidades de Louvain (η²), barrido de r |
| Capa de criminalidad | Incidentes 123 por sector catastral, 2020 (SDSCJ); red con r = 1.5 km; Gi* con FDR 5 % |
| Red multicapa | Supra-adyacencia con acople B_is = 1[d_is ≤ r]; exposición = densidad de incidentes a ≤ r |
| Correlación puntaje–delito | Spearman con N efectivo (Clifford et al. 1989), correlación parcial por k_i, Mann-Whitney, δ de Cliff |


## Referencias

- M. E. J. Newman, *Assortative mixing in networks*, Phys. Rev. Lett. **89**, 208701 (2002).
- L. Anselin, *Local indicators of spatial association — LISA*, Geogr. Anal. **27**, 93 (1995).
- J. K. Ord y A. Getis, *Local spatial autocorrelation statistics*, Geogr. Anal. **27**, 286 (1995).
- P. Clifford, S. Richardson y D. Hémon, *Assessing the significance of the correlation between two spatial processes*, Biometrics **45**, 123 (1989).
- M. Newman, *Networks*, Oxford University Press (2018).

## Uso de IA

Se usaron herramientas de inteligencia artificial como apoyo para la estructura del código y la georreferenciación. 
