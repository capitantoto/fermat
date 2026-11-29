"""
Ilustraciones de la primera parte de la defensa.

- `paseos-espirales-{euclidea,fermat}-NNN.png`: cien paseos al azar sobre el grafo
  completo de `espirales_lo`, desde un mismo punto, saltando a cada observación con
  probabilidad inversamente proporcional a su distancia. Cada salto de Fermat se dibuja
  por su camino mínimo, con un cuadro por cantidad de pasos (0, 10, 30 y 100). El
  euclídeo cambia de brazo seguido; el de Fermat, casi nunca.
- `resumen-{fkdc,fkn}.svg`: en los 20 datasets de la tesis, si el clasificador es
  mejor, igual o peor que su versión euclídea y que el mejor de los demás. Como en las
  tablas resumen de la tesis, A es peor que B si la mediana de A queda por debajo del
  primer cuartil de B; diferencias de medianas menores a `tolerancia` son empates.

Todo se escribe en `docs/img/defensa/`. Uso, desde la raíz del repositorio:
    uv run python scripts/ilustraciones_defensa.py
"""

import logging
import sys

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.sparse.csgraph import shortest_path  # noqa: E402

from fkdc import config, dir_raiz  # noqa: E402
from fkdc.datasets import hacer_espirales  # noqa: E402
from fkdc.fermat import euclidean  # noqa: E402

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger("ilustraciones_defensa")

dir_img = dir_raiz / "docs/img/defensa"
dir_anim = dir_img / "anim"
semilla = 1312
alfa_fermat = 3
vecinos = [1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 100]
tinta, regla = "#1b1f23", "#d9dcdf"
colores_clase = ["#2c7bb6", "#d7191c"]


def guardar(fig, nombre):
    ruta = dir_img / nombre
    fig.savefig(ruta, bbox_inches="tight", transparent=True)
    plt.close(fig)
    logger.info("Escrito %s", ruta.relative_to(dir_raiz))


def paseos_espirales(paseos=100, cuadros=(0, 10, 30, 100), alfa=4):
    """Paseos al azar con saltos de probabilidad proporcional a 1 / distancia.

    Un cuadro por cantidad de pasos en `cuadros`, para recorrerlos uno por clic: el
    primero, sin paseos, muestra solo las espirales.
    """
    X, y = hacer_espirales(n_samples=config.n_muestras, noise=0.1, random_state=semilla)
    radios = np.linalg.norm(X, axis=1)
    candidatos = np.flatnonzero(y == 0)
    origen = candidatos[np.argmin(np.abs(radios[candidatos] - np.median(radios)))]
    euclidea = euclidean(X)
    fermat, predecesores = shortest_path(
        euclidea**alfa, directed=False, return_predecessors=True
    )
    pasos = max(cuadros)
    for nombre, distancias in [("euclidea", euclidea), ("fermat", fermat)]:
        pesos = np.divide(
            1, distancias, out=np.zeros_like(distancias), where=distancias > 0
        )
        transicion = pesos / pesos.sum(1, keepdims=True)
        rng = np.random.default_rng(semilla)
        trayectorias = np.empty((paseos, pasos + 1), dtype=int)
        trayectorias[:, 0] = origen
        for paseo in range(paseos):
            for paso in range(pasos):
                i = trayectorias[paseo, paso]
                trayectorias[paseo, paso + 1] = rng.choice(len(X), p=transicion[i])
        for cuadro in cuadros:
            fig, ax = plt.subplots(figsize=(6, 6))
            ax.scatter(*X.T, c=[colores_clase[c] for c in y], s=10, alpha=0.35, lw=0)
            for paseo in trayectorias[:, : cuadro + 1]:
                for i, j in zip(paseo[:-1], paseo[1:], strict=True):
                    tramo = [j]
                    if nombre == "fermat":
                        while tramo[-1] != i:
                            tramo.append(predecesores[i, tramo[-1]])
                    else:
                        tramo.append(i)
                    ax.plot(*X[tramo].T, color=tinta, lw=0.6, alpha=0.06, zorder=2)
            ax.scatter(
                *X[origen], marker="*", s=320, c="gold", edgecolors=tinta, zorder=4
            )
            recorridas = trayectorias[:, : cuadro + 1]
            cambios = (y[recorridas[:, 1:]] != y[recorridas[:, :-1]]).sum() / paseos
            logger.info(
                "%s, %d pasos: %.1f cambios de brazo por paseo", nombre, cuadro, cambios
            )
            ax.set_aspect("equal")
            ax.set_axis_off()
            ruta = dir_img / f"paseos-espirales-{nombre}-{cuadro:03d}.png"
            fig.savefig(ruta, bbox_inches="tight", transparent=True, dpi=150)
            plt.close(fig)
            logger.info("Escrito %s", ruta.relative_to(dir_raiz))


crudas_tesis = [
    "lunas_lo", "circulos_lo", "espirales_lo", "lunas_hi", "circulos_hi",
    "espirales_hi", "eslabones_0", "helices_0", "hueveras_0", "pionono_0",
    "eslabones_12", "helices_12", "hueveras_12", "pionono_12", "anteojos",
    "iris", "pinguinos", "vino", "digitos", "mnist",
]  # fmt: skip


# Los rótulos de `docs/defensa.typ`
rotulos = {
    "fkdc": "fKDC", "kdc": "KDC", "fkn": "fkNN", "kn": "kNN",
    "gnb": "GNB", "lr": "LR", "gbt": "GBT", "svc": "SVC",
}  # fmt: skip


def veredicto(a, b, tolerancia=0.005):
    """Mejor, igual o peor, para los R² de A contra los de B."""
    if abs(np.median(a) - np.median(b)) < tolerancia:
        return "igual"
    if np.median(b) < np.percentile(a, 25):
        return "mejor"
    if np.median(a) < np.percentile(b, 25):
        return "peor"
    return "igual"


def resumen(clf, par):
    """Fila de veredictos de `clf` contra `par` y contra el mejor de los demás."""
    corridas = pd.read_csv(dir_raiz / "sandbox/heroica/corridas-v5.csv")
    marcas = {
        "mejor": ("^", "#1a9641"),
        "igual": ("o", "#9a9ea4"),
        "peor": ("v", "#d7191c"),
    }
    fig, ax = plt.subplots(figsize=(13, 3.4))
    for x, dataset in enumerate(crudas_tesis):
        r2 = {
            k: g.r2.dropna().to_numpy()
            for k, g in corridas[corridas.dataset.eq(dataset)].groupby("clf")
        }
        medianas = {k: np.median(v) for k, v in r2.items() if len(v) and k != clf}
        mejor_otro = max(medianas, key=medianas.get)
        for fila, rival in [(1, par), (0, mejor_otro)]:
            marcador, color = marcas[veredicto(r2[clf], r2[rival])]
            ax.scatter(x, fila, marker=marcador, s=260, color=color, lw=0)
        ax.text(
            x,
            -0.42,
            rotulos[mejor_otro],
            ha="center",
            va="top",
            fontsize=10,
            color=tinta,
            family="monospace",
        )
    for corte in [2.5, 5.5, 9.5, 13.5]:
        ax.axvline(corte, color=regla, lw=1)
    ax.set_xticks(range(len(crudas_tesis)))
    ax.set_xticklabels(
        crudas_tesis, rotation=45, ha="left", family="monospace", fontsize=11
    )
    ax.xaxis.tick_top()
    ax.set_yticks(
        [1, 0], [f"vs. {rotulos[par]}", "vs. el mejor\nde los demás"], fontsize=12
    )
    ax.set_ylim(-0.75, 1.5)
    ax.set_xlim(-0.6, len(crudas_tesis) - 0.4)
    ax.tick_params(length=0)
    for borde in ax.spines.values():
        borde.set_visible(False)
    guardar(fig, f"resumen-{clf}.svg")


ilustraciones = {
    "paseos": lambda: paseos_espirales(),
    "resumen": lambda: (resumen("fkdc", "kdc"), resumen("fkn", "kn")),
}


def main():
    """Sin argumentos, todas; si no, solo las nombradas."""
    for nombre in sys.argv[1:] or ilustraciones:
        ilustraciones[nombre]()


if __name__ == "__main__":
    main()
