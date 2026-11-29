"""
Figuras y tablas de la segunda parte de la defensa (posteriores a la entrega).

Lee la corrida heroica (`sandbox/heroica`: contrastes de Wilcoxon e infos) y escribe
SVG en `docs/img/defensa/` y CSV en `docs/data/defensa/`, que `docs/defensa.typ` usa.

Uso, desde la raíz del repositorio, después de `scripts/wilcoxon.py`:
    .venv/bin/python scripts/figuras_defensa.py [calibracion] [mapa] [nuevos]
"""

import logging
import sys

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fkdc import campanias, dir_raiz  # noqa: E402

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger("figuras_defensa")

dir_heroica = dir_raiz / "sandbox/heroica"
dir_img = dir_raiz / "docs/img/defensa"
dir_data = dir_raiz / "docs/data/defensa"
crudas_tesis = [
    "lunas_lo", "circulos_lo", "espirales_lo", "lunas_hi", "circulos_hi",
    "espirales_hi", "eslabones_0", "helices_0", "hueveras_0", "pionono_0",
    "eslabones_12", "helices_12", "hueveras_12", "pionono_12", "mnist",
    "anteojos", "iris", "pinguinos", "vino", "digitos",
]  # fmt: skip
alfa = 0.05
tinta, tinta_2, regla = "#1b1f23", "#55595f", "#d9dcdf"
colores = {  # paleta categórica de referencia, orden fijo
    "fkdc": "#2a78d6",
    "tabpfn": "#eb6834",
    "kdc_ard": "#1baf7a",
    "superlearner": "#4a3aa7",
}
marcadores = {"fkdc": "o", "tabpfn": "D", "kdc_ard": "s", "superlearner": "^"}
etiquetas = {
    "fkdc": "fKDC",
    "tabpfn": "TabPFN-3.5",
    "kdc_ard": "KDC con un ancho por variable",
    "superlearner": "superlearner clásico",
}

plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.edgecolor": regla,
        "axes.labelcolor": tinta_2,
        "xtick.color": tinta_2,
        "ytick.color": tinta_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def pares_wilcoxon():
    return pd.read_csv(dir_heroica / "wilcoxon/pares.csv")


def par(pares, metrica, variante, a, b):
    """Fila del par (a, b) orientada como a − b."""
    q = pares[pares.metrica.eq(metrica) & pares.variante.eq(variante)]
    directo = q[q.a.eq(a) & q.b.eq(b)]
    if len(directo):
        return directo.iloc[0].to_dict()
    r = q[q.a.eq(b) & q.b.eq(a)].iloc[0].to_dict()
    r["hl"], r["hl_bajo"], r["hl_alto"] = -r["hl"], -r["hl_alto"], -r["hl_bajo"]
    return r


def fkdc_kdc_crudo_templado(pares):
    """Diferencia de Hodges–Lehmann fkdc − kdc con IC 95 %, crudo y templado."""
    filas = []
    for v in crudas_tesis:
        for metrica in ("r2", "r2_temp"):
            r = par(pares, metrica, v, "fkdc", "kdc_exacto")
            filas.append(
                {
                    "dataset": v,
                    "metrica": metrica,
                    "hl": r["hl"],
                    "bajo": r["hl_bajo"],
                    "alto": r["hl_alto"],
                    "holm": r["holm_tesis"],
                }
            )
    tabla = pd.DataFrame(filas)
    tabla.to_csv(dir_data / "fkdc-kdc-crudo-templado.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    ys = np.arange(len(crudas_tesis))[::-1]
    for desplazo, metrica, relleno, nombre in (
        (0.17, "r2", True, "R² crudo"),
        (-0.17, "r2_temp", False, "R² templado"),
    ):
        t = tabla[tabla.metrica.eq(metrica)].set_index("dataset").loc[crudas_tesis]
        y = ys + desplazo
        ax.hlines(y, t.bajo, t.alto, color=colores["fkdc"], lw=1.6)
        signif = t.holm < alfa
        ax.scatter(
            t.hl,
            y,
            s=38,
            marker="o",
            facecolor=colores["fkdc"] if relleno else "white",
            edgecolor=colores["fkdc"],
            lw=1.6,
            zorder=3,
            label=nombre,
        )
        for yi, hi, sig in zip(y, t.alto, signif, strict=True):
            if sig:
                ax.text(hi + 0.004, yi, "*", va="center", color=tinta, fontsize=12)
    ax.axvline(0, color=tinta_2, lw=1, ls=(0, (3, 3)))
    ax.axvspan(-0.01, 0.01, color="#e9e8e4", zorder=0)
    ax.set_yticks(ys, crudas_tesis, fontfamily="monospace", fontsize=10)
    ax.set_xlabel("fKDC − KDC exacto (Hodges–Lehmann, IC 95 %)")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", color=regla, lw=0.6)
    fig.tight_layout()
    fig.savefig(dir_img / "fkdc-kdc-crudo-templado.svg")
    plt.close(fig)


def mapa_tabpfn(techo=0.99995):
    """Mediana de R² crudo por dataset: fkdc, dos clásicos y TabPFN (100 semillas)."""
    c = campanias.campania(
        "heroica", ("tesis", "compendio", "fundacionales", "clasicos")
    )
    corridas = campanias.corridas(c)
    clfs = ["fkdc", "kdc_ard", "superlearner", "tabpfn"]
    medianas = (
        corridas[corridas.clf.isin(clfs) & corridas.variante.isin(crudas_tesis)]
        .groupby(["variante", "clf"])
        .agg(mediana=("r2", "median"), n=("r2", "size"))
        .reset_index()
    )
    medianas.to_csv(dir_data / "mapa-tabpfn.csv", index=False)
    tabla = medianas.pivot(index="variante", columns="clf", values="mediana").reindex(
        crudas_tesis
    )
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    ys = np.arange(len(crudas_tesis))[::-1]
    for y, (_, fila) in zip(ys, tabla.iterrows(), strict=True):
        presentes = fila.dropna()
        ax.hlines(y, presentes.min(), presentes.max(), color=regla, lw=2, zorder=1)
    for k, clf in enumerate(clfs):
        if clf not in tabla:
            continue
        ax.scatter(
            tabla[clf].clip(lower=-0.05),
            ys + (k - 1.5) * 0.06,
            s=44,
            marker=marcadores[clf],
            color=colores[clf],
            edgecolor="white",
            lw=0.8,
            zorder=3,
            label=etiquetas[clf],
        )
    ax.set_yticks(ys, crudas_tesis, fontfamily="monospace", fontsize=10)
    # Escala en -log10(1 - R²): separa el pelotón cerca de 1 sin aplastar los ceros
    ax.set_xscale(
        "function",
        functions=(
            lambda r: -np.log10(1 - np.minimum(r, techo)),
            lambda u: 1 - 10.0**-u,
        ),
    )
    marcas = [0, 0.5, 0.9, 0.99, 0.999, 0.9999]
    ax.set_xticks(marcas, [f"{m:g}" for m in marcas])
    ax.set_xlabel("R² crudo, mediana sobre 100 semillas, en escala de −log(1 − R²)")
    ax.set_xlim(-0.06, techo)
    ax.grid(axis="x", color=regla, lw=0.6)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
        ncol=2,
        fontsize=9.5,
    )
    fig.tight_layout()
    fig.savefig(dir_img / "mapa-tabpfn.svg")
    plt.close(fig)
    return tabla


def datasets_nuevos(semilla=1312):
    """Dispersión en las tres primeras coordenadas de cuatro variedades nuevas."""
    from fkdc.variedades import variedades

    for nombre in ["nudos_800", "paralelas_4", "esfera_2", "lissajous"]:
        variedad = variedades[nombre]
        X, y = variedad.fabrica(random_state=semilla, **variedad.params)
        fig = plt.figure(figsize=(4, 4))
        ax = fig.add_subplot(projection="3d")
        ax.scatter(
            *X[:, :3].T, c=np.where(y == y.min(), "#2c7bb6", "#d7191c"), s=4, lw=0
        )
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        fig.savefig(
            dir_img / f"nuevo-{nombre}.svg", bbox_inches="tight", transparent=True
        )
        plt.close(fig)


def main():
    """Sin argumentos, todas las figuras; si no, solo las nombradas."""
    dir_img.mkdir(parents=True, exist_ok=True)
    dir_data.mkdir(parents=True, exist_ok=True)
    pedidas = set(sys.argv[1:])
    if not pedidas or "calibracion" in pedidas:
        fkdc_kdc_crudo_templado(pares_wilcoxon())
    if not pedidas or "mapa" in pedidas:
        logger.info("Mapa TabPFN:\n%s", mapa_tabpfn().round(3).to_string())
    if not pedidas or "nuevos" in pedidas:
        datasets_nuevos()


if __name__ == "__main__":
    main()
