"""
Experimentos motivados por las preguntas del jurado en la defensa.

- `circulo`: dos clases sobre la circunferencia unidad ($d_MM = 1$), con densidades de
  von Mises opuestas y tamaños 400 y 100 (y 400 y 400 de control). Como la regla de
  Bayes es conocida, mide cuánto sesga a f-KDC la escala $N_i^{-beta}$ de la distancia
  de Fermat muestral, y cuánto lo corrige reescalar por $N_i^beta$ con el $d_MM$
  correcto o submuestrear.
- `esfera`: tres clases sobre una misma variedad, la esfera $S^2$, con densidades de
  von Mises-Fisher (no uniformes). Como allí la densidad de volumen tiene forma cerrada
  (Henry y Rodríguez, 2009), compara el clasificador por núcleos con distancia
  geodésica con y sin ese factor, el euclídeo y f-KDC, contra la regla de Bayes, y
  mide cuánto integra sobre la esfera lo que cada uno estima.

En ambos, los hiperparámetros se eligen por validación cruzada de 5 pliegos sobre la
log-verosimilitud, sin regla de parsimonia. Las tablas por semilla y sus resúmenes se
escriben en `docs/data/posdefensa/`. Uso, desde la raíz del repositorio:
    uv run python scripts/experimentos_jurado.py [circulo] [esfera]
"""

import logging
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import vonmises_fisher
from sklearn.model_selection import StratifiedKFold

from fkdc import dir_raiz
from fkdc.fermat import SampleFermatDistance

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s", level=logging.INFO
)
logger = logging.getLogger("experimentos_jurado")

dir_datos = dir_raiz / "docs/data/posdefensa"
PISO_LOG = np.log(1e-323)


def probas(logpuntajes):
    """Normaliza log-puntajes (n, K, ...) entre clases."""
    return np.exp(logpuntajes - logsumexp(logpuntajes, axis=1, keepdims=True))


def logvero_cv(logpuntajes_de, X, y, semilla):
    """Log-verosimilitud de validación, sumada en 5 pliegos, por hiperparámetro."""
    total = 0
    pliegos = StratifiedKFold(5, shuffle=True, random_state=semilla)
    for entreno, valido in pliegos.split(X, y):
        p = probas(logpuntajes_de(X[entreno], y[entreno], X[valido]))
        aciertos = p[np.arange(len(valido)), y[valido]]
        total = total + np.log(np.clip(aciertos, 1e-15, 1)).sum(0)
    return total


# --- Círculo: desbalance de clases con la regla de Bayes conocida ---

KAPPA_CIRCULO = 1.5
ANCHOS_CIRCULO = np.logspace(-4, 1, 41)
# A, regla de la tesis; B, reescalada por $N_i^beta$; C, grafo submuestreado;
# D, muestra submuestreada
VARIANTES_CIRCULO = ("A", "B", "C", "D")


def muestra_circulo(rng, n0, n1):
    angulos = np.concatenate(
        [rng.vonmises(0, KAPPA_CIRCULO, n0), rng.vonmises(np.pi, KAPPA_CIRCULO, n1)]
    )
    y = np.r_[np.zeros(n0, int), np.ones(n1, int)]
    return np.c_[np.cos(angulos), np.sin(angulos)], y, angulos


def logpuntajes_circulo(X, y, X_eval, alfa, variante, rng):
    """Log-puntajes (n, 2, n_h) de f-KDC en cada variante.

    A es la regla de la tesis; B multiplica la distancia de cada clase por $N_i^beta$,
    con $beta = (alfa - 1) / d_MM$ y $d_MM = 1$; C submuestrea el grafo de cada clase
    al tamaño de la menor y conserva las proporciones de clase; D submuestrea también
    las proporciones.
    """
    n = np.bincount(y, minlength=2)
    salida = np.empty((len(X_eval), 2, len(ANCHOS_CIRCULO)))
    for k in (0, 1):
        X_k = X[y == k]
        if variante in "CD":
            X_k = X_k[rng.choice(len(X_k), n.min(), replace=False)]
        distancias = SampleFermatDistance(Q=X_k, alpha=alfa)(X_eval)
        if variante == "B":
            distancias = distancias * n[k] ** (alfa - 1)
        nucleos = -0.5 * (distancias[:, :, None] / ANCHOS_CIRCULO) ** 2
        proporcion = 0.5 if variante == "D" else n[k] / n.sum()
        salida[:, k, :] = (
            np.log(proporcion) - np.log(len(X_k)) + logsumexp(nucleos, axis=1)
        )
    return np.maximum(salida, PISO_LOG)


def circulo(semillas=40, n_eval=2000):
    filas = []
    for n1 in (400, 100):
        pi1 = n1 / (400 + n1)
        for semilla in range(semillas):
            rng = np.random.default_rng(semilla)
            X, y, _ = muestra_circulo(rng, 400, n1)
            X_eval, _, angulos = muestra_circulo(
                rng, int(n_eval * (1 - pi1)), int(n_eval * pi1)
            )
            l0 = np.log(1 - pi1) + KAPPA_CIRCULO * np.cos(angulos)
            l1 = np.log(pi1) + KAPPA_CIRCULO * np.cos(angulos - np.pi)
            eta1 = 1 / (1 + np.exp(l0 - l1))
            bayes = (eta1 > 0.5).astype(int)
            for alfa in (1, 2, 3):
                for variante in VARIANTES_CIRCULO:
                    rng_v = np.random.default_rng(semilla + 1000)

                    def regla(X, y, X_eval, alfa=alfa, v=variante, rng_v=rng_v):
                        return logpuntajes_circulo(X, y, X_eval, alfa, v, rng_v)

                    mejor = logvero_cv(regla, X, y, semilla).argmax()
                    predicha = probas(regla(X, y, X_eval))[:, :, mejor].argmax(1)
                    filas.append(
                        {
                            "n1": n1,
                            "semilla": semilla,
                            "alfa": alfa,
                            "variante": variante,
                            "h": ANCHOS_CIRCULO[mejor],
                            "exceso": np.mean(
                                np.abs(2 * eta1 - 1) * (predicha != bayes)
                            ),
                            "cuota_menor": (predicha == 1).mean() - (bayes == 1).mean(),
                        }
                    )
            logger.info("círculo, 400 y %d: semilla %d", n1, semilla)
    corridas = pd.DataFrame(filas)
    dir_datos.mkdir(parents=True, exist_ok=True)
    corridas.to_csv(dir_datos / "circulo.csv", index=False)
    resumir_circulo(corridas)


def resumir_circulo(corridas):
    """Una fila por tamaños y alfa; por variante, exceso de riesgo y (cuota)."""
    medias = corridas.groupby(["n1", "alfa", "variante"])[
        ["exceso", "cuota_menor"]
    ].mean()
    filas = []
    for (n1, alfa), grupo in medias.groupby(level=["n1", "alfa"], sort=False):
        fila = {"tamanos": f"400 y {n1}", "alfa": str(alfa)}
        for variante in VARIANTES_CIRCULO:
            exceso, cuota = grupo.loc[(n1, alfa, variante)]
            puntos = round(100 * cuota, 1) + 0.0  # sin «-0.0»
            fila[variante] = f"{exceso:.3f} ({puntos:+.1f})"
        filas.append(fila)
    tabla = pd.DataFrame(filas).sort_values("tamanos", kind="stable")
    tabla.to_csv(dir_datos / "circulo-resumen.csv", index=False)
    print(tabla.to_string(index=False))


# --- Esfera: clases sobre una misma variedad con densidad de volumen conocida ---

INCLINACION = np.deg2rad(35)  # los tres centros quedan a unos 60° entre sí
CENTROS = np.array(
    [
        [
            np.sin(INCLINACION) * np.cos(2 * np.pi * k / 3),
            np.sin(INCLINACION) * np.sin(2 * np.pi * k / 3),
            np.cos(INCLINACION),
        ]
        for k in range(3)
    ]
)
CONCENTRACIONES = (8, 8, 25)
ANCHOS_ESFERA = np.logspace(-4, np.log10(0.6), 40)
ALFAS = (1, 1.5, 2, 3)
D_ESFERA = 2
ESTIMADORES = {
    "bayes": "regla de Bayes",
    "theta": "geodésica, con $theta$",
    "geodesica": "geodésica, $theta equiv 1$",
    "euclidea": "euclídea (#kdc)",
    "fermat": "Fermat (#fkdc)",
    "fermat_2": "Fermat, $alpha = 2$",
    "fermat_3": "Fermat, $alpha = 3$",
}


def muestra_esfera(rng, n_por_clase):
    X = np.vstack(
        [
            vonmises_fisher(mu, kappa).rvs(n, random_state=rng)
            for mu, kappa, n in zip(CENTROS, CONCENTRACIONES, n_por_clase, strict=True)
        ]
    )
    y = np.repeat(np.arange(3), n_por_clase)
    return X, y


def geodesica(X, Y):
    return np.arccos(np.clip(X @ Y.T, -1, 1))


def logdensidades_esfera(X_k, X_eval, estimador, alfa=1):
    """Log-densidad estimada (n, n_h) de una clase, con normalización de dimensión 2.

    `theta` es el estimador de Pelletier con la densidad de volumen de la esfera,
    $theta_p (q) = sin(r) / r$ con $r$ la distancia geodésica; `geodesica` lo omite;
    `euclidea` usa la distancia del espacio ambiente (la cuerda) y `fermat`, la
    distancia de Fermat muestral.
    """
    logpesos = 0
    if estimador in ("theta", "geodesica"):
        distancias = geodesica(X_eval, X_k)
        if estimador == "theta":
            r = np.clip(distancias, 1e-12, np.pi - 1e-6)
            logpesos = (np.log(r) - np.log(np.sin(r)))[:, :, None]
    elif estimador == "euclidea":
        distancias = SampleFermatDistance(Q=X_k, alpha=1)(X_eval)
    else:
        distancias = SampleFermatDistance(Q=X_k, alpha=alfa)(X_eval)
    nucleos = -0.5 * (distancias[:, :, None] / ANCHOS_ESFERA) ** 2 + logpesos
    return (
        logsumexp(nucleos, axis=1)
        - np.log(len(X_k))
        - D_ESFERA * np.log(ANCHOS_ESFERA)
        - D_ESFERA / 2 * np.log(2 * np.pi)
    )


def logpuntajes_esfera(X, y, X_eval, estimador, alfa=1):
    proporciones = np.bincount(y, minlength=3) / len(y)
    salida = np.stack(
        [
            np.log(proporciones[k])
            + logdensidades_esfera(X[y == k], X_eval, estimador, alfa)
            for k in range(3)
        ],
        axis=1,
    )
    return np.maximum(salida, PISO_LOG)


def grilla_fibonacci(m):
    """m puntos casi equidistribuidos sobre la esfera, de área $4 pi / m$ cada uno."""
    i = np.arange(m) + 0.5
    z = 1 - 2 * i / m
    phi = np.pi * (1 + 5**0.5) * i
    radio = np.sqrt(1 - z**2)
    return np.c_[radio * np.cos(phi), radio * np.sin(phi), z]


def esfera(semillas=40, n_entreno=400, n_eval=2000, m_grilla=4000):
    grilla = grilla_fibonacci(m_grilla)
    por_clase = lambda n: [n // 3 + (k < n % 3) for k in range(3)]  # noqa: E731
    filas = []
    for semilla in range(semillas):
        rng = np.random.default_rng(semilla)
        X, y = muestra_esfera(rng, por_clase(n_entreno))
        X_eval, y_eval = muestra_esfera(rng, por_clase(n_eval))
        logeta = np.stack(
            [
                vonmises_fisher(mu, kappa).logpdf(X_eval)
                for mu, kappa in zip(CENTROS, CONCENTRACIONES, strict=True)
            ],
            axis=1,
        )
        eta = probas(logeta)  # las clases tienen el mismo tamaño
        proporciones = np.bincount(y, minlength=3) / len(y)
        logvero_nula = np.log(proporciones[y_eval]).sum()

        def evaluar(
            nombre, p, extra, s=semilla, eta=eta, y_eval=y_eval, nula=logvero_nula
        ):
            predicha = p.argmax(1)
            aciertos = np.clip(p[np.arange(len(y_eval)), y_eval], 1e-15, 1)
            elegidas = eta[np.arange(len(eta)), predicha]
            filas.append(
                {
                    "semilla": s,
                    "estimador": nombre,
                    "r2": 1 - np.log(aciertos).sum() / nula,
                    "exactitud": (predicha == y_eval).mean(),
                    "exceso": np.mean(eta.max(1) - elegidas),
                    **extra,
                }
            )

        evaluar("bayes", eta, {"h": np.nan, "alfa": np.nan, "masa": 1.0})
        alfas_de = {"fermat": ALFAS, "fermat_2": (2,), "fermat_3": (3,)}
        for estimador in ("theta", "geodesica", "euclidea", *alfas_de):
            alfas = alfas_de.get(estimador, (1,))
            logveros = np.stack(
                [
                    logvero_cv(
                        lambda X, y, X_eval, e=estimador, a=alfa: logpuntajes_esfera(
                            X, y, X_eval, e, a
                        ),
                        X,
                        y,
                        semilla,
                    )
                    for alfa in alfas
                ]
            )
            i_alfa, i_h = np.unravel_index(logveros.argmax(), logveros.shape)
            alfa = alfas[i_alfa]
            p = probas(logpuntajes_esfera(X, y, X_eval, estimador, alfa))[:, :, i_h]
            # Cuánto integra sobre la esfera la «densidad» de cada clase
            masas = [
                np.exp(
                    logdensidades_esfera(X[y == k], grilla, estimador, alfa)[:, i_h]
                ).mean()
                * 4
                * np.pi
                for k in range(3)
            ]
            extra = {"h": ANCHOS_ESFERA[i_h], "alfa": alfa, "masa": np.mean(masas)}
            evaluar(estimador, p, extra)
        logger.info("esfera: semilla %d", semilla)
    corridas = pd.DataFrame(filas)
    dir_datos.mkdir(parents=True, exist_ok=True)
    corridas.to_csv(dir_datos / "esfera.csv", index=False)
    resumir_esfera(corridas)


def resumir_esfera(corridas):
    medianas = corridas.groupby("estimador").median(numeric_only=True)
    tabla = pd.DataFrame(
        {
            "estimador": [ESTIMADORES[e] for e in ESTIMADORES],
            "r2": [f"{medianas.r2[e]:.3f}" for e in ESTIMADORES],
            "exactitud": [f"{medianas.exactitud[e]:.3f}" for e in ESTIMADORES],
            "exceso": [f"{medianas.exceso[e]:.4f}" for e in ESTIMADORES],
            "masa": [
                f"{medianas.masa[e]:.3f}"
                if medianas.masa[e] < 10
                else f"{medianas.masa[e]:.0f}"
                for e in ESTIMADORES
            ],
        }
    )
    tabla.to_csv(dir_datos / "esfera-resumen.csv", index=False)
    print(tabla.to_string(index=False))
    fermat = corridas[corridas.estimador.eq("fermat")]
    print("alfa elegido por f-KDC:", fermat.alfa.value_counts().to_dict())


experimentos = {"circulo": circulo, "esfera": esfera}


def main():
    """Sin argumentos, todos; si no, solo los nombrados."""
    for nombre in sys.argv[1:] or experimentos:
        experimentos[nombre]()


if __name__ == "__main__":
    main()
