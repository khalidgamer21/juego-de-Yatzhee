"""
Juego de Yahtzee automatico.

El programa simula una partida entre dos jugadores. Cada jugador tira los dados,
decide cuales conservar y al final guarda puntos en una categoria.
Para tomar mejores decisiones se usa Montecarlo, que basicamente prueba muchas
jugadas posibles y escoge la que da mejor promedio.
"""

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ===============================
# Configuracion del juego
# ===============================
# Cantidad de pruebas que hace la IA por cada posible decision.
SIMS_MASC = 300

# Semilla para que el resultado se pueda repetir.
SEMILLA = 42

# Datos principales de Yahtzee.
NUM_DADOS = 5
CARAS = 6
TURNOS = 13


# Categorias que suman segun el numero del dado.
CATS_SUP = {
    "unos": 1,
    "doses": 2,
    "treses": 3,
    "cuatros": 4,
    "cincos": 5,
    "seises": 6,
}

# Todas las categorias del tablero.
ORDEN_CATS = [
    "unos",
    "doses",
    "treses",
    "cuatros",
    "cincos",
    "seises",
    "trio",
    "poker",
    "full",
    "esc_corta",
    "esc_larga",
    "yahtzee",
    "suerte",
]


if SEMILLA is not None:
    random.seed(SEMILLA)


# ===============================
# Dados
# ===============================
def tirar_dado() -> int:
    """Devuelve un numero aleatorio entre 1 y 6."""
    return random.randint(1, CARAS)


def tirar_dados(vals: List[int], bloq: List[bool]) -> List[int]:
    """Tira solo los dados que no estan bloqueados."""
    tirados = []

    for i, esta_bloq in enumerate(bloq):
        if esta_bloq:
            continue

        vals[i] = tirar_dado()
        tirados.append(vals[i])

    return tirados


def hay_esc(vals: List[int], largo: int) -> bool:
    """Revisa si hay una escalera del largo indicado."""
    # Se quitan repetidos porque para una escalera importa el orden, no repetir.
    unicos = sorted(set(vals))
    if not unicos:
        return False

    mayor = actual = 1
    for i in range(1, len(unicos)):
        if unicos[i] == unicos[i - 1] + 1:
            actual += 1
            mayor = max(mayor, actual)
            continue

        actual = 1

    return mayor >= largo


# ===============================
# Puntuacion
# ===============================
def puntuar(cat: str, dados: List[int]) -> int:
    """Calcula los puntos de una tirada segun la categoria."""
    # Counter cuenta cuantas veces sale cada numero.
    cont = Counter(dados)
    frec = list(cont.values())
    total = sum(dados)

    if cat in CATS_SUP:
        num = CATS_SUP[cat]
        return cont.get(num, 0) * num

    if cat == "trio":
        return total if any(f >= 3 for f in frec) else 0
    if cat == "poker":
        return total if any(f >= 4 for f in frec) else 0
    if cat == "full":
        return 25 if 2 in frec and 3 in frec else 0
    if cat == "esc_corta":
        return 30 if hay_esc(dados, 4) else 0
    if cat == "esc_larga":
        return 40 if hay_esc(dados, 5) else 0
    if cat == "yahtzee":
        return 50 if 5 in frec else 0
    if cat == "suerte":
        return total

    return 0


def mejor_cat(dados: List[int], libres: List[str]) -> Tuple[str, int]:
    """Busca la categoria libre que da mas puntos."""
    mejor = libres[0]
    pts_mejor = puntuar(mejor, dados)

    for cat in libres[1:]:
        pts = puntuar(cat, dados)
        if pts > pts_mejor:
            mejor = cat
            pts_mejor = pts

    return mejor, pts_mejor


# ===============================
# Clases del juego
# ===============================
@dataclass
class Jugador:
    """Datos de cada jugador: nombre, marcador y total."""

    nom: str
    puntos: Dict[str, Optional[int]] = field(
        default_factory=lambda: {cat: None for cat in ORDEN_CATS}
    )
    total: int = 0

    def cats_libres(self) -> List[str]:
        """Retorna las categorias que todavia no se han usado."""
        return [
            cat
            for cat, pts in self.puntos.items()
            if pts is None
        ]

    def anotar(self, cat: str, pts: int) -> None:
        """Guarda puntos en una categoria y actualiza el total."""
        self.puntos[cat] = pts
        self.total = sum(
            val
            for val in self.puntos.values()
            if val is not None
        )


@dataclass
class Stats:
    """Estadisticas sencillas de la partida."""

    tiradas: int = 0
    caras: Counter = field(default_factory=Counter)

    def sumar(self, vals: List[int]) -> None:
        """Suma los dados lanzados a las estadisticas."""
        self.tiradas += len(vals)
        self.caras.update(vals)


@dataclass
class Juego:
    """Guarda el estado actual de toda la partida."""

    jugs: List[Jugador]
    turno: int = 0
    ronda: int = 0
    dados: List[int] = field(default_factory=lambda: [0] * NUM_DADOS)
    bloq: List[bool] = field(default_factory=lambda: [False] * NUM_DADOS)
    quedan: int = 3
    stats: Stats = field(default_factory=Stats)

    @property
    def jug(self) -> Jugador:
        """Jugador que tiene el turno."""
        return self.jugs[self.turno]

    def nuevo_turno(self) -> None:
        """Reinicia dados y tiradas para empezar un turno."""
        self.dados = [0] * NUM_DADOS
        self.bloq = [False] * NUM_DADOS
        self.quedan = 3

    def sig_jug(self) -> None:
        """Cambia al siguiente jugador."""
        self.turno = (self.turno + 1) % len(self.jugs)
        if self.turno == 0:
            self.ronda += 1


# ===============================
# IA con Montecarlo
# ===============================
def mascaras() -> List[List[bool]]:
    """Crea todas las combinaciones posibles de dados a conservar."""
    return [
        [(masc >> i) & 1 == 1 for i in range(NUM_DADOS)]
        for masc in range(2 ** NUM_DADOS)
    ]


def simular_valor(
    vals: List[int],
    masc: List[bool],
    quedan: int,
    libres: List[str],
    sims: int,
) -> float:
    """Simula una decision varias veces y devuelve el promedio de puntos."""
    if quedan <= 0:
        _, pts = mejor_cat(vals, libres)
        return float(pts)

    # Los dados marcados en la mascara se quedan fijos.
    fijos = [
        val if masc[i] else None
        for i, val in enumerate(vals)
    ]

    # Estos son los dados que se vuelven a tirar.
    libres_idx = [
        i
        for i, guardar in enumerate(masc)
        if not guardar
    ]

    total = 0.0
    for _ in range(sims):
        temp = vals[:]

        # Se prueban posibles resultados futuros.
        for _ in range(quedan):
            for i in libres_idx:
                temp[i] = tirar_dado()

        final = [
            fijos[i] if fijos[i] is not None else temp[i]
            for i in range(NUM_DADOS)
        ]

        _, pts = mejor_cat(final, libres)
        total += pts

    return total / sims if sims > 0 else 0.0


def elegir_masc(
    vals: List[int],
    quedan: int,
    libres: List[str],
    sims: int = SIMS_MASC,
) -> List[bool]:
    """Elige la mejor mascara segun las simulaciones."""
    mejor = [True] * NUM_DADOS
    mejor_val = -1.0

    for masc in mascaras():
        val = simular_valor(
            vals,
            masc,
            quedan - 1,
            libres,
            sims,
        )

        if val > mejor_val:
            mejor_val = val
            mejor = masc

    return mejor


# ===============================
# Flujo de la partida
# ===============================
def jugar_turno(juego: Juego, ver: bool = True) -> None:
    """Ejecuta un turno completo de un jugador."""
    jug = juego.jug
    juego.nuevo_turno()

    tirados = tirar_dados(juego.dados, juego.bloq)
    juego.stats.sumar(tirados)
    juego.quedan -= 1

    if ver:
        print(f"\n{jug.nom} - Tirada 1: {juego.dados}")

    while juego.quedan > 0:
        # La IA decide que dados conservar.
        masc = elegir_masc(
            juego.dados,
            juego.quedan,
            jug.cats_libres(),
        )

        if all(masc):
            if ver:
                print(f"{jug.nom} decide plantarse con: {juego.dados}")
            break

        juego.bloq = masc[:]
        tirados = tirar_dados(juego.dados, juego.bloq)
        juego.stats.sumar(tirados)
        juego.quedan -= 1

        if ver:
            num_tirada = 3 - juego.quedan
            print(
                f"{jug.nom} - Tirada {num_tirada}: "
                f"{juego.dados} | conserva: {masc}"
            )

    cat, pts = mejor_cat(
        juego.dados,
        jug.cats_libres(),
    )
    jug.anotar(cat, pts)

    if ver:
        print(
            f"-> {jug.nom} elige categoria '{cat}' "
            f"y anota {pts} puntos. Total = {jug.total}"
        )


def jugar_partida(ver_turno: bool = False) -> Juego:
    """Crea los jugadores y juega los 13 turnos."""
    jugs = [Jugador("Jugador 1"), Jugador("Jugador 2")]
    juego = Juego(jugs=jugs)

    print("Iniciando simulacion de Montecarlo...")
    for _ in range(TURNOS):
        for _ in jugs:
            jugar_turno(juego, ver=ver_turno)
            juego.sig_jug()

    print("Simulacion completada.\n")
    return juego


# ===============================
# Resultados
# ===============================
def ver_marcador(juego: Juego) -> None:
    """Muestra el marcador final."""
    print("\n\n===== MARCADOR FINAL =====")

    for jug in juego.jugs:
        print(f"\n{jug.nom}: {jug.total} puntos")
        for cat in ORDEN_CATS:
            val = jug.puntos[cat]
            print(f"  - {cat:13s}: {val if val is not None else 0}")

    print(f"\nGanador: {ver_ganador(juego)}")


def ver_ganador(juego: Juego) -> str:
    """Retorna el ganador de la partida."""
    jug1, jug2 = juego.jugs

    if jug1.total > jug2.total:
        return jug1.nom
    if jug2.total > jug1.total:
        return jug2.nom

    return "Empate"


def ver_stats(juego: Juego) -> None:
    """Muestra cuantas veces salio cada cara del dado."""
    print("\n===== ESTADISTICAS =====")
    print(f"Total de lanzamientos (dados individuales): {juego.stats.tiradas}")

    total = sum(juego.stats.caras.values())
    for cara in range(1, CARAS + 1):
        cant = juego.stats.caras.get(cara, 0)
        porc = (cant / total) * 100 if total else 0.0
        print(f" Cara {cara}: {cant} veces ({porc:.2f}%)")


def principal() -> None:
    """Funcion principal del programa."""
    juego = jugar_partida(ver_turno=True)
    ver_marcador(juego)
    ver_stats(juego)


if __name__ == "__main__":
    principal()
