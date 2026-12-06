# Ayano

Motor de ajedrez UCI escrito desde cero en C++20, con las técnicas de los motores modernos:
bitboards, búsqueda alfa-beta con podas agresivas y evaluación con una red neuronal NNUE propia,
entrenada con datos públicos de Leela Chess Zero.

Como Stockfish, es un programa de consola sin tablero: se conecta a una interfaz gráfica
mediante el protocolo UCI.

**Lo escribió una IA:** Claude, de Anthropic, programó el motor, entrenó sus redes y midió su
fuerza. Los detalles están en [Cómo se hizo](#cómo-se-hizo).

**Es una versión preliminar:** toda su fuerza se ha medido en un solo equipo. Será la 1.0 cuando
tenga una medida externa y se haya probado en otros equipos. La versión 0.8.0 se publicó primero
como 1.0, y sus archivos conservan ese nombre.

*English summary: [see below](#english-summary).*

## Resultados

Medido en un AMD Ryzen 5 5600 (6 núcleos, 12 hilos). Las cifras de Elo llevan su margen de
error del 95 %.

### Fuerza absoluta

La regla es la lista [CCRL Blitz](https://computerchess.org.uk/ccrl/404/) del 31 de octubre de 2026.
Ayano 0.11.0 ronda los **3666, entre 3636 y 3694**; la 0.10.0, los **3659, entre 3627 y 3689**, y la
0.9.1, los **3502, entre 3473 y 3535**.

De la 0.9.1 a la 0.10.0 la mejora es de unos **+157 Elo**. De la 0.10.0 a la 0.11.0, en cambio, esta
escala no distingue las dos versiones: +7, entre −35 y +50, porque con 200 partidas por versión el
margen de la diferencia ronda los ±43 puntos. En el duelo directo, a 5 s + 0,05, la 0.11.0 gana por
**+44 ± 15 Elo**, pero una diferencia entre versiones del mismo motor no se traslada tal cual a esta
escala.

Se jugaron 100 partidas contra cada rival a 120 s + 1 s, con un hilo y 64 MB de hash por motor:

| Versión | Rival y su rating | Resultado | Diferencia | Rating que implica |
|---|---|---|---|---|
| 0.11.0 | Clover 9.1, 3726 | +9 =60 −31 | −78 ± 43 | 3648 |
| 0.11.0 | Motor 0.9.0, 3694 | +15 =67 −18 | −10 ± 39 | 3684 |
| 0.10.0 | Clover 9.1, 3726 | +13 =56 −31 | −63 ± 45 | 3663 |
| 0.10.0 | Motor 0.9.0, 3694 | +14 =61 −25 | −38 ± 43 | 3656 |
| 0.9.1 | Carp 3.0.1, 3525 | +22 =45 −33 | −38 ± 51 | 3487 |
| 0.9.1 | Frozenight 6.0.0, 3361 | +52 =42 −6 | +173 ± 53 | 3534 |
| 0.9.1 | Mantissa 3.7.2, 3311 | +57 =33 −10 | +177 ± 60 | 3488 |

Son medidas propias, no un rating de CCRL: esa lista usa otras máquinas y otro grupo de rivales. La
0.11.0 y la 0.10.0 solo jugaron contra dos, ambos más fuertes que ellas, con las mismas aperturas, y
casi todas las partidas de la 0.9.1 se jugaron con el equipo ocupado en entrenar. Stockfish 19 con
8 hilos está en 3803 en esa lista.

Las cifras que se publicaron antes, como los 3275 de la 0.9.0, usan la escala `UCI_Elo` de Stockfish
limitado y no se pueden comparar con estas: la misma red y la misma búsqueda dan 3502 aquí. El
detalle está en [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#fuerza-en-la-escala-ccrl-blitz).

### Fuerza relativa

Estas cifras comparan versiones del propio motor, así que no tienen por qué repetirse contra
otros rivales.

| Partidas con 5 s por bando y 0,05 s de incremento | Partidas | Resultado |
|---|---|---|
| Ayano 0.11.0 contra 0.10.0 | 1000 | **+44 ± 15 Elo** |
| Ayano 0.10.0 contra 0.9.1 | 200 | **+189 ± 42 Elo** |
| Ayano 0.9.1 contra 0.9.0 | 200 | −12 ± 28 Elo, sin diferencia apreciable |
| Ayano 0.9.0 contra 0.8.0 | 1000 | **+113 ± 17 Elo** |
| Red gen3 contra la evaluación clásica, con sus tablas anteriores | 160 | **+364 ± 71 Elo** |
| Red gen3 contra la red gen2 | 1000 | **+39 ± 16 Elo** |
| 4 hilos contra 1 hilo | 100 | **+151 ± 53 Elo** |

Las tres últimas filas son anteriores a gen4.

### Otras medidas

| Medida | Resultado |
|---|---|
| Velocidad con la red | 1,8 millones de nodos por segundo y hilo, un 5 % menos que la 0.10.0 |
| Profundidad completada desde la posición inicial | 26 en 5 segundos |
| Bratko-Kopec, 2 s y 2 hilos | 21 de 24, en dos pasadas |
| Perft | Exacto en toda la suite, unos 800 millones de nodos |

La búsqueda de la 0.11 hace más trabajo en cada nodo y por eso va algo más lenta. Las cifras de fuerza
ya incluyen ese coste.

### Prueba en Cute Chess

La 0.9.1 nace de probar la 0.9.0 en Cute Chess 1.5.1, el primer gestor externo que usó. No jugó
ninguna jugada ilegal ni se colgó, pero aparecieron fallos que las pruebas anteriores no veían:

| Prueba | 0.9.0 | 0.9.1 | 0.10.0 | 0.11.0 |
|---|---|---|---|---|
| Reloj agotado a 5 s por bando, sin incremento | 10 de 48 partidas | 0 de 48 | 0 de 48 | 0 de 48 |
| Reloj agotado a 2 s por bando, sin incremento | 9 de 32 | 0 de 32 | 0 de 32 | 0 de 32 |
| Avisos de jugadas ilegales en las líneas de análisis | 202 en 338 partidas | 0 en 726 | 0 en 370 | 0 en 370 |

Con las opciones por defecto, de la 0.9.1 en adelante tampoco agotaron el reloj con incremento ni con
control de jugadas. La 0.9.1 sí lo agotó 1 vez en 48 con `MultiPV` 3 a 3 s + 0,03. La 0.10.0 y la
0.11.0 no lo agotaron en 38 partidas cada una, pero ese caso extremo no se ha corregido. El detalle
está en [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#prueba-en-cute-chess).

## Descargar

Los ejecutables para Windows y Linux están en la
[última versión](https://github.com/CloseNoJona/ayano/releases/latest). Llevan la red integrada y
no necesitan nada más. Elige según tu CPU:

| Archivo | Para qué CPU |
|---|---|
| `bmi2` | La mayoría: Intel desde 2013 y AMD Ryzen 5000 o posterior |
| `avx2` | AMD Ryzen 1000 a 3000, donde PEXT es lento |
| `portable` | Cualquier CPU x86-64, sin AVX2. En Windows analiza unas 7 veces menos nodos por segundo |

Si la CPU no admite la variante elegida, el motor avisa al arrancar, o se cierra sin mensaje si
tampoco tiene AVX. En ambos casos, usa `portable`. Los ejecutables de Windows no están firmados, así
que SmartScreen puede avisar al abrirlos.

## Compilar

Necesitas Visual Studio Build Tools con las herramientas de C++.

```bash
scripts\build.cmd
```

El ejecutable queda en `build\release\ayano.exe`. Si tienes una carpeta `build` de una versión
anterior a la 0.10.0, bórrala antes: conserva el tamaño de red antiguo y compilaría sin red integrada.

| Variante | Comando | Para qué |
|---|---|---|
| Normal | `scripts\build.cmd` | CPUs con AVX2 y BMI2 |
| AVX2 sin PEXT | `scripts\build.cmd avx2` | AMD Ryzen 1000 a 3000, donde PEXT es lento |
| Portable | `scripts\build.cmd portable` | CPUs sin AVX2 |
| Más rápida | `scripts\build_pgo.cmd` | Cerca de un 9 % más veloz gracias a un perfil real, en `build\pgo` |

En Linux bastan g++ y make. El ejecutable queda en `ayano`:

```bash
make -j4
```

Acepta `ARCH=avx2` y `ARCH=portable`, las mismas variantes de la tabla, y `STATIC=1` para un
binario que funcione en otras distribuciones. `make test` compila y pasa los tests. Se ha probado
con g++ 15 en WSL. Las herramientas solo se compilan con CMake, y `match` solo funciona en Windows.

## Android ARM64 (NEON y DotProd)

El proyecto incluye variantes Android ARM64 separadas, compiladas con Android NDK r27c y API 24:

| Variante | Objetivo | Requisito |
|---|---|---|
| `android-arm64-neon` | ARMv8-A NEON, sin instrucciones opcionales de DotProd | ARM64 |
| `android-arm64-dotprod` | NEON y `SDOT` para la primera capa int8 de la cabeza profunda | ARMv8.2-A con `FEAT_DotProd` |

La cabeza profunda experimental almacena sus pesos de primera capa en `int8_t`. Sus activaciones
pareadas son `(a*b)>>9`, con `a,b` entre 0 y 255; el máximo es 127. Por eso esas activaciones
pueden interpretarse como `int8_t` no negativo y el kernel DotProd usa `SDOT` sin corrección de
sesgo. La cabeza lineal habitual usa pesos `int16_t` y también dispone de kernels NEON. La variante
DotProd comprueba `HWCAP_ASIMDDP` al arrancar en Linux/Android para evitar ejecutar `SDOT` en una
CPU que no lo admita.

El ZIP de código fuente entregado no contiene `nets/default.nnue`; sin ese archivo, CMake compila el
motor sin red integrada y Ayano informa que usa la evaluación clásica. El workflow detecta si la red
está presente en el checkout real y ajusta el nombre del artefacto. Si está presente, `tools/embed_net.cpp`
se compila con el compilador nativo del runner: el ejecutable host genera el archivo C++ de la red antes
de compilar el motor Android, porque un ejecutable AArch64 no se puede ejecutar en el runner x86_64.
Para usar NNUE sin incrustarla, se puede suministrar una red compatible mediante `EvalFile`.

## Jugar contra él

1. Instala una interfaz gratuita, como [Cute Chess](https://cutechess.com) o
   [Arena](http://www.playwitharena.de).
2. Añade `ayano.exe` como motor UCI.
3. Elige su fuerza con la opción **Skill Level**: 20 es el máximo y 0 el más flojo.

Se ha probado en Cute Chess 1.5.1, pero aún no en Arena ni en otras interfaces. No admite Chess960.

## Opciones UCI

| Opción | Por defecto | Descripción |
|---|---|---|
| `Hash` | 64 | Memoria de la tabla de transposición, en MB |
| `Threads` | 1 | Hilos de búsqueda |
| `MultiPV` | 1 | Número de líneas que analiza |
| `Skill Level` | 20 | Fuerza de juego, de 0 a 20 |
| `Move Overhead` | 10 | Margen por jugada en ms, para compensar retrasos de la interfaz; sin incremento, también fija cuánto reloj se guarda para el final |
| `Use NNUE` | true | Usa la red neuronal; si no, la evaluación clásica |
| `EvalFile` | | Carga una red desde un archivo y vacía la tabla hash |
| `Clear Hash` | | Vacía la tabla de transposición |

Además de los comandos UCI, entiende estos:

| Comando | Qué hace |
|---|---|
| `d` | Muestra el tablero |
| `eval` | Evaluación estática de la posición |
| `perft <n>` | Cuenta los nodos hasta la profundidad `n` |
| `bench [n]` | Prueba de velocidad con posiciones fijas |
| `wait` | Espera a que termine `go`, útil en scripts |

## Tests

```bash
build\release\ayano_tests.exe
```

```bash
build\release\ayano_tests.exe --slow
```

La opción `--slow` añade el perft completo, de unos 800 millones de nodos.

La compilación con AddressSanitizer (`scripts\build.cmd asan`) necesita el entorno de Visual
Studio para encontrar su biblioteca:

```bash
scripts\vs.cmd build\asan\ayano_tests.exe
```

## Herramientas

Están en `build\release`.

**Enfrentar dos versiones** y decidir con SPRT si una es mejor:

```bash
match --engine1 nuevo.exe --engine2 viejo.exe --games 2000 --concurrency 5 --tc 8+0.08 --sprt 0 5
```

Si un motor rechaza una opción, se cae, se cuelga o juega una jugada ilegal, `match` se detiene
con un código de error, porque el resultado ya no sería válido. Una derrota por tiempo se avisa
con todo su contexto y el match continúa. Al final indica el margen mínimo de reloj: lo más cerca
que se ha estado de perder por tiempo.

**Medir la fuerza contra Stockfish limitado.** Con un límite de nodos, la carga de la máquina no
altera el resultado:

```bash
match --engine1 ayano.exe --engine2 stockfish.exe --opt2 "UCI_LimitStrength=true;UCI_Elo=3000;Hash=64" --games 100 --concurrency 4 --nodes 1000000
```

Para medir con reloj, cambia `--nodes 1000000` por `--tc 120+1`, deja la máquina libre y juega
menos partidas a la vez que núcleos tenga.

Con `--nodes2`, el segundo motor juega con otro límite de nodos. Sirve para comparar a igual tiempo
un motor más lento sin depender de la carga: cada uno recibe los nodos que analiza en el mismo
tiempo, medidos con `bench`.

**Medir la resolución de posiciones tácticas:**

```bash
solve --epd tests\data\bratko-kopec.epd --ms 5000 --threads 4
```

**Comprobar una red sin jugar partidas:**

```bash
netcheck --data data\gen0.bin --net nets\default.nnue
```

**Ajustar las tablas de la evaluación clásica** con partidas propias, desde cero:

```bash
tune_pst --data data\gen2.bin --data data\gen3.bin --output src\eval\pst.h
```

**Ajustar los parámetros de la búsqueda** con SPSA. Necesita la compilación `scripts\build.cmd tune`,
que los expone como opciones UCI:

```bash
python scripts\spsa.py --engine build\tune\ayano.exe --match build\tune\match.exe --state spsa.json --iterations 2500
```

Se puede interrumpir: con el mismo `--state` continúa donde iba. Al terminar imprime los valores para
`src\search\params.h`. SPSA mueve los parámetros aunque no haya nada que ganar, así que solo valen si
ganan después a los anteriores en un match aparte.

## Entrenar una red nueva

La red integrada se entrenó en GPU con [bullet](https://github.com/jw1912/bullet) y datos de
Leela Chess Zero. La receta completa está en [training/README.md](training/README.md).

Sin GPU sigue disponible el ciclo con el que se hicieron las redes hasta la 0.9.1: juega partidas
contra sí mismo, entrena en CPU y compara la red nueva con la actual. Es un solo comando:

```bash
powershell -File scripts\new_generation.ps1 -Name gen5 -Minutes 60
```

Cada generación necesita un nombre nuevo. Con la arquitectura actual, `datagen`, `train` y `match`
funcionan por separado, pero el ciclo no se ha usado para entrenar una red completa: en unas horas de
CPU no reuniría ni una fracción de los datos de la red integrada.

Si una red gana, cópiala a `nets\default.nnue` y recompila: el ejecutable la integrará. Mide también
cada red contra rivales externos, porque el duelo con la anterior puede exagerar la mejora.

La red forma parte del ejecutable y su tamaño de capa oculta es fijo al compilar. Para probar
otro, configura con `-DAYANO_HIDDEN=N`: esa compilación no integra ninguna red, así que hay
que cargarla con `EvalFile`.

## Cómo está hecho

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) explica el diseño, la búsqueda, la red y cómo se
verifica cada parte.

## Cómo se hizo

Claude, de Anthropic, diseñó y programó el motor con Claude Code, entrenó las redes, midió la
fuerza y redactó esta documentación. Jonathan Garcia propuso el proyecto, aportó el equipo y
decidió qué medir y qué publicar.

Las técnicas están documentadas en la
[Chess Programming Wiki](https://www.chessprogramming.org) y en la comunidad de motores abiertos.
Hasta la 0.10.0, el código del motor se escribió sin abrir el de otros motores. Para la red de la
0.10.0 sí se leyó documentación ajena: los README de Coda y de otros motores, `NET.md` de Tcheran y
la documentación, los ejemplos y parte del código del entrenador bullet.

Para la 0.11, a propuesta de Jonathan Garcia, un subagente de Claude leyó la búsqueda de Reckless,
PlentyChess, Obsidian, Alexandria, Stormphrax, Viridithas, Caissa y Berserk, contó en otros seis
cuántos usaban cada idea y las describió en palabras. El código nuevo se escribió desde esas
descripciones, sin copiar el ajeno. Cada idea se midió con partidas, sus números se ajustaron aquí y
su origen está citado en el código y en
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#ideas-de-otros-motores).

Una IA puede reproducir de memoria lo que vio al entrenarse, así que el código se comparó con
[scripts/similarity.py](scripts/similarity.py) con el de 15 motores: Stockfish 19, Alexandria,
Berserk, Caissa, Clover, Ethereal, Halogen, Koivisto, Obsidian, PlentyChess, Reckless, Seer,
Stormphrax, Viridithas y Weiss.

Coincide un 0,5 % de los tokens, en fragmentos de pocas líneas: definiciones básicas, como la lista
de casillas, y fórmulas habituales, como el ajuste de la ventana de aspiración. Entre las series de
números coinciden las que vienen dadas por su función, como los saltos del caballo y del rey, los
valores publicados de perft y las constantes de SplitMix64, un generador de dominio público. También
coincide una tabla de diseño: las 8 cubetas de rey de la red son idénticas a las de Halogen. Se
escribieron reduciendo las del ejemplo de bullet, sin abrir Halogen. Las ideas de la 0.11 no
añadieron coincidencias: la única nueva es la serie 0, 4, 1, 5, 2, 6, 3, 7, el orden de una suma por
parejas. La herramienta busca secuencias iguales, así que no detectaría una lógica copiada y
reescrita. Con Reckless y Viridithas, que están en Rust, solo tiene sentido comparar los números.

Hasta la 0.9.1, las redes aprendieron solo de sus propias partidas. Las de la 0.10.0 y la 0.11 se
entrenaron con partidas de [Leela Chess Zero](https://lczero.org), convertidas y filtradas por otras
personas con herramientas de Stockfish. El entrenador es [bullet](https://github.com/jw1912/bullet), de Jamie
Whiting. Ni el código de Stockfish ni sus partidas forman parte de Ayano. Mantissa, Frozenight, Carp
y Motor solo se usaron como rivales. Stockfish y Clover fueron también rivales y entraron en la
comparación de código, y Stockfish analizó las partidas del motor en Lichess.

Las primeras partidas de entrenamiento se jugaron con las tablas pieza-casilla de PeSTO, de Ronald
Friederich, publicadas en esa wiki. Esas tablas ya no están en el código: `tune_pst` ajustó las
actuales desde cero con partidas propias.

El nombre viene de Kiyotaka Ayanokoji, de *Classroom of the Elite*: piensa muchas jugadas por delante
y se formó aislado en la White Room, igual que las primeras redes, que aprendieron solo de sus
propias partidas. Durante su desarrollo, el motor se llamó Enroque.

## Licencia

GPL-3.0 o posterior. El texto está en [LICENSE](LICENSE).

La red integrada se entrenó con datos que exigen este aviso:

Contains information from
[Leela Chess Zero training data, test80 2024, filtered (min-v2.v6)](https://huggingface.co/datasets/linrock/test80-2024),
which is made available here under the
[Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).

## English summary

Ayano is a UCI chess engine written from scratch in C++20. It uses bitboards, alpha-beta search
with aggressive pruning, Lazy SMP and an NNUE network (768 inputs in 8 king buckets, 1024 hidden
neurons per side, 8 output buckets), trained on public Leela Chess Zero data.

**It was written by an AI.** Claude, by Anthropic, designed and programmed the engine with Claude
Code, trained the networks, measured its strength and wrote the documentation. Jonathan Garcia
proposed the project, provided the hardware and decided what to measure and publish.

**This is a preliminary version.** All its strength figures come from a single machine. It will
become 1.0 once it has an external measurement and has been tested on other machines. Version 0.8.0
was first published as 1.0, and its files keep that name.

Up to version 0.10.0, no code from other engines was opened while writing the engine. For the
0.10.0 network, third-party documentation was read: the READMEs of Coda and other engines, Tcheran's
`NET.md`, and the documentation, examples and part of the code of the bullet trainer. For 0.11, at
Jonathan Garcia's suggestion, a Claude subagent read the search code of Reckless, PlentyChess,
Obsidian, Alexandria, Stormphrax, Viridithas, Caissa and Berserk, counted how many of six other
engines used each idea, and described the ideas in words. The new code was written from those
descriptions without copying. Each idea was measured with games, its numbers were tuned here, and
its origin is cited in the code and in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

An AI can still reproduce from memory what it saw in training, so the code was compared with
[scripts/similarity.py](scripts/similarity.py) against 15 engines, including Stockfish 19, Ethereal,
Berserk, Koivisto and Stormphrax. About 0.5 % of the tokens match, in
fragments of a few lines: basic definitions such as the list of squares, and common formulas such as
the aspiration window update. One design table also matches: the 8 king buckets of the network are
identical to Halogen's. They were written by reducing those of the bullet example, without opening
Halogen. The 0.11 ideas added no matches. The tool looks for identical sequences, so it would not
detect copied logic that was rewritten.

Up to version 0.9.1, the networks learned only from the engine's own games. The 0.10.0 and 0.11
networks were trained with [bullet](https://github.com/jw1912/bullet), by Jamie Whiting, on
[Leela Chess Zero](https://lczero.org) games, converted and filtered by other people with Stockfish
tools. No Stockfish code or games are part of Ayano. Mantissa, Frozenight, Carp and Motor were used
only as opponents. Stockfish and Clover were also opponents and were part of the code comparison,
and Stockfish analyzed the engine's Lichess games. The recipe is in
[training/README.md](training/README.md).

The name comes from Kiyotaka Ayanokoji, from *Classroom of the Elite*: he thinks many moves ahead
and was raised in isolation in the White Room, just like the first networks, which learned only from
their own games. During development the engine was called Enroque.

Strength was measured on an AMD Ryzen 5 5600 against engines on the
[CCRL Blitz](https://computerchess.org.uk/ccrl/404/) list of 31 October 2026, 100 games per opponent
at 120 s + 1 s, with one thread and 64 MB of hash per engine. Version 0.11.0 scored about 3666,
between 3636 and 3694, and version 0.10.0 about 3659, between 3627 and 3689, both against Motor
0.9.0 and Clover 9.1 with the same openings. Version 0.9.1 scored about 3502, between 3473 and 3535,
against Mantissa 3.7.2, Frozenight 6.0.0 and Carp 3.0.1. In a direct match at 5 s + 0.05, 0.10.0
beat 0.9.1 by +189 ± 42 Elo over 200 games, and 0.11.0 beat 0.10.0 by +44 ± 15 Elo over 1000
games; against the CCRL engines the difference between 0.11.0 and 0.10.0, +7 (−35 to +50), is
within the margin of error. These are the project's own measurements, not CCRL ratings. Earlier
figures such as 3275 for 0.9.0 are on the `UCI_Elo` scale of limited Stockfish and cannot be
compared with these.

Version 0.9.1 fixed the problems found in Cute Chess 1.5.1: 0.9.0 ran out of time in 10 of 48 games
at 5 s per side without increment, and sent illegal moves in some analysis lines. It has been tested
in Cute Chess, but not yet in Arena or other interfaces, and it does not support Chess960.

Windows and Linux binaries are on the
[latest release](https://github.com/CloseNoJona/ayano/releases/latest). Pick `bmi2` for most CPUs,
`avx2` for AMD Ryzen 1000 to 3000, and `portable` for CPUs without AVX2, which on Windows searches
about 7 times fewer nodes per second. To build it yourself, use `scripts\build.cmd` on Windows or
`make -j4` on Linux. The license is GPL-3.0 or later.

Android ARM64 builds are also available from `.github/workflows/android.yml`: `android-arm64-neon`
uses the ARMv8-A NEON baseline, while `android-arm64-dotprod` adds `SDOT` for the experimental deep
NNUE head's signed-int8 first layer. The paired activations never exceed 127, so they are valid
non-negative signed-int8 inputs. The DotProd build checks the CPU feature at startup. The source
archive used for this port does not include `nets/default.nnue`, so those builds use classical
evaluation unless a compatible network is supplied through `EvalFile` or embedded before building.

The built-in network requires this notice: Contains information from
[Leela Chess Zero training data, test80 2024, filtered (min-v2.v6)](https://huggingface.co/datasets/linrock/test80-2024),
which is made available here under the
[Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
