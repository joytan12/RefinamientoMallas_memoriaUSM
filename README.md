# Refinamiento de mallas con octrees en GPU (CUDA)

Este proyecto implementa un algoritmo de **refinamiento y clasificación de
octrees en 3D** a partir de una malla de triángulos (modelo en formato `.mdl`).
Cada cubo del octree se clasifica respecto a la malla:

* **INSIDE (dentro):** el cubo está completamente dentro de la malla; se conserva.
* **OUTSIDE (fuera):** el cubo está completamente fuera; se poda.
* **BORDER (borde):** el cubo corta la superficie; se subdivide en 8 hijos.

El resultado se exporta en formato VTK Legacy para visualizarlo en ParaView.

Hay **tres versiones del mismo algoritmo**, que producen exactamente la misma
malla y sirven para comparar tiempos:

| Versión | Carpeta | Ejecutable |
| :--- | :--- | :--- |
| CUDA (GPU) | raíz del proyecto (`src/`) | `./octree` |
| CPU secuencial (1 hilo) | `cpu_single/` | `cpu_single/octree_cpu` |
| CPU multihilo (OpenMP) | `cpu_multi/` | `cpu_multi/octree_cpu_mt` |

En la versión CUDA, la malla y los cubos permanecen en la memoria de la GPU
durante todo el refinamiento. La clasificación, el balance 2:1, la generación
de hijos y la poda se ejecutan en la GPU. La RAM solo se usa para leer el
`.mdl` al inicio y para recibir el resultado final que se exporta a VTK.

---

## 1. Requisitos

El proyecto se compila y ejecuta en **Linux** (probado en Ubuntu 24.04, también
dentro de **WSL2** en Windows). Los Makefiles no funcionan en PowerShell ni en
`cmd` nativos de Windows.

| Herramienta | Para qué | Versión probada |
| :--- | :--- | :--- |
| `git` | descargar el proyecto | cualquiera |
| `make` | compilar | cualquiera |
| `g++` con C++17 y OpenMP | versiones CPU y analizador | 13.3 (mínimo 7) |
| NVIDIA CUDA Toolkit (`nvcc`) | versión GPU | 12.0 |
| GPU NVIDIA y su driver | versión GPU | RTX serie 40 (`sm_89`) |
| ParaView (opcional) | ver los archivos `.vtk` | 5.x |

Las versiones CPU se pueden compilar y usar **sin GPU**.

## 2. Instalación

### 2.1 Paquetes del sistema (Ubuntu / WSL2)

```bash
sudo apt update
sudo apt install -y git build-essential      # git, make, g++ (incluye OpenMP)
sudo apt install -y nvidia-cuda-toolkit      # nvcc, solo para la versión GPU
```

> **WSL2:** el driver de la GPU se instala en Windows (driver NVIDIA normal);
> dentro de WSL solo se instala el toolkit. Con `nvidia-smi` dentro de WSL se
> comprueba que la GPU es visible.
>
> También se puede instalar una versión más nueva del toolkit desde
> <https://developer.nvidia.com/cuda-downloads>.

Comprobar las herramientas:

```bash
nvcc --version
g++ --version
echo | g++ -fopenmp -x c - -o /dev/null && echo "OpenMP: OK"
nvidia-smi
```

### 2.2 Descargar el proyecto

```bash
git clone https://github.com/joytan12/RefinamientoMallas_memoriaUSM.git
cd RefinamientoMallas_memoriaUSM
```

La carpeta `external/MixedOcTree` es un submódulo con el código de referencia
que solo usa `experimental4/`. No hace falta para las tres versiones
principales. Para descargarlo:

```bash
git submodule update --init
```

### 2.3 Arquitectura de la GPU

El Makefile compila por defecto para `sm_89` (RTX 4050/4060/4070/4080/4090).
Con otra GPU hay que indicar su arquitectura con `ARCH`:

| GPU | `ARCH` |
| :--- | :--- |
| RTX 40xx (Ada) | `sm_89` (por defecto) |
| RTX 30xx (Ampere) | `sm_86` |
| A100 | `sm_80` |
| RTX 20xx, GTX 16xx (Turing) | `sm_75` |

Para ver la de la GPU instalada:

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv
```

(`compute_cap` 8.6 corresponde a `sm_86`, etc.)

### 2.4 Compilar

Desde la raíz del proyecto:

```bash
make                      # versión CUDA  -> ./octree
make ARCH=sm_86           # ... con otra arquitectura de GPU
make -C cpu_single        # CPU 1 hilo    -> cpu_single/octree_cpu
make -C cpu_multi         # CPU OpenMP    -> cpu_multi/octree_cpu_mt
```

---

## 3. Uso rápido

```bash
# GPU: octree de profundidad 5 sobre cortex.mdl, modo adaptativo
make run LEVEL=5

# Lo mismo sin mensajes intermedios
make run LEVEL=5 QUIET=1

# Modo uniforme (subdivide todas las hojas)
make run LEVEL=5 MODE=uniform

# CPU secuencial y CPU multihilo con 8 hilos
make -C cpu_single run LEVEL=5
make -C cpu_multi  run LEVEL=5 THREADS=8

# Comprobar que las tres versiones dan el mismo resultado
./verificar.sh 5
```

El archivo resultante queda en `output/octree_pruned_level_5.vtk` (ver la
sección 6 para abrirlo en ParaView).

También se pueden llamar los ejecutables directamente. Escriben el VTK en
`output/` del directorio actual, que `make run` crea pero la llamada directa no:

```bash
mkdir -p output
./octree <nivel> <archivo.mdl> [--quiet|-q] [--uniform|-u] [--adaptive|-a] [--heredar]
./cpu_single/octree_cpu 5 cortex.mdl --quiet
OMP_NUM_THREADS=8 ./cpu_multi/octree_cpu_mt 5 cortex.mdl --quiet
./octree --help
```

### Parámetros

| Parámetro | Descripción | Valores |
| :--- | :--- | :--- |
| `LEVEL` | Profundidad máxima del octree. | `1` a `20`. Por defecto `3`. Sugeridos: `5` (segundos), `7`–`9` (cómputo intensivo). |
| `MDL` | Modelo de entrada. | Archivo `.mdl`. Por defecto `cortex.mdl`. |
| `MODE` | Modo de refinamiento (sección 4). | `adaptive` (por defecto) o `uniform`. |
| `QUIET` | Omite los mensajes por etapa; mantiene el resumen y la tabla final. | `0` (por defecto) o `1`. |
| `THREADS` | Solo `cpu_multi`: número de hilos OpenMP. | Por defecto, todos (`nproc`). |
| `ARCH` | Solo CUDA: arquitectura de la GPU. | Por defecto `sm_89`. |

La bandera `--heredar` activa una mejora opcional: los hijos de hojas INSIDE
heredan el estado y no se reclasifican. Produce la misma malla y acelera sobre
todo el modo uniforme (ver `benchmark_logs/validacion_desglose/`).

> **Memoria:** el número de cubos crece unas 4 veces por nivel en modo
> adaptativo y hasta 8 veces en modo uniforme. Con una GPU de 6 GB el límite
> es el nivel 11 en adaptativo y el 9 en uniforme
> (`benchmark_logs/memoria_limite_2026-12-10/`).

---

## 4. Modos de refinamiento

### `MODE=adaptive` — adaptativo con balance 2:1 (por defecto)

Solo se subdividen los cubos `BORDER`; los `INSIDE` se conservan como hojas.
Después de cada etapa se aplica un balance **2:1**: dos hojas que se tocan por
cara, arista o vértice no pueden diferir en más de un nivel. Para lograrlo
también pueden subdividirse vecinos `INSIDE` más gruesos. `LEVEL` es la
profundidad máxima; no obliga a refinar todo el dominio.

### `MODE=uniform` — uniforme

Todas las hojas vivas se subdividen en cada nivel, sin balance. Tiene la misma
resolución en la superficie que el modo adaptativo, pero también refina el
interior, por lo que produce muchos más cubos.

En ambos modos los cubos `OUTSIDE` se podan en cada etapa.

**Comparación a nivel 5 con `cortex.mdl`** (idéntica en las tres versiones):

| Modo | Hojas finales | Dentro | Borde |
| :--- | ---: | ---: | ---: |
| `adaptive` | 5.501 | 2.029 | 3.472 |
| `uniform`  | 10.646 | 7.174 | 3.472 |

El mismo detalle de superficie (3.472 cubos borde) con la mitad de las hojas.

---

## 5. Tiempo y memoria por nivel

Las tres versiones imprimen al final una tabla con el tiempo y la memoria de
cada nivel (también con `QUIET=1`). Ejemplo de la versión CUDA
(`make run LEVEL=5 QUIET=1`):

```text
=== Tiempo y VRAM por nivel ===
 Nivel |      Hojas |     Dentro |      Borde |    Octree | Pico etapa | Tiempo (s)
-------+------------+------------+------------+-----------+------------+-----------
     1 |          8 |          0 |          8 |     384 B |  111.52 KB |     0.004
     2 |         55 |          1 |         54 |   2.58 KB |  116.77 KB |     0.003
     3 |        252 |         50 |        202 |  11.81 KB |  151.36 KB |     0.003
     4 |       1173 |        325 |        848 |  54.98 KB |  267.61 KB |     0.003
     5 |       5501 |       2029 |       3472 | 257.86 KB |  807.42 KB |     0.004
-------+------------+------------+------------+-----------+------------+-----------
  Tamano de un cubo en VRAM     : 48 B
  Malla en VRAM (constante)     : 110.77 KB
  Pico calculado del algoritmo  : 807.42 KB
  Pico medido por el driver     : 4.00 MB
  Contexto CUDA (linea base)    : 1.04 GB
  VRAM total del dispositivo    : 6.00 GB
  Tiempo total de refinamiento  : 0.018 s
```

| Columna | Significado |
| :--- | :--- |
| `Octree` | Memoria que ocupa el octree en ese nivel: `hojas × sizeof(Cube)`. |
| `Pico etapa` | Máximo de memoria viva durante la etapa (entrada + salida + auxiliares, o los dos arreglos de la poda), incluida la malla. |
| `Tiempo (s)` | Tiempo de pared de la etapa: refinar + clasificar + podar. |

* `sizeof(Cube)` es 48 B en CUDA y 24 B en CPU: la versión GPU guarda además
  `grid_index` y `path_code`, que permiten buscar vecinos en la GPU.
* El pico *calculado* es exacto y comparable entre niveles. El *medido por el
  driver* (`cudaMemGetInfo`) se redondea a bloques de ~2 MB.
* La línea base del contexto CUDA (~1 GB) es del driver y se descuenta.
* Las versiones CPU reportan `VmHWM`, el pico real de memoria del proceso.

### Resultados medidos (cortex.mdl, modo adaptativo)

Speedup = tiempo de `cpu_multi` / tiempo de CUDA (GPU `sm_89` de 6 GB):

| Nivel | Hojas | cpu_multi (s) | CUDA (s) | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 105.634 | 4,488 | 0,060 | 75× |
| 8 | 435.534 | 87,711 | 0,142 | 618× |
| 9 | 1.774.792 | 1783,946 | 0,549 | 3249× |
| 11 | 28.786.868 | — | 7,760 | solo GPU |

Tablas completas: `benchmark_logs/memoria_limite_2026-12-10/README.md`.

---

## 6. Visualización en ParaView

| Versión | Adaptativo | Uniforme |
| :--- | :--- | :--- |
| CUDA | `output/octree_pruned_level_N.vtk` | `output/octree_uniform_level_N.vtk` |
| CPU 1 hilo | `cpu_single/output/octree_cpu_single_level_N.vtk` | `cpu_single/output/octree_cpu_single_uniform_level_N.vtk` |
| CPU OpenMP | `cpu_multi/output/octree_cpu_multi_level_N.vtk` | `cpu_multi/output/octree_cpu_multi_uniform_level_N.vtk` |

1. Abrir ParaView y `File` → `Open` → el archivo `.vtk`.
2. Pulsar **Apply**.
3. Cambiar la representación a `Surface` o `Surface With Edges`.
4. Colorear por **state** (0 fuera, 1 dentro, 2 borde) o por **level**.

Desde WSL, los archivos se abren en Windows en
`\\wsl.localhost\Ubuntu\home\<usuario>\RefinamientoMallas_memoriaUSM\output\`.

Los `.vtk` no se incluyen en el repositorio (llegan a varios GB); se regeneran
ejecutando el programa.

---

## 7. Verificación

**Comprobación cruzada** de las tres versiones (compila, ejecuta ambos modos y
compara los conteos finales):

```bash
./verificar.sh        # nivel 5 por defecto
./verificar.sh 7      # recomendado para validar cambios
```

**Analizador de VTK:** muestra la distribución de celdas por nivel y comprueba
la regla 2:1 (código de salida `0` si se cumple, `2` si hay violaciones):

```bash
make analyze archive=output/octree_pruned_level_5.vtk
```

---

## 8. Estructura del proyecto

```text
├── Makefile                  # versión CUDA (make, make run, make analyze)
├── src/                      # código CUDA
├── cpu_single/               # versión CPU secuencial
├── cpu_multi/                # versión CPU OpenMP
├── cortex.mdl                # modelo de entrada por defecto
├── verificar.sh              # comprobación cruzada de las tres versiones
├── vtk_refinement_analyzer/  # analizador de niveles y balance 2:1
├── tools/                    # conversión .oct -> .vtk
├── experimental/             # descomposición por subárboles (menos VRAM)
├── experimental2/            # unión de hojas y exportación de superficie
├── experimental3/            # octree guardado como DAG con simetrías
├── experimental4/            # versión GPU del mallado de MixedOcTree
├── external/MixedOcTree/     # submódulo de referencia (lo usa experimental4)
├── benchmark_logs/           # mediciones, scripts y resultados
├── resultados_pruebas.md     # resumen de pruebas
├── mejoras.md                # ideas de optimización
├── INSTRUCTIVO.txt           # resumen de comandos
└── presentacion_octree_cuda.pdf
```

Cada carpeta `experimental*` tiene su propio `README.md` y `Makefile`.

---

## 9. Limpieza

```bash
make clean && make -C cpu_single clean && make -C cpu_multi clean
```

---

## 10. Problemas frecuentes

| Síntoma | Solución |
| :--- | :--- |
| `nvcc: command not found` | Instalar el CUDA Toolkit (sección 2.1) o agregar `/usr/local/cuda/bin` al `PATH`. |
| `no kernel image is available for execution on the device` | Compilar con la arquitectura correcta: `make clean && make ARCH=sm_XX`. |
| `CUDA driver version is insufficient` | Actualizar el driver NVIDIA (en WSL2, el de Windows). |
| La ejecución se detiene por memoria | Bajar `LEVEL`, usar `MODE=adaptive` o probar `experimental/`. |
| `make` falla en PowerShell | Ejecutar dentro de WSL o Linux. |
