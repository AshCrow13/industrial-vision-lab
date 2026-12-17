# Industrial Vision Lab (`industrial-vision-lab`)

**Idioma / Language:** **Español** | [English](README.en.md)

Laboratorio modular y **benchmark reproducible de visión artificial industrial** en Python puro, diseñado para experimentar con algoritmos clásicos de OpenCV, análisis estructural de contornos/manchas y evaluación cuantitativa bajo perturbaciones controladas.

> **Relación con el ecosistema:**
> - Evolución experimental de los scripts de práctica en Python (`Robot-imagen`), complementando al proyecto de portafolio web ([`visual-parts-catalog`](https://github.com/AshCrow13/visual-parts-catalog)).
> - Pensado como entorno de pruebas futuras: permite agregar nuevos algoritmos (por ejemplo embeddings ONNX, CLIP o MobileNet) mediante un decorador `@register_matcher` sin modificar el motor de benchmark.

---

## Estructura del proyecto

```text
industrial-vision-lab/
├── data/samples/                  # 4 piezas reales del Laboratorio CIM (UBB)
├── src/vision_lab/
│   ├── preprocessing.py           # Carga, umbralización (auto/otsu/adaptive/fixed) y dataset
│   ├── types.py                   # Modelos tipados (dataclasses)
│   ├── inspection/
│   │   ├── classifier.py          # Clasificación estructural Macho / Hembra / Indeterminado
│   │   └── blobs.py               # Análisis de contornos, cavidades, manchas y overlay visual
│   ├── matchers/
│   │   ├── base.py                # Contrato abstracto BaseMatcher + utilidades RANSAC
│   │   ├── registry.py            # Registro de plugins (@register_matcher)
│   │   ├── template.py            # Template Matching (TM_CCOEFF_NORMED)
│   │   ├── histogram.py           # Correlación de histogramas (64 bins)
│   │   ├── orb.py                 # ORB + Hamming + RANSAC
│   │   ├── sift.py                # SIFT + Lowe ratio + RANSAC
│   │   ├── hu_moments.py          # Momentos invariantes de Hu + polaridad
│   │   └── hybrid.py              # Motor híbrido SIFT + Hu + polaridad
│   ├── benchmark/
│   │   ├── perturbations.py       # 9 escenarios reproducibles (rotación, escala, ruido, oclusión)
│   │   ├── runner.py              # Evaluación cruzada algoritmo × escenario × pieza
│   │   └── reporting.py           # Exportación Markdown, CSV, JSON y gráficos PNG
│   └── cli.py                     # CLI `vision-lab`
└── tests/                         # Suite automatizada con Pytest
```

---

## Algoritmos incluidos

| Nombre | Clase | Estrategia |
| :--- | :--- | :--- |
| `template` | `TemplateMatcher` | Correlación normalizada directa (`cv2.matchTemplate`) |
| `histogram` | `HistogramMatcher` | Correlación global de histogramas de intensidad (64 bins) |
| `orb` | `OrbRansacMatcher` | Puntos clave binarios ORB + Hamming + homografía RANSAC |
| `sift` | `SiftRansacMatcher` | Características SIFT + ratio test de Lowe + RANSAC |
| `hu_moments` | `HuMomentsMatcher` | Momentos de Hu (`cv2.matchShapes`) + consistencia `Macho`/`Hembra` |
| `hybrid` | `HybridSiftHuMatcher` | Fusión SIFT+RANSAC con respaldo de Hu y penalización de polaridad |

---

## Uso rápido (CLI)

### 1. Instalar dependencias con `uv`

```bash
uv sync
```

> **Alternativa sin `uv`:** puedes instalar el paquete en modo editable con `pip install -e .` (o `pip install -e ".[dev]"` si instalas las herramientas de desarrollo) y ejecutar directamente `vision-lab ...`.

### 2. Comandos disponibles

```bash
# Listar algoritmos registrados
uv run vision-lab list-matchers

# Inspeccionar geometría, clasificación y manchas de una pieza (+ overlay opcional)
uv run vision-lab inspect data/samples/EspadaMacho.jpg --output reports/overlay_espada.png

# Comparar una imagen contra el dataset con todos o algunos algoritmos
uv run vision-lab compare data/samples/RodamientoHembra.jpg --matchers sift,orb,hybrid

# Ejecutar benchmark completo y exportar reportes (Markdown, CSV, JSON y PNGs)
uv run vision-lab benchmark --output-dir reports/latest
```

Escenarios de perturbación incluidos por defecto: `identity`, `rot_20`, `rot_45_scale_85`, `rot_90`, `rot_180`, `scale_75`, `brightness_noise`, `gaussian_blur` y `partial_occlusion`.

---

## Cómo agregar un nuevo algoritmo (Plugin)

Solo necesitas heredar de `BaseMatcher` y decorar la clase con `@register_matcher`:

```python
import numpy as np
from vision_lab.matchers import BaseMatcher, register_matcher
from vision_lab.types import MatchResult


@register_matcher
class CustomEmbeddingMatcher(BaseMatcher):
    name = "custom_emb"
    description = "Similitud coseno sobre embeddings personalizados"

    def compare(
        self,
        query_gray: np.ndarray,
        query_mask: np.ndarray,
        ref_gray: np.ndarray,
        ref_mask: np.ndarray,
    ) -> MatchResult:
        # Tu lógica (ej. ONNX Runtime, MobileNet, DINOv2, etc.)
        score = 0.0
        return MatchResult(similarity=score)
```

---

## Pruebas y linter

```bash
uv run pytest -v
uv run ruff check src tests
```

---

## Resultados del benchmark

Evaluación completa ejecutada sobre **6 algoritmos × 9 escenarios × 4 piezas** (`216` evaluaciones totales; consulta también [docs/benchmark_summary.md](docs/benchmark_summary.md)):

| Algoritmo | Precisión Top-1 | Aciertos | Margen promedio | Latencia por consulta (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `hybrid` | 100.0% | 36/36 | +0.536 | 17.98 ms |
| `hu_moments` | 97.2% | 35/36 | +0.720 | 0.04 ms |
| `orb` | 97.2% | 35/36 | +0.481 | 4.64 ms |
| `sift` | 97.2% | 35/36 | +0.395 | 18.26 ms |
| `template` | 80.6% | 29/36 | +0.168 | 3.13 ms |
| `histogram` | 52.8% | 19/36 | +0.002 | 0.04 ms |

### Gráficos de precisión y latencia

![Precisión Top-1 por algoritmo y escenario](docs/assets/benchmark_accuracy.png)

![Latencia promedio por consulta](docs/assets/benchmark_latency.png)

### Overlays de inspección estructural

| `EspadaMacho.jpg` (Clasificación: `Macho`, 92%) | `RodamientoHembra.jpg` (Clasificación: `Hembra`, 78%) |
| :---: | :---: |
| ![Overlay EspadaMacho](docs/assets/overlay_espada_macho.png) | ![Overlay RodamientoHembra](docs/assets/overlay_rodamiento_hembra.png) |

---

## Ecosistema y licencia

- **Repositorio hermano (aplicación web):** [AshCrow13/visual-parts-catalog](https://github.com/AshCrow13/visual-parts-catalog)
- **Licencia:** Distribuido bajo licencia MIT. Consulta el archivo [LICENSE](LICENSE) para más detalles.
