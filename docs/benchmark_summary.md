# Reporte de Benchmark — Industrial Vision Lab

## Ranking general de algoritmos

| Algoritmo | Precision Top-1 | Aciertos | Margen promedio | Latencia por consulta (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `hybrid` | 100.0% | 36/36 | +0.536 | 17.98 ms |
| `hu_moments` | 97.2% | 35/36 | +0.720 | 0.04 ms |
| `orb` | 97.2% | 35/36 | +0.481 | 4.64 ms |
| `sift` | 97.2% | 35/36 | +0.395 | 18.26 ms |
| `template` | 80.6% | 29/36 | +0.168 | 3.13 ms |
| `histogram` | 52.8% | 19/36 | +0.002 | 0.04 ms |

## Matriz de precision por escenario

| Algoritmo | identity | rot_20 | rot_45_scale_85 | rot_90 | rot_180 | scale_75 | brightness_noise | gaussian_blur | partial_occlusion |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `hu_moments` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 75% |
| `orb` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 75% | 100% |
| `sift` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 75% | 100% |
| `template` | 100% | 100% | 50% | 25% | 100% | 50% | 100% | 100% | 100% |
| `histogram` | 100% | 25% | 25% | 100% | 100% | 25% | 25% | 25% | 50% |

## Errores de clasificacion detectados

- **`hu_moments`:** Rodamiento Macho -> Espada Macho (1)
- **`orb`:** Rodamiento Hembra -> Sin coincidencia (1)
- **`sift`:** Rodamiento Hembra -> Sin coincidencia (1)
- **`template`:** Espada Hembra -> Rodamiento Hembra (2), Espada Macho -> Rodamiento Hembra (3), Rodamiento Macho -> Espada Macho (1), Rodamiento Macho -> Rodamiento Hembra (1)
- **`histogram`:** Espada Macho -> Espada Hembra (1), Espada Macho -> Rodamiento Hembra (4), Rodamiento Hembra -> Espada Hembra (6), Rodamiento Macho -> Espada Hembra (1), Rodamiento Macho -> Espada Macho (4), Rodamiento Macho -> Rodamiento Hembra (1)
