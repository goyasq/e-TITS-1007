# Energy-Aware Multi-UAV Coverage Routing over Mountainous Terrain

**Project for IEEE Transactions on Intelligent Transportation Systems (TITS)**

A two-stage terrain-aware framework for multi-UAV coverage routing over mountainous terrain using contour-aligned primitives (CAPG) and multi-objective clustering-based fleet allocation.

---

## Project Structure

```
e-TITS-1007/
├── README.md                          ← This file
│
├── main.tex                           ← Original paper (reference)
├── paper2.tex                         ← Revised paper (current working version)
├── references.bib                     ← Bibliography
│
├── figs/                              ← Figures and plots
│
├── task_areas/                        ← 6 benchmark terrain DEMs (1km x 1km each)
│   ├── area_001_slope_25.18_aspvar_84.13_dem.npy
│   ├── area_002_slope_26.50_aspvar_124.39_dem.npy
│   └── ... (areas 003-006)
│
├── path_primitives_results/           ← Stage I output: raw CAPG primitives (~413 per terrain)
├── optimized_path_primitives/         ← Stage I output: refined primitives after split+trim (~350-668 per terrain)
│
├── results_k8/                        ← Main experimental results (K=8 UAVs)
│   ├── m1_multiobj_tsp/
│   ├── m2_altitude_tsp/
│   ├── m3_spatial_tsp/
│   ├── m4_kmeans_tsp/
│   ├── b1_lawnmower/
│   ├── b2_grid_altitude/
│   └── b3_grid_kmeans/
│
├── ablation/                          ← Ablation study and exploratory scripts
│   ├── 07_clustering_then_tsp.py      ← Old combined script
│   ├── 08_clustering_then_tsp.py      ← Old combined script
│   ├── clustering_m1_multiobj.py      ← Old M1 version
│   ├── batch_sensitivity_runner.py    ← Parameter sensitivity sweep
│   ├── convergence_analysis.py        ← M1 convergence analysis
│   ├── wind_robustness_check.py       ← Wind robustness validation
│   ├── scalability_runner.py          ← Fleet-size scalability
│   └── v_*.py                         ← Visualization scripts
│
└── archive_investigation/             ← Debug/investigation scripts (can be ignored)
```

---

## Pipeline Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│  Stage I: Terrain-Aware Task Discretization                         │
│                                                                      │
│  00_process_original_Copernicus.py                                   │
│       ↓                                                              │
│  01_data_processing.py                                               │
│       ↓                                                              │
│  02_extract_task_areas.py                                            │
│       ↓                                                              │
│  03_generate_path_primitives.py  ← CAPG Stage I (raw primitives)     │
│       ↓                                                              │
│  04_optimize_path_primitives.py    ← Refinement (split+trim)         │
│                                                                      │
│  Output: path_primitives_results/  +  optimized_path_primitives/     │
└──────────────────────────────────────────────────────────────────────┘
                               ↓
┌─��────────────────────────────────────────────────────────────────────┐
│  Stage II: Multi-UAV Fleet Allocation and Routing                    │
│                                                                      │
│  [Clustering]                                                        │
│  05_clustering_m1_multiobj.py  ← M1: multi-objective (ours)          │
│  06_clustering_m2_altitude.py  ← M2: altitude-based                  │
│  07_clustering_m3_spatial.py    ← M3: spatial strips                 │
│  08_clustering_m4_kmeans.py     ← M4: K-means                        │
│  08_clustering_m5_random.py     ← M5: random (ablation)              │
│       ↓                                                              │
│  [Routing]                                                          │
│  09_run_primitive_tsp.py        ← Energy-aware TSP (OR-Tools)       │
│  09b_route_level_repair.py      ← Route repair post-processing       │
│       ↓                                                              │
│  [Baselines]                                                         │
│  10_baseline_b1_lawnmower.py    ← B1: lawnmower pattern              │
│  11_baseline_b2_grid_altitude.py ← B2: grid + altitude clustering     │
│  11_baseline_b3_grid_kmeans.py  ← B3: grid + K-means clustering      │
└──────────────────────────────────────────────────────────────────────┘
                               ↓
                    results_k8/  (per-method, per-area summaries)
```

---

## Quick Start

### 1. Environment Setup

```bash
pip install numpy scipy matplotlib ortools
```

Key dependencies:
- **numpy**, **scipy** — numerical computation
- **matplotlib** — visualization
- **ortools** (Google OR-Tools) — TSP solver (CP-SAT + routing)
- **scikit-learn** — K-means clustering

### 2. Run Full Pipeline (K=8 UAVs)

```bash
# Stage I: Generate primitives (once per terrain)
python 03_generate_path_primitives.py --task_id area_001_slope_25.18_aspvar_84.13
python 04_optimize_path_primitives.py --task_id area_001_slope_25.18_aspvar_84.13

# Stage II: M1 clustering + TSP (main method)
python 05_clustering_m1_multiobj.py --task_id area_001_slope_25.18_aspvar_84.13 --num_uavs 8
python 09_run_primitive_tsp.py --task_id area_001_slope_25.18_aspvar_84.13 --num_uavs 8

# Baselines
python 10_baseline_b1_lawnmower.py --task_id area_001_slope_25.18_aspvar_84.13 --num_uavs 8
python 11_baseline_b2_grid_altitude.py --task_id area_001_slope_25.18_aspvar_84.13 --num_uavs 8
python 11_baseline_b3_grid_kmeans.py --task_id area_001_slope_25.18_aspvar_84.13 --num_uavs 8
```

### 3. Run Across All 6 Areas

```bash
# Process all areas in a loop
for AREA in area_001_slope_25.18_aspvar_84.13 area_002_slope_26.50_aspvar_124.39 \
           area_003_slope_37.15_aspvar_43.68 area_004_slope_25.14_aspvar_103.62 \
           area_005_slope_25.32_aspvar_64.45 area_006_slope_20.20_aspvar_45.36; do
    python 05_clustering_m1_multiobj.py --task_id $AREA --num_uavs 8
    python 09_run_primitive_tsp.py --task_id $AREA --num_uavs 8
done
```

---

## File Reference

### Core Pipeline Files (execute in order)

| File | Description |
|------|-------------|
| `00_process_original_Copernicus.py` | Process raw Copernicus GLO-30 DEM: reproject, resample, fill holes |
| `01_data_processing.py` | DEM preprocessing: merge, crop, resample to 30m grid |
| `02_extract_task_areas.py` | Extract 6 × 1km×1km benchmark tiles with varied slope/aspect |
| `03_generate_path_primitives.py` | CAPG Stage I: grow contour-aligned primitives (target 99.9% coverage) |
| `04_optimize_path_primitives.py` | Refinement: split by curvature (55° threshold) + trim endpoints |
| `05_clustering_m1_multiobj.py` | **M1 (ours):** multi-objective clustering with staged weights |
| `06_clustering_m2_altitude.py` | M2: sort by mean elevation, split into K equal groups |
| `07_clustering_m3_spatial.py` | M3: partition by horizontal strips |
| `08_clustering_m4_kmeans.py` | M4: standard 2D K-means on primitive centroids |
| `08_clustering_m5_random.py` | M5: random assignment (ablation) |
| `09_run_primitive_tsp.py` | Energy-aware per-cluster TSP using OR-Tools (300s cap) |
| `09b_route_level_repair.py` | Route post-processing: fix sharp turns, slope violations |
| `10_baseline_b1_lawnmower.py` | B1: boustrophedon lawnmower pattern |
| `11_baseline_b2_grid_altitude.py` | B2: 37.2m grid waypoints + altitude clustering |
| `11_baseline_b3_grid_kmeans.py` | B3: 37.2m grid waypoints + K-means clustering |
| `tsp_2opt_fast.py` | 2-opt heuristic TSP solver (analytical energy model, for comparison) |
| `uav_energy_model.py` | DJI Matrice 300 RTK power model: hover + cruise + vertical |
| `primitive_tsp_planner.py` | TSP planner wrapper (OR-Tools + 2opt) for full 3D route generation |

### Supporting Files

| File | Description |
|------|-------------|
| `uav_energy_model.py` | Calibrated multirotor power model (6.3kg, 5m/s cruise, 50m AGL) |
| `primitive_tsp_planner.py` | Wrapper combining TSP solving + full 3D route reconstruction |

---

## Key Parameters

| Parameter | Value | Where Defined |
|-----------|-------|---------------|
| UAV mass | 6.3 kg | `uav_energy_model.py` |
| Cruise speed | 5 m/s | `uav_energy_model.py` |
| Flight height | 50 m AGL | `09_run_primitive_tsp.py` |
| Swath width | 53.2 m | `paper2.tex` Table III |
| Track spacing | 37.2 m | `paper2.tex` Table III |
| TSP time limit | 300 s per cluster | `09_run_primitive_tsp.py` |
| M1 staging | (1,1,2) → (1,0.8,3) | `05_clustering_m1_multiobj.py` |
| Split threshold | 55° | `04_optimize_path_primitives.py` |
| Min arc between splits | 50 m | `04_optimize_path_primitives.py` |

---

## Expected Results

| Method | Total Energy (Wh) | Max UAV (Wh) | Balance (CV) | Path Length (km) |
|--------|-----------------|--------------|-------------|-----------------|
| **M1 (ours)** | **5055 ± 535** | **746 ± 34** | **0.323** | **67.3 ± 3.6** |
| M2 (Altitude) | 5503 ± 975 | 804 ± 127 | 0.378 | 75.6 ± 11.6 |
| M3 (Spatial) | 5032 ± 358 | 763 ± 50 | 0.408 | 67.6 ± 3.1 |
| M4 (K-Means) | 6119 ± 420 | 957 ± 54 | 0.171 | 79.2 ± 5.8 |
| B1 (Lawnmower) | 8466 ± 866 | 1160 ± 121 | 0.202 | 123.5 ± 0.0 |
| B2 (Grid+Alt) | 7955 ± 616 | 1111 ± 59 | 0.072 | 133.2 ± 9.2 |
| B3 (Grid+KM) | 7367 ± 586 | 1069 ± 92 | 0.121 | 128.7 ± 8.5 |

*Results are averaged over 6 mountainous benchmark areas, K=8 UAVs.*

---

## Notes

- **CAPG primitive count**: Raw primitives (~413 per terrain, reported as ~450±50 in paper) are refined to 350-668 primitives after Stage I split+trim. All M1-M4 methods use the same refined set.
- **TSP solver**: OR-Tools with Guided Local Search, 300s per cluster. Alternative `tsp_2opt_fast.py` uses 2-opt heuristic with analytical connector energy.
- **Energy model**: Multirotor power model accounting for hover, forward cruise, and vertical motion, calibrated for DJI Matrice 300 RTK.
- **Terrain data**: 6 benchmark areas near Huangshan, China, extracted from Copernicus GLO-30 DEM (30m resolution).