#!/usr/bin/env python3
"""v_CAPG_vis.py: Interactive visualizer for the CAPG primitive generation pipeline.

Generates visualizations for all three CAPG pipeline stages:
  1) Seed points and elevation contours on the terrain DEM
  2) Raw CAPG primitives grown from contour-following
  3) Refined primitives after curvature-splitting and endpoint-trimming

Also produces per-UAV cluster assignments and route projections.

Note: This script uses simulated terrain data (simulated_terrain_01). For real
Huangshan benchmark tiles, adapt the data paths to task_areas/ and run
the pipeline scripts (03 and 04) first to generate the required primitive files.

See README.md for overall project structure.
"""