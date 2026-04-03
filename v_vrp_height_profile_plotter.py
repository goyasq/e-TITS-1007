#!/usr/bin/env python
"""
v_vrp_height_profile_plotter.py: Plots 3D height profiles of multi-UAV VRP routes.

For each UAV, overlays the flight altitude profile (above sea level) against the
underlying terrain elevation along the 3D route. This visualization reveals:
  - How flight altitude tracks terrain (AGL stability)
  - Climb/descend events at terrain peaks and valleys
  - Connector segments vs. primitive traversal segments

Input: VRP route results from the TSP routing stage (09_run_primitive_tsp.py or
optimized_simulated_vrp_results/ directory).

See README.md for overall project structure.
"""