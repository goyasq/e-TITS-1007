#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Algorithm Improvement #1: Routing-Aware Endpoint Alignment

After step04 produces optimized primitives, this post-processing step
"aligns" primitive endpoints by nudging nearby endpoint-pairs toward
each other. This reduces TSP connector energy.

Method:
  1. For every primitive, compute its two endpoints (start, end).
  2. Build a KD-tree of all 2N endpoints.
  3. For each endpoint E_i of primitive P_i, find the nearest endpoint
     E_j of any OTHER primitive P_j within threshold D_snap.
  4. If D_current > D_close_threshold:
       Append one extra waypoint along (E_i → E_j), at distance
       D_approach from E_i.  This reduces connector from D_current
       to (D_current - D_approach).
  5. Save aligned primitives to  {base_dir}/{task_id}/endpoint_aligned_primitives.npy

Energy impact estimate:
  - Each nudge adds D_approach meters of flight (at ~60 W average).
  - But reduces connector by ~(D_current - D_approach) meters.
  - Net gain if connector reduction × energy_rate > nudge × energy_rate.
  - Since connector usually costs MORE energy (altitude change), net
    gain is typically positive.

Usage:
  python _algo_improvement1_endpoint_align.py --task_id <area_id>
                                               --base_dir optimized_primitives_1m
                                               [--d_snap 30.0]
                                               [--d_approach 5.0]
"""
import os, sys, argparse, time
import numpy as np
try:
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("[WARN] scipy not found; using brute-force distance search")

BASE = r"e:\TITS修改\论文二1007"

# ─────────────────────────────────────────────────────────────────
def load_primitives(base_dir, task_id):
    path = os.path.join(base_dir, task_id, "optimized_path_primitives.npy")
    if not os.path.exists(path):
        path = os.path.join(base_dir, task_id, "path_primitives.npy")
    raw = np.load(path, allow_pickle=True)
    # The file is a 0-d object array wrapping a dict
    if raw.ndim == 0:
        data = raw.item()
        if isinstance(data, dict):
            return data.get("optimized_primitives", data.get("primitives", []))
    # Or a plain array of objects (list of arrays)
    return list(raw)

def save_primitives(prims, base_dir, task_id, orig_path=None,
                    filename="endpoint_aligned_primitives.npy"):
    """Save aligned primitives, preserving the dict wrapper if the original used one."""
    out = os.path.join(base_dir, task_id, filename)
    if orig_path and os.path.exists(orig_path):
        raw = np.load(orig_path, allow_pickle=True)
        if raw.ndim == 0:
            data = dict(raw.item())
            key = "optimized_primitives" if "optimized_primitives" in data else "primitives"
            data[key] = prims
            np.save(out, data)
            return out
    np.save(out, np.array(prims, dtype=object))
    return out

def dist2d(a, b):
    return np.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

def endpoint_align(primitives, d_snap=30.0, d_approach=5.0, verbose=True):
    """
    For each pair of primitives whose nearest endpoints are within d_snap,
    add a 'nudge' waypoint at the far end to approach the neighbor.

    Returns:
        new_primitives: modified list
        n_nudged: number of endpoints nudged
        connector_saved_m: estimated total connector distance reduction (m)
    """
    if len(primitives) == 0:
        return primitives, 0, 0.0

    # Build endpoint array: [prim_idx, end_idx(0=start,1=end), x, y, z]
    endpoints = []  # (prim_idx, end_idx, x, y, z)
    for i, p in enumerate(primitives):
        if p is None or len(p) < 2:
            continue
        coords = np.array(p)
        endpoints.append((i, 0, coords[0,0], coords[0,1], coords[0,2] if coords.shape[1]>2 else 0))
        endpoints.append((i, 1, coords[-1,0], coords[-1,1], coords[-1,2] if coords.shape[1]>2 else 0))

    ep_xy = np.array([[e[2],e[3]] for e in endpoints])

    # Build KD-tree or brute force
    if HAS_SCIPY and len(ep_xy) >= 4:
        tree = cKDTree(ep_xy)
        dists, idxs = tree.query(ep_xy, k=3)  # k=3: self + 2 nearest
    else:
        # Brute force
        n = len(ep_xy)
        dists_all = np.sqrt(((ep_xy[:,None,:] - ep_xy[None,:,:])**2).sum(axis=2))
        np.fill_diagonal(dists_all, np.inf)
        idxs = np.argsort(dists_all, axis=1)[:,:3]
        dists = dists_all[np.arange(n)[:,None], idxs]

    new_primitives = [np.array(p) if p is not None else None for p in primitives]
    n_nudged = 0
    connector_saved_m = 0.0
    nudged_set = set()  # avoid double-nudging same endpoint

    for ei, (pi, end_i, xi, yi, zi) in enumerate(endpoints):
        # Find nearest endpoint from a DIFFERENT primitive
        for rank in range(1, min(3, len(endpoints))):
            j = idxs[ei, rank]
            pj = endpoints[j][0]
            if pj == pi:
                continue  # same primitive, skip
            ej = endpoints[j][1]
            dist_ij = dists[ei, rank]
            if dist_ij > d_snap:
                break  # too far, no more candidates

            key = (min(pi,pj), max(pi,pj), min(end_i,ej), max(end_i,ej))
            if key in nudged_set:
                break
            nudged_set.add(key)

            # Compute nudge direction: from E_i toward E_j
            xj, yj, zj = endpoints[j][2], endpoints[j][3], endpoints[j][4]
            dx, dy = xj - xi, yj - yi
            dist_horiz = np.sqrt(dx**2 + dy**2)
            if dist_horiz < 1e-3:
                break

            # Create nudge point d_approach meters from E_i toward E_j
            frac = min(d_approach / dist_horiz, 0.45)  # go at most 45% of the way
            nx = xi + frac * dx
            ny = yi + frac * dy
            nz = zi + frac * (zj - zi)
            nudge_pt = np.array([nx, ny, nz])

            # Append/prepend nudge to the appropriate end
            prims_i = new_primitives[pi]
            if prims_i is None or len(prims_i) < 2:
                break
            if end_i == 1:  # nudge at the END
                new_primitives[pi] = np.vstack([prims_i, nudge_pt])
            else:           # nudge at the START (prepend)
                new_primitives[pi] = np.vstack([nudge_pt, prims_i])

            n_nudged += 1
            connector_saved_m += dist_ij - dist_horiz * (1 - frac)
            break

    if verbose:
        print(f"  Endpoint alignment: {n_nudged}/{len(endpoints)} endpoints nudged")
        print(f"  Estimated connector distance reduction: {connector_saved_m:.1f} m")

    return new_primitives, n_nudged, connector_saved_m


def main():
    parser = argparse.ArgumentParser(description="Endpoint alignment post-processing")
    parser.add_argument("--task_id", required=True)
    parser.add_argument("--base_dir", default="optimized_primitives_1m")
    parser.add_argument("--d_snap", type=float, default=30.0,
                        help="Max snap distance (m). Endpoints farther than this are not nudged.")
    parser.add_argument("--d_approach", type=float, default=5.0,
                        help="How far to extend each endpoint toward its neighbor (m)")
    parser.add_argument("--all_areas", action="store_true",
                        help="Process all 6 standard areas")
    args = parser.parse_args()

    t0 = time.time()
    AREAS = [
        "area_001_slope_25.18_aspvar_84.13",
        "area_002_slope_26.50_aspvar_124.39",
        "area_003_slope_37.15_aspvar_43.68",
        "area_004_slope_25.14_aspvar_103.62",
        "area_005_slope_25.32_aspvar_64.45",
        "area_006_slope_20.20_aspvar_45.36",
    ]

    task_ids = AREAS if args.all_areas else [args.task_id]

    total_nudged = 0
    total_saved = 0.0

    for tid in task_ids:
        print(f"\nArea: {tid[:20]}...")
        prims = load_primitives(args.base_dir, tid)
        print(f"  Loaded {len(prims)} primitives")

        new_prims, n, saved = endpoint_align(prims, d_snap=args.d_snap,
                                              d_approach=args.d_approach)
        total_nudged += n
        total_saved += saved

        orig_path = os.path.join(args.base_dir, tid, "optimized_path_primitives.npy")
        out = save_primitives(new_prims, args.base_dir, tid, orig_path=orig_path)
        print(f"  Saved → {out}")

    print(f"\nTotal nudged endpoints: {total_nudged}")
    print(f"Total connector reduction: {total_saved:.1f} m")
    print(f"Time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
