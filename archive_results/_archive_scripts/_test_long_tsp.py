"""
Test if longer TSP time limit significantly reduces total energy.
Run M4 clustering (known good) + TSP at 60s vs 300s vs 600s for 2 areas.
This tests whether paper's lower energy might have been due to longer TSP.
"""
import subprocess, sys, json, os, time

BASE   = r"e:\TITS修改\论文二1007"
J2WH   = 1 / 3600
AREAS  = ["area_001_slope_25.18_aspvar_84.13",
          "area_003_slope_37.15_aspvar_43.68"]
N_UAVS = 8
PRIM   = "optimized_primitives_1m"


def run_m4_cluster(area):
    r = subprocess.run(
        [sys.executable, "08_clustering_m4_kmeans.py",
         "--task_id", area, "--num_uavs", str(N_UAVS),
         "--base_dir", PRIM],
        capture_output=True, text=True, cwd=BASE,
        encoding="utf-8", errors="replace")
    return r.returncode == 0


def run_tsp(area, tsp_tl, out_dir):
    r = subprocess.run(
        [sys.executable, "09_run_primitive_tsp.py",
         "--task_id", area,
         "--clustering_method", "m4_kmeans",
         "--time_limit", str(tsp_tl),
         "--primitives_dir", PRIM,
         "--output_dir", out_dir],
        capture_output=True, text=True, cwd=BASE,
        encoding="utf-8", errors="replace")
    return r.returncode == 0


def read_e(area, out_dir):
    tsp = "m4_kmeans_tsp"
    for p in [os.path.join(BASE, out_dir, tsp, area, "summary.json"),
              os.path.join(BASE, out_dir, tsp, tsp, area, "summary.json")]:
        if os.path.exists(p):
            d = json.load(open(p, encoding="utf-8", errors="replace"))
            return d["total_energy"] * J2WH
    return None


print("Clustering M4 for test areas...")
for area in AREAS:
    ok = run_m4_cluster(area)
    print(f"  {area[:20]}: {'OK' if ok else 'FAIL'}")

print(f"\n{'TSP_TL':>8} | {'area_001':>9} | {'area_003':>9} | {'mean':>9}")
print("─"*42)

for tl in [30, 60, 120, 300]:
    out_dir = f"tsp_tl_test/{tl}s"
    energies = []
    for area in AREAS:
        t0 = time.time()
        ok = run_tsp(area, tl, out_dir)
        elapsed = time.time() - t0
        e = read_e(area, out_dir) if ok else None
        energies.append(e)
    e1, e3 = energies
    mean = sum(x for x in energies if x)/len([x for x in energies if x])
    print(f"  {tl:>4}s   | {e1:>9.0f} | {e3:>9.0f} | {mean:>9.0f}")

print(f"\nReference: M4 paper = 6119 Wh, Paper M1 = 5055 Wh")
print(f"If TSP quality is the bottleneck, longer time → lower energy")
