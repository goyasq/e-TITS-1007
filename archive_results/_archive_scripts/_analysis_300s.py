"""Analysis of OR-Tools 300s vs paper reproduction."""

cluster_energies_2opt_MJ = [2.275, 2.355, 2.382, 2.482, 2.268, 2.421, 2.335, 1.898]
total_2opt_MJ = sum(cluster_energies_2opt_MJ)

cluster0_300s = 3.030   # OR-Tools 300s, cluster 0 already done
ratio = cluster0_300s / cluster_energies_2opt_MJ[0]  # = 1.331

total_300s_est_MJ = total_2opt_MJ * ratio
total_300s_est_Wh = total_300s_est_MJ * 1e6 / 3600

print("=" * 60)
print("ANALYSIS: Can 300s OR-Tools reproduce paper numbers?")
print("=" * 60)
print(f"  2-opt analytical total:    {total_2opt_MJ:.3f} MJ = {total_2opt_MJ*1e6/3600:.0f} Wh")
print(f"  OR-Tools cluster 0 ratio:  {ratio:.3f}x")
print(f"  Estimated 300s total:      {total_300s_est_MJ:.3f} MJ = {total_300s_est_Wh:.0f} Wh")
print(f"  Paper target:              18.198 MJ = 5055 Wh")
print(f"  Gap from paper (est):      +{(total_300s_est_Wh/5055-1)*100:.1f}%")
print()
print("Root cause (two separate issues):")
print(f"  1. Current code: 668 primitives/area vs paper's ~450")
print(f"     Primitive ratio: {668/450:.2f}x more traversal path")
print(f"  2. 2-opt analytical UNDERESTIMATES by {(ratio-1)*100:.0f}%")
print(f"     (ignores terrain height variation along connectors)")
print()
print("Coincidence: errors nearly cancel for 2-opt result!")
print(f"  2-opt seems close to paper but for the wrong reasons:")
print(f"  More primitives (+{(668/450-1)*100:.0f}%) x underestimated cost (/{ratio:.2f}) = ~neutral")
print()
print("Conclusion:")
print("  300s OR-Tools with current primitives (668) will give")
print(f"  ~{total_300s_est_Wh:.0f} Wh, NOT the paper's 5055 Wh.")
print("  The paper's numbers cannot be reproduced without")
print("  regenerating Stage I primitives with original parameters.")
