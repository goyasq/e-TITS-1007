import os

viz_in_ablation = sorted([f for f in os.listdir('ablation') if f.startswith('v_') and f.endswith('.py')])
print('v_* visualization scripts in ablation/:')
for f in viz_in_ablation:
    size = os.path.getsize('ablation/' + f)
    print(' ', f, '(%d bytes)' % size)

print()
print('Pipeline figures in root:')
for f in sorted(os.listdir('.')):
    if (f.startswith('pipeline_') or f.startswith('vrp_')) and f.endswith('.png'):
        size = os.path.getsize(f)
        print(' ', f, '(%d bytes)' % size)

# Check what data these scripts reference (look for simulated_terrain)
print()
for fname in viz_in_ablation:
    fpath = 'ablation/' + fname
    with open(fpath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    refs = []
    for line in content.split('\n'):
        if 'simulated_terrain' in line and not line.strip().startswith('#'):
            refs.append(line.strip()[:80])
    if refs:
        print(fname)
        for r in refs[:3]:
            print('  ' + r)