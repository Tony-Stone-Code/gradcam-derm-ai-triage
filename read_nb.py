import json

with open('CNN_skincancer_FIX.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

for i, cell in enumerate(nb['cells'][:20]):
    print(f"--- Cell {i} ({cell['cell_type']}) ---")
    source = ''.join(cell['source'])
    print(source[:800] + ('...' if len(source) > 800 else ''))
    print()
