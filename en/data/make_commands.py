"""
    Creates the data pack that places the gates.
"""


import argparse
import csv
import json
from pathlib import Path

CELL = (5, 3, 3)                  # size of 1 gate (x, y, z)
TEMPLATE_ORIGIN = (-89, 36, -28)  # coordinates of the template of the gate with gate ID 0
TEMPLATE_STEP = (0, 0, 3)         # offset of the template coordinates each time the gate ID increases by 1
STEP_ROW = (0, -3, 0)             # offset of the destination coordinates each time the row increases by 1
STEP_COL = (0, 0, 3)              # offset of the destination coordinates each time the column increases by 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--table', type=Path, help='default: result/seed{seed}_gates.csv')
    ap.add_argument('--out', type=Path, default=Path('datapack/mlgn'))
    args = ap.parse_args()

    with (args.table or Path(f'result/seed{args.seed}_gates.csv')).open(encoding='utf-8') as f:
        table = [tuple(int(t[k]) for k in ('layer', 'row', 'col', 'gate_id')) for t in csv.DictReader(f)]

    fdir = args.out / 'data' / 'mlgn' / 'functions'
    fdir.mkdir(parents=True, exist_ok=True)
    (args.out / 'pack.mcmeta').write_text(
        json.dumps({'pack': {'pack_format': 6, 'description': 'MLGN: place logic gates with /clone'}}, indent=2) + '\n',
        encoding='utf-8', newline='\n')
    for layer in sorted({t[0] for t in table}):
        lines = [f'# MLGN layer {layer}: the block at the execution position = min corner of gate (row 0, col 0)']
        for _, r, c, g in (t for t in table if t[0] == layer):
            src0 = [o + g * s for o, s in zip(TEMPLATE_ORIGIN, TEMPLATE_STEP)]
            src1 = [p + n - 1 for p, n in zip(src0, CELL)]
            dst = [r * a + c * b for a, b in zip(STEP_ROW, STEP_COL)]
            lines.append('clone {} {} {} {} {} {} '.format(*src0, *src1) + ' '.join(f'~{v}' for v in dst))
        (fdir / f'place_layer{layer}.mcfunction').write_text('\n'.join(lines) + '\n', encoding='utf-8', newline='\n')
        print(f'place_layer{layer}.mcfunction: {len(lines) - 1} gates')


if __name__ == '__main__':
    main()
