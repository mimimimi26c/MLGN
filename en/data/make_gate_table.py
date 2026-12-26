"""
    Builds the gate table (layer, row, column, gate ID) from the trained weights.

    Gate ID:
        ID = 8·f(1,1) + 4·f(1,0) + 2·f(0,1) + f(0,0)
        f(a, b) is the output of the gate, a is the 1st input, b is the 2nd input

        ID  f(0,0) f(0,1) f(1,0) f(1,1)  Name
        0    0      0      0      0     0
        1    1      0      0      0     NOR
        2    0      1      0      0     NOT a AND b
        3    1      1      0      0     NOT a
        4    0      0      1      0     a AND NOT b
        5    1      0      1      0     NOT b
        6    0      1      1      0     XOR (excluded)
        7    1      1      1      0     NAND
        8    0      0      0      1     AND
        9    1      0      0      1     XNOR (excluded)
        10    0      1      0      1     b
        11    1      1      0      1     NOT a OR b
        12    0      0      1      1     a
        13    1      0      1      1     a OR NOT b
        14    0      1      1      1     OR
        15    1      1      1      1     1
"""


import argparse
import csv
import json
from pathlib import Path

import torch

from train import DEPTH, GATE_MASK, K, N, PINS, W, distributed_order, load_mnist


def to_id(col):
    return int(f'{col:04b}'[::-1], 2)


def make_table(state):
    rows = []
    for i in range(DEPTH):
        w = state[f'{i}.layer.weights'].clone()
        w[:, GATE_MASK] = float('-inf')
        pos = distributed_order() if i == DEPTH - 1 else torch.arange(N)
        for g, col in zip(pos.tolist(), w.argmax(-1).tolist()):
            rows.append((i + 1, g // W, g % W, to_id(col)))
    return sorted(rows)


def predict(rows, x):
    cur = x.long()
    for i, ((ar, ac), (br, bc)) in enumerate(PINS):
        layer = [t for t in rows if t[0] == i + 1]

        def read(dr, dc):
            return torch.tensor([(r + dr) * W + c + dc if 0 <= r + dr < 28 and 0 <= c + dc < 28 else N
                                 for _, r, c, _ in layer])

        pad = torch.cat([cur, cur.new_zeros(len(cur), 1)], dim=1)          # 0 outside the grid
        a, b = pad[:, read(ar, ac)], pad[:, read(br, bc)]
        gid = torch.tensor([g for *_, g in layer])
        cur = cur.new_zeros(len(cur), N)
        cur[:, [r * W + c for _, r, c, _ in layer]] = (gid >> (2 * a + b)) & 1
    last = [t for t in rows if t[0] == DEPTH]
    score = torch.zeros(len(cur), K, dtype=torch.long)
    for _, r, c, _ in last:
        score[:, (c + 3 * r) % K] += cur[:, r * W + c]                     # count with distributed class assignment
    return score.argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data', default='mnist')
    ap.add_argument('--dir', type=Path, default=Path('result'))
    args = ap.parse_args()

    state = torch.load(args.dir / f'seed{args.seed}.pt', map_location='cpu')
    rows = make_table(state)
    out = args.dir / f'seed{args.seed}_gates.csv'
    with out.open('w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f, lineterminator='\n')
        wr.writerow(['layer', 'row', 'col', 'gate_id'])
        wr.writerows(rows)

    _, (xte, yte) = load_mnist(args.data, 'cpu')
    acc = int((predict(rows, xte) == yte).sum()) / len(yte)
    rec = json.loads((args.dir / f'seed{args.seed}.json').read_text(encoding='utf-8'))['acc_final']
    print(f'{out}: {len(rows)} gates, acc(table)={acc:.4f}, acc_final(json)={rec:.4f}')
    if acc != rec:
        raise SystemExit('accuracy mismatch')


if __name__ == '__main__':
    main()
