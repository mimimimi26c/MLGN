"""
    Trains a logic gate network suited to a redstone implementation, using the Griffith library.
    Base method: Deep Differentiable Logic Gate Networks (Petersen et al., 2022)
    The following are changed to make the implementation easier.
    - Wiring: the wiring is patterned. Each gate takes its inputs only from its own cell and the eight surrounding cells.
    - Class assignment: distributed class assignment is used so that each class covers the whole input (the output of the gate at row r, column c is assigned to class (c + 3r) mod 10. See README.html).
    - Gate candidates: the network is trained to consist of the 14 types other than XOR and XNOR, because XOR and XNOR are large and also take 3 redstone ticks.
"""


import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import griffith_logic
import torch
import torch.nn as nn
import torch.nn.functional as F
from griffith_logic.cuda import cuda_available
from griffith_logic.group_sum import GroupSum
from griffith_logic.layers.lut import LutLayer
from torchvision import datasets

H = W = 28
N = H * W                   # number of gates per layer, except the final layer
K, GROUP = 10, 78           # number of classes, number of gates assigned to 1 class
TAU = 2.94
LR, BATCH = 0.01, 100
DEVICE = 'cuda'

PINS = [((0, 0), (0, 1)), ((0, 0), (1, 0)), ((0, -1), (0, 1)), ((1, -1), (-1, 1)), ((-1, -1), (1, 1))]
DEPTH = len(PINS)

GATE_MASK = [6, 9]


def pin_index(dr, dc):
    g = torch.arange(N)
    r, c = g // W + dr, g % W + dc
    inside = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    return torch.where(inside, r * W + c, torch.full_like(g, N))


def distributed_order():
    g = torch.arange(N)
    cls = (g % W + 3 * (g // W)) % K
    return torch.cat([g[cls == k][:GROUP] for k in range(K)])


class ZeroPad(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        return self.layer(torch.cat([x, x.new_zeros(x.shape[0], 1)], dim=1))


def build_model(seed, device):
    gen = torch.Generator().manual_seed(seed)
    layers = []
    for i, (a, b) in enumerate(PINS):
        conn = torch.stack([pin_index(*a), pin_index(*b)])
        if i == DEPTH - 1:
            conn = conn[:, distributed_order()]
        layers.append(LutLayer(N + 1, conn.shape[1], device=device, connections=conn.contiguous(),
                                generator=gen, gate_mask=GATE_MASK))
    model = nn.Sequential(*[ZeroPad(la) for la in layers], GroupSum(K, tau=TAU)).to(device)
    return model, layers


def load_mnist(root, device):
    out = []
    for train in (True, False):
        ds = datasets.MNIST(root, train=train, download=True)
        x = (ds.data.float() / 255 > 0.5).float().reshape(-1, N)       # binarize, row-major
        out.append((x.to(device), ds.targets.to(device)))
    return out


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    correct = sum(int((model(x[i:i + 5000]).argmax(-1) == y[i:i + 5000]).sum()) for i in range(0, len(x), 5000))
    model.train()
    return correct / len(x)


def gate_count(layers):
    out = []
    for la in layers:
        w = la.weights.detach().clone()
        w[:, GATE_MASK] = float('-inf')
        lib = torch.bincount(w.argmax(-1).cpu(), minlength=16).tolist()
        # the 4 bits of the weight column index are in the reverse order of the gate ID, so reorder
        out.append([lib[int(f'{g:04b}'[::-1], 2)] for g in range(16)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--data', default='mnist')
    ap.add_argument('--out', type=Path, default=Path('result'))
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('A CUDA GPU is required for training.')

    with contextlib.redirect_stdout(io.StringIO()):
        kernel = cuda_available()
    print(f'device: cuda ({torch.cuda.get_device_name(0)}), GPU kernel:',
            'built' if kernel else 'not built (using the Python implementation)', flush=True)

    (xtr, ytr), (xte, yte) = load_mnist(args.data, DEVICE)
    torch.manual_seed(args.seed)
    model, layers = build_model(args.seed, DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    shuffle = torch.Generator().manual_seed(args.seed)
    steps = len(xtr) // BATCH
    acc, losses, sec = [], [], 0.0
    for ep in range(1, args.epochs + 1):
        perm = torch.randperm(len(xtr), generator=shuffle).to(DEVICE)
        t0 = time.perf_counter()
        loss_sum = torch.zeros((), device=DEVICE)
        for s in range(steps):
            idx = perm[s * BATCH:(s + 1) * BATCH]
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.detach()
        torch.cuda.synchronize()
        sec += time.perf_counter() - t0
        acc.append(evaluate(model, xte, yte))
        losses.append(float(loss_sum) / steps)
        print(f'epoch {ep}/{args.epochs} loss={losses[-1]:.4f} test_acc={acc[-1]:.4f}', flush=True)

    best = max(range(len(acc)), key=acc.__getitem__)
    result = {
        'seed': args.seed, 'epochs': args.epochs, 'depth': DEPTH, 'pins_a_b': [[list(a), list(b)] for a, b in PINS],
        'gate_mask': GATE_MASK, 'tau': TAU, 'lr': LR, 'batch': BATCH,
        'n_gates': sum(la.out_dim for la in layers),
        'acc_final': acc[-1], 'acc_best': acc[best], 'best_epoch': best + 1,
        'acc_per_epoch': acc, 'loss_per_epoch': losses, 'train_seconds': round(sec, 1),
        'gate_count': gate_count(layers),
        'env': {'griffith_logic': griffith_logic.__version__, 'torch': torch.__version__, 'device': DEVICE,
                'gpu': torch.cuda.get_device_name(0)},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, args.out / f'seed{args.seed}.pt')
    (args.out / f'seed{args.seed}.json').write_text(json.dumps(result, indent=1), encoding='utf-8', newline='\n')
    print(f'acc_final={acc[-1]:.4f} -> {args.out}/seed{args.seed}.json, seed{args.seed}.pt')


if __name__ == '__main__':
    main()
