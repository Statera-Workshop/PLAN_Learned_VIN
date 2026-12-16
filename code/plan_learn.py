"""plan_learn.py - learned planners on generated maps, first-pass check (S).

    python p1/plan_learn.py --model vin       # vin | mpnet
  vin    Value Iteration Networks (Tamar et al. 2016): 16 x 16 grids, 20 % random obstacles, 8 actions; the network
         (reward map -> K = 20 value-iteration steps as convolution + max) imitates the BFS shortest-path action.
         Metric: action accuracy on new maps (chance 1/8); rollout success reported in the notes.
  mpnet  MPNet (Qureshi et al. 2019): 2D workspace 64 x 64 with random rectangles; encoder (CNN on the occupancy
         map) + planner MLP (latent, current, goal -> next waypoint) imitating A* paths (every 4th cell).
         Metric: greedy rollout success (goal reached within 40 steps, no collision) on new maps;
         chance = success of the straight segment start->goal (no planning).
Pass: loss decreased and the metric beats chance. Maps are generated with seed 777 (train) / 778 (test).
"""
import argparse
import heapq
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Run, device, loss_decreased, seed_all  # noqa: E402

ACT = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def bfs_dist(occ, goal):
    n = occ.shape[0]
    d = np.full((n, n), np.inf)
    d[goal] = 0
    q = [(0.0, goal)]
    while q:
        c, (i, j) = heapq.heappop(q)
        if c > d[i, j]:
            continue
        for di, dj in ACT:
            a, b = i + di, j + dj
            if 0 <= a < n and 0 <= b < n and not occ[a, b]:
                nc = c + (1.4142 if di and dj else 1.0)
                if nc < d[a, b]:
                    d[a, b] = nc
                    heapq.heappush(q, (nc, (a, b)))
    return d


def vin_data(n_maps, seed, size=16, per=10):
    rng = np.random.default_rng(seed)
    X, S, Y = [], [], []
    while len(X) < n_maps * per:
        occ = rng.random((size, size)) < 0.2
        free = np.argwhere(~occ)
        g = tuple(free[rng.integers(len(free))])
        d = bfs_dist(occ, g)
        ok = np.argwhere(np.isfinite(d) & (d > 0))
        if len(ok) < per:
            continue
        for s in ok[rng.choice(len(ok), per, replace=False)]:
            best = min(range(8), key=lambda k: d[s[0] + ACT[k][0], s[1] + ACT[k][1]]
                       if 0 <= s[0] + ACT[k][0] < size and 0 <= s[1] + ACT[k][1] < size else np.inf)
            gm = np.zeros((size, size), np.float32)
            gm[g] = 1
            X.append(np.stack([occ.astype(np.float32), gm]))
            S.append(s)
            Y.append(best)
    return np.array(X), np.array(S), np.array(Y)


class VIN(nn.Module):
    def __init__(self, k=20, q=10):
        super().__init__()
        self.k = k
        self.h = nn.Conv2d(2, 150, 3, padding=1)
        self.r = nn.Conv2d(150, 1, 1, bias=False)
        self.qr = nn.Conv2d(1, q, 3, padding=1, bias=False)
        self.qv = nn.Conv2d(1, q, 3, padding=1, bias=False)
        self.fc = nn.Linear(q, 8, bias=False)

    def forward(self, x, s):
        r = self.r(self.h(x))
        v = self.qr(r).max(1, keepdim=True).values
        for _ in range(self.k):
            v = (self.qr(r) + self.qv(v)).max(1, keepdim=True).values
        q = self.qr(r) + self.qv(v)
        b = torch.arange(len(s), device=x.device)
        return self.fc(q[b, :, s[:, 0], s[:, 1]])


def astar_path(occ, s, g):
    d = bfs_dist(occ, g)
    if not np.isfinite(d[s]):
        return None
    p, cur = [s], s
    while cur != g:
        cur = min(((cur[0] + a, cur[1] + b) for a, b in ACT if 0 <= cur[0] + a < occ.shape[0]
                   and 0 <= cur[1] + b < occ.shape[1] and not occ[cur[0] + a, cur[1] + b]), key=lambda c: d[c])
        p.append(cur)
    return p


def rect_map(rng, n=64, k=6):
    occ = np.zeros((n, n), bool)
    for _ in range(k):
        h, w = rng.integers(6, 18, 2)
        y, x = rng.integers(0, n - h), rng.integers(0, n - w)
        occ[y:y + h, x:x + w] = True
    return occ


def segment_free(occ, a, b):
    for t in np.linspace(0, 1, 50):
        p = np.round(np.array(a) * (1 - t) + np.array(b) * t).astype(int)
        if occ[p[0], p[1]]:
            return False
    return True


def mpnet_envs(n, seed):
    rng = np.random.default_rng(seed)
    envs = []
    while len(envs) < n:
        occ = rect_map(rng)
        free = np.argwhere(~occ)
        s, g = (tuple(free[i]) for i in rng.choice(len(free), 2, replace=False))
        if np.hypot(*(np.array(s) - g)) < 25:
            continue
        p = astar_path(occ, s, g)
        if p:
            envs.append((occ, s, g, p[::4] + [g]))
    return envs


class MPNet(nn.Module):
    def __init__(self, z=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(1, 16, 4, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(),
                                 nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 64, z))
        self.pln = nn.Sequential(nn.Linear(z + 4, 256), nn.PReLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.PReLU(),
                                 nn.Linear(128, 2))

    def forward(self, occ, cur, goal):
        return cur + self.pln(torch.cat([self.enc(occ), cur, goal], 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["vin", "mpnet"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--max-min", type=float, default=60)
    a = ap.parse_args()
    seed_all()
    dev = device()
    run = Run(f"plan_{a.model}", "PLAN", "S-train", a.max_min)
    if a.model == "vin":
        X, S, Y = (torch.from_numpy(v).to(dev) for v in vin_data(1500, 777))
        Xt, St, Yt = (torch.from_numpy(v).to(dev) for v in vin_data(300, 778))
        net = VIN().to(dev)
        opt = torch.optim.RMSprop(net.parameters(), 2e-3)
        for step in range(1, a.steps + 1):
            j = torch.randint(0, len(X), (128,), device=dev)
            loss = F.cross_entropy(net(X[j], S[j].long()), Y[j].long())
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            if run.out_of_time():
                break
        net.eval()
        with torch.no_grad():
            acc = (net(Xt, St.long()).argmax(1) == Yt).float().mean().item()
        conv = loss_decreased(run)
        ok = conv and acc > 1 / 8
        return run.finish("pass" if ok else "fail", "converged, above chance" if ok else "no convergence / chance",
                          "action accuracy", acc, 1 / 8, f"{len(X)} train / {len(Xt)} test states; steps {step}")
    tr, te = mpnet_envs(1500, 777), mpnet_envs(200, 778)
    occ = torch.tensor(np.stack([e[0] for e in tr]), dtype=torch.float32, device=dev)[:, None]
    samples = [(k, np.array(p[i]) / 64, np.array(p[i + 1]) / 64, np.array(e[2]) / 64)
               for k, e in enumerate(tr) for p in [e[3]] for i in range(len(p) - 1)]
    idx = torch.tensor([s[0] for s in samples], device=dev)
    cur, nxt, goal = (torch.tensor(np.stack([s[i] for s in samples]), dtype=torch.float32, device=dev) for i in (1, 2, 3))
    net = MPNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for step in range(1, a.steps + 1):
        j = torch.randint(0, len(samples), (256,), device=dev)
        loss = F.mse_loss(net(occ[idx[j]], cur[j], goal[j]), nxt[j]) * 1e3
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            break
    net.eval()
    succ = straight = 0
    with torch.no_grad():
        for o, s, g, _ in te:
            straight += segment_free(o, s, g)
            ot = torch.tensor(o, dtype=torch.float32, device=dev)[None, None]
            c = np.array(s, float)
            for _ in range(40):
                n_ = net(ot, torch.tensor(c / 64, dtype=torch.float32, device=dev)[None],
                         torch.tensor(np.array(g) / 64, dtype=torch.float32, device=dev)[None])[0].cpu().numpy() * 64
                n_ = np.clip(n_, 0, 63)
                if not segment_free(o, c, n_):
                    break
                c = n_
                if np.hypot(*(c - g)) < 3 and segment_free(o, c, g):
                    succ += 1
                    break
    rate, chance = succ / len(te), straight / len(te)
    conv = loss_decreased(run)
    ok = conv and rate > chance
    run.finish("pass" if ok else "fail", "converged, beats the straight segment" if ok else
               "no convergence / not above the straight segment", "rollout success", rate, chance,
               f"{len(tr)} train / {len(te)} test maps; greedy rollout, no replanning; steps {step}")


if __name__ == "__main__":
    main()
