"""Exact minimum-spanning-tree total weight, tuned for CPU time.

Input file: first line ``n m``, then m lines ``u v w`` (0-based endpoints,
weights 0 .. 2**62-1). Output: the exact MST total, or -1 if disconnected.

Design (chosen by local benchmarks against packed-int Kruskal, tuple
Kruskal, Prim-with-heap and Boruvka shapes):
- The header is parsed by locating the first space/newline, so trivial
  cases (n == 1, or m < n-1 which cannot connect) answer without
  tokenising the whole file.
- Dense tiny graphs (n < 240, many parallel edges): keep only the
  cheapest edge per vertex pair in a dict, then run Kruskal on the
  packed survivors. Sorting 100k edges to use at most ~28k pairs is
  wasted work; the dict pass is cheaper there.
- Everything else: tokenise once with bytes.split + map(int), slice the
  flat int list into u/v/w columns (all C loops), and sort edge indices
  by weight via sorted(range(m), key=ws.__getitem__). That avoids both
  a Python-level packing loop and tuple comparisons during the sort.
- Union-find is inlined in the Kruskal loop (path halving, union by
  size) and stops as soon as n-1 edges are taken. Self-loops are
  skipped before either find.
- Very edge-heavy graphs (m >= 64*(n-1)): the MST almost always lies
  inside the 8*(n-1) cheapest edges, so heapq.nsmallest extracts just
  those instead of sorting every edge. If they fail to connect the
  graph (adversarial clustering), it falls back to the full sort on
  the already-parsed columns, so the answer stays exact either way.
"""

import heapq
import os


def _kruskal_columns(order, us, vs, ws, n, need):
    parent = list(range(n))
    size = [1] * n
    total = 0
    taken = 0
    for i in order:
        ru = us[i]
        rv = vs[i]
        if ru == rv:
            continue
        pr = parent[ru]
        if pr != ru:
            while parent[pr] != pr:
                parent[ru] = parent[pr]
                ru = pr
                pr = parent[ru]
            ru = pr
        pr = parent[rv]
        if pr != rv:
            while parent[pr] != pr:
                parent[rv] = parent[pr]
                rv = pr
                pr = parent[rv]
            rv = pr
        if ru != rv:
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]
            total += ws[i]
            taken += 1
            if taken == need:
                break
    return total, taken


def solve(data):
    sp = data.index(b" ")
    nl = data.index(b"\n", sp)
    n = int(data[:sp])
    if n == 1:
        return 0
    m = int(data[sp + 1:nl])
    need = n - 1
    if m < need:
        return -1

    if n < 240 and m > n * n:
        it = map(int, data.split())
        next(it)
        next(it)
        best = {}
        get = best.get
        for u, v, w in zip(it, it, it):
            if u == v:
                continue
            if u > v:
                u, v = v, u
            k = (u << 16) | v
            old = get(k)
            if old is None or w < old:
                best[k] = w
        edges = [(w << 32) | k for k, w in best.items()]
        edges.sort()
        parent = list(range(n))
        size = [1] * n
        total = 0
        taken = 0
        for key in edges:
            ru = (key >> 16) & 65535
            rv = key & 65535
            while parent[ru] != ru:
                parent[ru] = parent[parent[ru]]
                ru = parent[ru]
            while parent[rv] != rv:
                parent[rv] = parent[parent[rv]]
                rv = parent[rv]
            if ru != rv:
                if size[ru] < size[rv]:
                    ru, rv = rv, ru
                parent[rv] = ru
                size[ru] += size[rv]
                total += key >> 32
                taken += 1
                if taken == need:
                    return total
        return -1

    ints = list(map(int, data.split()))
    us = ints[2::3]
    vs = ints[3::3]
    ws = ints[4::3]
    if m >= need * 64:
        cheapest = heapq.nsmallest(need * 8, range(len(ws)),
                                    key=ws.__getitem__)
        total, taken = _kruskal_columns(cheapest, us, vs, ws, n, need)
        if taken == need:
            return total
    order = sorted(range(len(ws)), key=ws.__getitem__)
    total, taken = _kruskal_columns(order, us, vs, ws, n, need)
    return total if taken == need else -1


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for entry in os.listdir(in_dir):
        if entry.endswith(".in"):
            name = entry
            break
    if name is None:
        name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    answer = solve(data)
    os.makedirs(out_dir, exist_ok=True)
    stem = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(out_dir, stem + ".out"), "w") as fh:
        fh.write(str(answer) + "\n")


if __name__ == "__main__":
    main()
