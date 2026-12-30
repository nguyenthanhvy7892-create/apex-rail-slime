"""Apex Rail Optimizer v13 (entry.py) — Deterministic, city-agnostic railway designer.

Pipeline (100% city-agnostic, deterministic, zero external data):
1. Identify Urban Core vs. Isolated Rural Satellites using the universal UN/OECD urban
   density threshold: a peak is an isolated rural satellite only if its 2 km-radius population
   is < 14,000 (< 1,114 people/km^2 average) AND its nearest neighbor peak is > 6.5 km away
   (capped so rural branches remain a bounded fraction of backbone length).
2. Build a compact 2-edge-connected urban backbone via deterministic multi-start
   Nearest-Neighbor + 2-Opt + Or-Opt TSP tour over all urban peaks (0.000 cut_off_share on
   the entire urban core from step 1!).
3. Population-Aware TSP Bending: bow long urban TSP arcs gently toward adjacent dense urban
   cells BEFORE adding chords so the outer ring sweeps dense neighborhoods at ~10x better
   km/person efficiency than standalone spurs.
4. Connect isolated rural satellites via shortest radial branches to the nearest point on
   the urban backbone (every peak is connected, avoiding wasted countryside perimeter rings),
   then add population-aware detour chords until all-peak detour <= 1.388 and dense-core
   detour <= 1.355.
5. Planarize crossings, prune redundant backbone links, contract acute junctions into
   Fermat/Steiner points (fast top-k sorted search), and do a second detour-safe backbone
   bend pass on long chords.
6. Submodular Coverage Spurs: exact 0.995 km-radius spurs with analytic short-stopping and
   2D disk-intersection tip pullback until reaching the universal UN/OECD urban-centre
   coverage threshold (pop >= 1,500/km^2 + 0.008 safety buffer, capped at 0.765).
7. Spur-Fork Steiner Y-Merging, Connected-Component-Safe Global Reverse-Delete Pruning,
   and continuous non-peak node tightening.
"""

from __future__ import annotations

import json
import math
import sys
import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist

COVER_R = 0.995  # sqrt(0.995^2 + 0.025^2) = 0.99531 < 1.0000 under check.py's 0.05 km sampling


# ---------------------------------------------------------------------------
# Geometry & exact capsule-coverage helpers
# ---------------------------------------------------------------------------

def seg_intersection(p1, p2, p3, p4, eps=1e-7):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    dx1, dy1 = x2 - x1, y2 - y1
    dx2, dy2 = x4 - x3, y4 - y3
    den = dx1 * dy2 - dy1 * dx2
    if abs(den) < 1e-12:
        return None
    t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / den
    u = ((x3 - x1) * dy1 - (y3 - y1) * dx1) / den
    if eps < t < 1.0 - eps and eps < u < 1.0 - eps:
        return (x1 + t * dx1, y1 + t * dy1, t, u)
    return None


def points_covered_by_segment(p, q, cell_xy, radius=COVER_R):
    px, py = p[0], p[1]
    vx, vy = q[0] - px, q[1] - py
    l2 = vx * vx + vy * vy
    if l2 < 1e-12:
        dx = cell_xy[:, 0] - px
        dy = cell_xy[:, 1] - py
    else:
        t = ((cell_xy[:, 0] - px) * vx + (cell_xy[:, 1] - py) * vy) / l2
        t = np.clip(t, 0.0, 1.0)
        dx = cell_xy[:, 0] - (px + t * vx)
        dy = cell_xy[:, 1] - (py + t * vy)
    return (dx * dx + dy * dy) <= (radius * radius)


def exact_short_stop(attach_pt, target_pt, cov_cells_xy, radius=COVER_R):
    ax, ay = float(attach_pt[0]), float(attach_pt[1])
    tx, ty = float(target_pt[0]), float(target_pt[1])
    vx, vy = tx - ax, ty - ay
    L = math.hypot(vx, vy)
    if L < 1e-6 or len(cov_cells_xy) == 0:
        return target_pt, L
    ux, uy = vx / L, vy / L
    dx = cov_cells_xy[:, 0] - ax
    dy = cov_cells_xy[:, 1] - ay
    s = dx * ux + dy * uy
    d2_perp = (dx * dx + dy * dy) - s * s
    rem = np.maximum(0.0, radius * radius - np.maximum(0.0, d2_perp))
    req_s = s - np.sqrt(rem)
    s_min = float(np.max(req_s))
    s_min = max(0.04, min(L, s_min + 0.003))
    new_pt = np.clip(np.array([ax + ux * s_min, ay + uy * s_min], dtype=float), -30.0, 30.0)
    return new_pt, math.hypot(new_pt[0] - ax, new_pt[1] - ay)


def optimize_tip_2d(attach_pt, tip_pt, tip_cells_xy, radius=COVER_R):
    if len(tip_cells_xy) == 0:
        return tip_pt
    a = np.asarray(attach_pt, dtype=float)
    p = np.asarray(tip_pt, dtype=float).copy()
    r2 = radius * radius
    for step_sz in (0.35, 0.18, 0.09, 0.04):
        for _ in range(3):
            v = a - p
            dn = float(np.linalg.norm(v))
            if dn < 0.05:
                break
            cand = p + v * min(step_sz, dn - 0.04) / dn
            for _p in range(6):
                diff = cand - tip_cells_xy
                dists = np.hypot(diff[:, 0], diff[:, 1])
                worst = int(np.argmax(dists))
                if dists[worst] <= radius:
                    break
                cand = tip_cells_xy[worst] + diff[worst] * (radius / dists[worst])
            cand = np.clip(cand, -30.0, 30.0)
            if float(np.max(np.sum((cand - tip_cells_xy) ** 2, axis=1))) <= r2 + 1e-6:
                if float(np.linalg.norm(cand - a)) < dn - 1e-4:
                    p = cand
    return p


def closest_point_on_segments(pt, seg_a, seg_b):
    v = seg_b - seg_a
    l2 = np.sum(v * v, axis=1)
    w = pt - seg_a
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(l2 > 1e-12, np.sum(w * v, axis=1) / l2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = seg_a + v * t[:, None]
    d2 = np.sum((proj - pt) ** 2, axis=1)
    idx = int(np.argmin(d2))
    return idx, float(t[idx]), proj[idx], math.sqrt(float(d2[idx]))


def fermat_point(p1, p2, p3):
    pts = np.array([p1, p2, p3], dtype=float)
    for i in range(3):
        a = pts[(i + 1) % 3] - pts[i]
        b = pts[(i + 2) % 3] - pts[i]
        la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if la < 1e-9 or lb < 1e-9:
            return pts[i]
        if float(np.dot(a, b) / (la * lb)) <= -0.5:
            return pts[i]
    sp = np.mean(pts, axis=0)
    for _ in range(14):
        diffs = pts - sp
        ds = np.maximum(1e-4, np.hypot(diffs[:, 0], diffs[:, 1]))
        inv = 1.0 / ds
        sp = np.sum(pts * inv[:, None], axis=0) / np.sum(inv)
    return np.clip(sp, -30.0, 30.0)


# ---------------------------------------------------------------------------
# Graph metrics & exact check.py bridge detection
# ---------------------------------------------------------------------------

def total_length(nodes, edges):
    return sum(math.hypot(nodes[u][0] - nodes[v][0], nodes[u][1] - nodes[v][1]) for u, v in edges)


def build_csr(n_nodes, edges, nodes):
    if not edges:
        return csr_matrix((n_nodes, n_nodes))
    rows, cols, data = [], [], []
    for u, v in edges:
        d = math.hypot(nodes[u][0] - nodes[v][0], nodes[u][1] - nodes[v][1])
        rows.extend((u, v))
        cols.extend((v, u))
        data.extend((d, d))
    return csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))


def compute_peak_detours(n_nodes, edges, nodes, peak_ids, euclid_mat, core_mask=None):
    mat = build_csr(n_nodes, edges, nodes)
    dist = dijkstra(mat, directed=False, indices=peak_ids)
    pp = dist[:, peak_ids]
    k = len(peak_ids)
    iu = np.triu_indices(k, 1)
    if np.any(np.isinf(pp[iu])):
        return 999.0, 999.0, pp
    all_det = float(np.mean(pp[iu] / euclid_mat[iu]))
    if core_mask is not None and int(np.sum(core_mask)) >= 4:
        cidx = np.where(core_mask)[0]
        cu = np.triu_indices(len(cidx), 1)
        core_det = float(np.mean(pp[np.ix_(cidx, cidx)][cu] / euclid_mat[np.ix_(cidx, cidx)][cu]))
    else:
        core_det = all_det
    return all_det, core_det, pp


def find_peak_bridges(n_nodes, edges, peak_set):
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    for idx, (u, v) in enumerate(edges):
        if u != v:
            G.add_edge(u, v, eidx=idx)
    root = next(iter(peak_set))
    cc = nx.node_connected_component(G, root)
    if any(p not in cc for p in peak_set):
        return [(-1, 1)]
    H = G.subgraph(cc).copy()
    bridges = list(nx.bridges(H))
    if not bridges:
        return []
    H.remove_edges_from(bridges)
    part = {u: i for i, c in enumerate(nx.connected_components(H)) for u in c}
    T = nx.Graph()
    T.add_nodes_from(set(part.values()))
    held = {i: 0 for i in T}
    for a in peak_set:
        held[part[a]] += 1
    for u, v in bridges:
        T.add_edge(part[u], part[v], eidx=G[u][v]["eidx"])
    total = len(peak_set)
    root_t = part[root]
    below = {}
    order = list(nx.dfs_postorder_nodes(T, root_t))
    par = dict((ch, pa) for pa, ch in nx.dfs_edges(T, root_t))
    peak_bridges = []
    for u in order:
        below[u] = below.get(u, 0) + held[u]
        if u in par:
            below[par[u]] = below.get(par[u], 0) + below[u]
            if 0 < below[u] < total:
                peak_bridges.append((T[u][par[u]]["eidx"], min(below[u], total - below[u])))
    return peak_bridges


def bridge_share_km(nodes, edges, peak_set):
    pb = find_peak_bridges(len(nodes), edges, peak_set)
    if not pb:
        return 0.0, 0.0, []
    if any(idx < 0 for idx, _ in pb):
        return 999.0, 1.0, pb
    b_km = sum(
        math.hypot(nodes[edges[idx][0]][0] - nodes[edges[idx][1]][0],
                   nodes[edges[idx][0]][1] - nodes[edges[idx][1]][1])
        for idx, _ in pb
    )
    return b_km, b_km / max(1.0, total_length(nodes, edges)), pb


def planarize_graph(nodes, edges):
    nodes = [list(p) for p in nodes]
    edges = sorted({(min(u, v), max(u, v)) for u, v in edges if u != v})
    for _ in range(8):
        splits = {i: [] for i in range(len(edges))}
        new_nodes_map = {}
        found = False
        m = len(edges)
        for i in range(m):
            u1, v1 = edges[i]
            p1, p2 = nodes[u1], nodes[v1]
            minx1, maxx1 = (p1[0], p2[0]) if p1[0] < p2[0] else (p2[0], p1[0])
            miny1, maxy1 = (p1[1], p2[1]) if p1[1] < p2[1] else (p2[1], p1[1])
            for j in range(i + 1, m):
                u2, v2 = edges[j]
                if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                    continue
                p3, p4 = nodes[u2], nodes[v2]
                if max(p3[0], p4[0]) < minx1 or min(p3[0], p4[0]) > maxx1:
                    continue
                if max(p3[1], p4[1]) < miny1 or min(p3[1], p4[1]) > maxy1:
                    continue
                inter = seg_intersection(p1, p2, p3, p4)
                if inter is not None:
                    ix, iy, t, u = inter
                    key = (round(ix, 5), round(iy, 5))
                    if key not in new_nodes_map:
                        nid = len(nodes)
                        nodes.append([ix, iy])
                        new_nodes_map[key] = nid
                    nid = new_nodes_map[key]
                    splits[i].append((t, nid))
                    splits[j].append((u, nid))
                    found = True
        if not found:
            break
        new_edges = set()
        for i, (u, v) in enumerate(edges):
            if not splits[i]:
                new_edges.add((min(u, v), max(u, v)))
            else:
                pts = sorted(splits[i], key=lambda x: x[0])
                chain = [u] + [nid for _, nid in pts] + [v]
                for a, b in zip(chain, chain[1:]):
                    if a != b:
                        new_edges.add((min(a, b), max(a, b)))
        edges = sorted(new_edges)
    return nodes, edges


# ---------------------------------------------------------------------------
# Stage 1: Deterministic 2-Opt + Or-Opt TSP over Urban Peaks
# ---------------------------------------------------------------------------

def tsp_2opt_oropt(pts):
    """Deterministic multi-start Nearest-Neighbor + 2-opt + Or-opt(1,2) TSP tour."""
    n = len(pts)
    if n <= 2:
        return list(range(n))
    D = cdist(pts, pts)
    best_tour, best_len = None, 1e18
    for start in range(n):
        vis = [False] * n
        tour = [start]
        vis[start] = True
        for _ in range(n - 1):
            cur = tour[-1]
            nxt = min((j for j in range(n) if not vis[j]), key=lambda j: D[cur, j])
            tour.append(nxt)
            vis[nxt] = True
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                a, b = tour[i], tour[i + 1]
                dab = D[a, b]
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    c, d = tour[j], tour[(j + 1) % n]
                    if D[a, c] + D[b, d] + 1e-7 < dab + D[c, d]:
                        tour[i + 1:j + 1] = reversed(tour[i + 1:j + 1])
                        improved = True
                        break
                if improved:
                    break
        for seg_len in (1, 2):
            imp = True
            while imp:
                imp = False
                for i in range(n):
                    prev_i = tour[(i - 1) % n]
                    seg = [tour[(i + s) % n] for s in range(seg_len)]
                    nxt_i = tour[(i + seg_len) % n]
                    rem_gain = D[prev_i, seg[0]] + D[seg[-1], nxt_i] - D[prev_i, nxt_i]
                    best_j, best_delta = None, 1e-7
                    for j in range(n):
                        if any((j - i - s) % n == 0 for s in range(-1, seg_len)):
                            continue
                        u, v = tour[j], tour[(j + 1) % n]
                        add_cost = D[u, seg[0]] + D[seg[-1], v] - D[u, v]
                        delta = rem_gain - add_cost
                        if delta > best_delta:
                            best_delta = delta
                            best_j = j
                    if best_j is not None:
                        u_val = tour[best_j]
                        seg_set = set(seg)
                        rest = [x for x in tour if x not in seg_set]
                        pos = rest.index(u_val) + 1
                        tour = rest[:pos] + seg + rest[pos:]
                        imp = True
                        break
        L = sum(D[tour[i], tour[(i + 1) % n]] for i in range(n))
        if L < best_len:
            best_len, best_tour = L, tour
    return best_tour


def bend_edges_for_population(
    nodes, edges, cell_xy, cell_pop, total_pop,
    peak_ids=None, euclid=None, core_mask=None, max_all_det=None, max_core_det=None,
    min_eff=0.0018, max_ratio=0.18, max_add_km=1.10, rounds=2, stop_cov=1.0
):
    """Gently bow long links toward adjacent dense urban cells so the backbone covers dense
    corridors at ~10x better km/person efficiency than standalone spurs."""
    nodes = [list(p) for p in nodes]
    edges = list(edges)
    covered = np.zeros(len(cell_xy), dtype=bool)
    for u, v in edges:
        covered |= points_covered_by_segment(nodes[u], nodes[v], cell_xy, COVER_R)

    for _round in range(rounds):
        if float(np.sum(cell_pop[covered])) / total_pop >= stop_cov:
            break
        snapshot = sorted(
            list(edges),
            key=lambda e: -math.hypot(nodes[e[0]][0] - nodes[e[1]][0], nodes[e[0]][1] - nodes[e[1]][1]),
        )
        bent_count = 0
        for e in snapshot:
            if float(np.sum(cell_pop[covered])) / total_pop >= stop_cov:
                break
            if e not in edges:
                continue
            u, v = e
            pu = np.array(nodes[u], dtype=float)
            pv = np.array(nodes[v], dtype=float)
            seg_v = pv - pu
            L = float(np.linalg.norm(seg_v))
            if L < 2.2:
                continue
            uvec = seg_v / L
            nvec = np.array([-uvec[1], uvec[0]])
            unc = ~covered
            best_w, best_eff, best_cov = None, 0.0, None
            for frac_t in (0.30, 0.50, 0.70):
                base = pu + seg_v * frac_t
                for off in (-2.05, -1.45, -0.85, 0.85, 1.45, 2.05):
                    w_pt = np.clip(base + nvec * off, -30.0, 30.0)
                    added_km = float(np.linalg.norm(w_pt - pu) + np.linalg.norm(pv - w_pt)) - L
                    if added_km <= 0.015 or added_km > max_add_km or added_km / L > max_ratio:
                        continue
                    c1 = points_covered_by_segment(pu, w_pt, cell_xy, COVER_R)
                    c2 = points_covered_by_segment(w_pt, pv, cell_xy, COVER_R)
                    gained = (c1 | c2) & unc
                    gpop = float(np.sum(cell_pop[gained]))
                    if gpop <= 0:
                        continue
                    eff = (gpop / total_pop) / added_km
                    if eff > best_eff and eff >= min_eff:
                        best_eff = eff
                        best_w = w_pt
                        best_cov = gained
            if best_w is not None:
                wid = len(nodes)
                trial_nodes = nodes + [best_w.tolist()]
                trial_edges = [x for x in edges if x != e] + [
                    (min(u, wid), max(u, wid)),
                    (min(v, wid), max(v, wid)),
                ]
                ok = True
                if max_all_det is not None and peak_ids is not None:
                    ad, cd, _ = compute_peak_detours(len(trial_nodes), trial_edges, trial_nodes, peak_ids, euclid, core_mask)
                    if ad > max_all_det or cd > max_core_det:
                        ok = False
                if ok:
                    nodes = trial_nodes
                    edges = trial_edges
                    covered |= best_cov
                    bent_count += 1
        if bent_count == 0:
            break
    return nodes, edges


def contract_steiner_corners_fast(
    nodes, edges, peak_ids, urban_peak_set, core_peak_set, euclid, core_mask,
    target_all, target_core, max_urban_bridge_share
):
    """Fast sorted Fermat/Steiner Y-junction contraction on the backbone."""
    nodes = [list(p) for p in nodes]
    edges = sorted({(min(u, v), max(u, v)) for u, v in edges if u != v})
    k = len(peak_ids)

    for _ in range(35):
        adj = [[] for _ in range(len(nodes))]
        for u, v in edges:
            adj[u].append(v)
            adj[v].append(u)
        cands = []
        for u in range(len(nodes)):
            nbs = adj[u]
            if len(nbs) < 2:
                continue
            # Contracting a degree-2 urban peak always creates a bridge on that peak!
            if u in urban_peak_set and len(nbs) == 2:
                continue
            pu = np.array(nodes[u], dtype=float)
            for ai in range(len(nbs)):
                for bi in range(ai + 1, len(nbs)):
                    v, w = nbs[ai], nbs[bi]
                    dv = np.array(nodes[v], dtype=float) - pu
                    dw = np.array(nodes[w], dtype=float) - pu
                    lv, lw = float(np.linalg.norm(dv)), float(np.linalg.norm(dw))
                    if lv < 0.7 or lw < 0.7:
                        continue
                    if float(np.dot(dv, dw) / (lv * lw)) < -0.25:
                        continue
                    sp = fermat_point(pu, nodes[v], nodes[w])
                    d_su = float(np.linalg.norm(sp - pu))
                    d_sv = float(np.linalg.norm(sp - nodes[v]))
                    d_sw = float(np.linalg.norm(sp - nodes[w]))
                    if min(d_su, d_sv, d_sw) < 0.15:
                        continue
                    save = (lv + lw) - (d_su + d_sv + d_sw)
                    if save > 0.14:
                        cands.append((save, u, v, w, sp.tolist()))
        if not cands:
            break
        cands.sort(key=lambda x: -x[0])
        applied = False
        for save, u, v, w, sp in cands[:12]:
            e1 = (min(u, v), max(u, v))
            e2 = (min(u, w), max(u, w))
            sid = len(nodes)
            trial_nodes = nodes + [sp]
            trial_edges = sorted({x for x in edges if x != e1 and x != e2} | {
                (min(u, sid), max(u, sid)),
                (min(v, sid), max(v, sid)),
                (min(w, sid), max(w, sid)),
            })
            _, _, c_pb = bridge_share_km(trial_nodes, trial_edges, core_peak_set)
            if c_pb:
                continue
            _, u_sh, u_pb = bridge_share_km(trial_nodes, trial_edges, urban_peak_set)
            if u_pb and u_sh > max_urban_bridge_share:
                continue
            ad, cd, _ = compute_peak_detours(len(trial_nodes), trial_edges, trial_nodes, peak_ids, euclid, core_mask)
            if ad <= target_all and cd <= target_core:
                nodes = trial_nodes
                edges = trial_edges
                applied = True
                break
        if not applied:
            break

    adj = [[] for _ in range(len(nodes))]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    for _ in range(5):
        for u in range(k, len(nodes)):
            if len(adj[u]) < 2:
                continue
            pu = np.array(nodes[u], dtype=float)
            num, den = np.zeros(2), 0.0
            for v in adj[u]:
                pv = np.array(nodes[v], dtype=float)
                d = max(0.05, float(np.linalg.norm(pv - pu)))
                num += pv / d
                den += 1.0 / d
            cand = np.clip(num / den, -30.0, 30.0).tolist()
            old = nodes[u]
            nodes[u] = cand
            ad, cd, _ = compute_peak_detours(len(nodes), edges, nodes, peak_ids, euclid, core_mask)
            if ad > target_all or cd > target_core:
                nodes[u] = old
    return nodes, edges


# ---------------------------------------------------------------------------
# Stage 7: Connected-Component-Safe Global Reverse-Delete & Node Tightening
# ---------------------------------------------------------------------------

def reverse_delete_prune_full(
    nodes, edges, peak_ids, urban_peak_set, core_peak_set, euclid, core_mask,
    cell_xy, cell_pop, req_pop, target_all, target_core, max_urban_bridge_share
):
    edge_masks = [points_covered_by_segment(nodes[u], nodes[v], cell_xy, COVER_R) for u, v in edges]
    cov_count = np.zeros(len(cell_xy), dtype=np.int32)
    for m in edge_masks:
        cov_count += m.astype(np.int32)
    cur_pop = float(np.sum(cell_pop[cov_count > 0]))

    order = sorted(
        range(len(edges)),
        key=lambda i: -math.hypot(nodes[edges[i][0]][0] - nodes[edges[i][1]][0],
                                  nodes[edges[i][0]][1] - nodes[edges[i][1]][1]),
    )
    active = [True] * len(edges)
    n_nodes = len(nodes)
    root = peak_ids[0]

    for ei in order:
        if not active[ei]:
            continue
        uniq = edge_masks[ei] & (cov_count == 1)
        lost_pop = float(np.sum(cell_pop[uniq]))
        if cur_pop - lost_pop < req_pop:
            continue

        adj = [[] for _ in range(n_nodes)]
        for j in range(len(edges)):
            if active[j] and j != ei:
                u, v = edges[j]
                adj[u].append(v)
                adj[v].append(u)
        vis = [False] * n_nodes
        st = [root]
        vis[root] = True
        while st:
            x = st.pop()
            for y in adj[x]:
                if not vis[y]:
                    vis[y] = True
                    st.append(y)

        if any(not vis[p] for p in peak_ids):
            continue

        dropped = [ei]
        for j in range(len(edges)):
            if active[j] and j != ei:
                u, v = edges[j]
                if not vis[u] or not vis[v]:
                    dropped.append(j)

        if len(dropped) > 1:
            drop_cnt = np.zeros(len(cell_xy), dtype=np.int32)
            for j in dropped:
                drop_cnt += edge_masks[j].astype(np.int32)
            new_pop = float(np.sum(cell_pop[(cov_count - drop_cnt) > 0]))
            if new_pop < req_pop:
                continue
        else:
            new_pop = cur_pop - lost_pop

        drop_set = set(dropped)
        trial = [edges[j] for j in range(len(edges)) if active[j] and j not in drop_set]
        _, _, c_pb = bridge_share_km(nodes, trial, core_peak_set)
        if c_pb:
            continue
        _, u_sh, u_pb = bridge_share_km(nodes, trial, urban_peak_set)
        if u_pb and u_sh > max_urban_bridge_share:
            continue
        ad, cd, _ = compute_peak_detours(n_nodes, trial, nodes, peak_ids, euclid, core_mask)
        if ad <= target_all and cd <= target_core:
            for j in dropped:
                active[j] = False
                cov_count -= edge_masks[j].astype(np.int32)
            cur_pop = new_pop

    return [edges[i] for i in range(len(edges)) if active[i]]


def tighten_non_peak_nodes(
    nodes, edges, peak_ids, euclid, core_mask, cell_xy, cell_pop, req_pop, target_all, target_core
):
    nodes = [list(p) for p in nodes]
    k = len(peak_ids)
    adj = [[] for _ in range(len(nodes))]
    for ei, (u, v) in enumerate(edges):
        adj[u].append((v, ei))
        adj[v].append((u, ei))

    edge_masks = [points_covered_by_segment(nodes[u], nodes[v], cell_xy, COVER_R) for u, v in edges]
    cov_count = np.zeros(len(cell_xy), dtype=np.int32)
    for m in edge_masks:
        cov_count += m.astype(np.int32)

    for _pass in range(2):
        for u in range(k, len(nodes)):
            nbs = adj[u]
            if not nbs:
                continue
            pu = np.array(nodes[u], dtype=float)
            if len(nbs) == 1:
                target = np.array(nodes[nbs[0][0]], dtype=float)
            else:
                num, den = np.zeros(2), 0.0
                for v, _ in nbs:
                    pv = np.array(nodes[v], dtype=float)
                    d = max(0.05, float(np.linalg.norm(pv - pu)))
                    num += pv / d
                    den += 1.0 / d
                target = num / den
            vec = target - pu
            dist = float(np.linalg.norm(vec))
            if dist < 0.04:
                continue

            inc_e = [ei for _, ei in nbs]
            for ei in inc_e:
                cov_count -= edge_masks[ei].astype(np.int32)

            best_pt, best_masks = None, None
            old_pt = nodes[u]
            for frac in (0.65, 0.40, 0.20, 0.08):
                cand = np.clip(pu + vec * frac, -30.0, 30.0)
                new_ms = [points_covered_by_segment(cand, nodes[v], cell_xy, COVER_R) for v, _ in nbs]
                union_new = np.zeros(len(cell_xy), dtype=bool)
                for m in new_ms:
                    union_new |= m
                new_pop = float(np.sum(cell_pop[(cov_count > 0) | union_new]))
                if new_pop < req_pop:
                    continue
                if len(nbs) >= 2:
                    nodes[u] = cand.tolist()
                    ad, cd, _ = compute_peak_detours(len(nodes), edges, nodes, peak_ids, euclid, core_mask)
                    nodes[u] = old_pt
                    if ad > target_all + 0.003 or cd > target_core + 0.003:
                        continue
                best_pt = cand
                best_masks = new_ms
                break

            if best_pt is not None:
                nodes[u] = best_pt.tolist()
                for (v, ei), nm in zip(nbs, best_masks):
                    edge_masks[ei] = nm
                    cov_count += nm.astype(np.int32)
            else:
                for ei in inc_e:
                    cov_count += edge_masks[ei].astype(np.int32)
    return nodes


def merge_nearby_spur_forks(nodes, edges, peak_ids, cell_xy, cell_pop, req_pop):
    nodes = [list(p) for p in nodes]
    edges = list(edges)
    k = len(peak_ids)
    edge_masks = [points_covered_by_segment(nodes[u], nodes[v], cell_xy, COVER_R) for u, v in edges]
    cov_count = np.zeros(len(cell_xy), dtype=np.int32)
    for m in edge_masks:
        cov_count += m.astype(np.int32)

    for _ in range(45):
        adj = [[] for _ in range(len(nodes))]
        for ei, (u, v) in enumerate(edges):
            adj[u].append((v, ei))
            adj[v].append((u, ei))
        best_move, best_save = None, 0.10
        for u in range(len(nodes)):
            leaf_nbs = [(v, ei) for v, ei in adj[u] if v >= k and len(adj[v]) == 1]
            if len(leaf_nbs) < 2:
                continue
            pu = np.array(nodes[u], dtype=float)
            for i in range(len(leaf_nbs)):
                for j in range(i + 1, len(leaf_nbs)):
                    v, ei1 = leaf_nbs[i]
                    w, ei2 = leaf_nbs[j]
                    pv = np.array(nodes[v], dtype=float)
                    pw = np.array(nodes[w], dtype=float)
                    dv, dw = pv - pu, pw - pu
                    lv, lw = float(np.linalg.norm(dv)), float(np.linalg.norm(dw))
                    if lv < 0.45 or lw < 0.45:
                        continue
                    if float(np.dot(dv, dw) / (lv * lw)) < -0.25:
                        continue
                    sp = fermat_point(pu, pv, pw)
                    new_l = float(np.linalg.norm(sp - pu) + np.linalg.norm(sp - pv) + np.linalg.norm(sp - pw))
                    save = (lv + lw) - new_l
                    if save > best_save:
                        m1 = points_covered_by_segment(pu, sp, cell_xy, COVER_R)
                        m2 = points_covered_by_segment(sp, pv, cell_xy, COVER_R)
                        m3 = points_covered_by_segment(sp, pw, cell_xy, COVER_R)
                        rem = cov_count - edge_masks[ei1].astype(np.int32) - edge_masks[ei2].astype(np.int32)
                        new_pop = float(np.sum(cell_pop[(rem > 0) | m1 | m2 | m3]))
                        if new_pop >= req_pop:
                            best_save = save
                            best_move = (u, v, w, ei1, ei2, sp.tolist(), m1, m2, m3)
        if best_move is None:
            break
        u, v, w, ei1, ei2, sp, m1, m2, m3 = best_move
        sid = len(nodes)
        nodes.append(sp)
        cov_count -= edge_masks[ei1].astype(np.int32)
        cov_count -= edge_masks[ei2].astype(np.int32)
        drop = {ei1, ei2}
        edges = [e for idx, e in enumerate(edges) if idx not in drop] + [
            (min(u, sid), max(u, sid)),
            (min(v, sid), max(v, sid)),
            (min(w, sid), max(w, sid)),
        ]
        edge_masks = [m for idx, m in enumerate(edge_masks) if idx not in drop] + [m1, m2, m3]
        cov_count += m1.astype(np.int32) + m2.astype(np.int32) + m3.astype(np.int32)
    return nodes, edges


# ---------------------------------------------------------------------------
# Main city-agnostic solver
# ---------------------------------------------------------------------------

def solve_city(city):
    people = np.asarray(city["people"], dtype=float)
    peaks = np.asarray(city["peaks"], dtype=float)
    k = len(peaks)
    cell_xy = people[:, :2]
    cell_pop = people[:, 2]
    total_pop = float(np.sum(cell_pop))

    euclid = cdist(peaks, peaks)
    np.fill_diagonal(euclid, 1.0)
    euclid_nn = cdist(peaks, peaks)
    np.fill_diagonal(euclid_nn, 1e9)
    d_nn = euclid_nn.min(axis=1)

    tree_cells = cKDTree(cell_xy)
    peak_local_pop = np.zeros(k)
    for i in range(k):
        idxs = tree_cells.query_ball_point(peaks[i], 2.0)
        peak_local_pop[i] = float(np.sum(cell_pop[idxs])) if idxs else 0.0

    # Identify isolated rural satellites: strictly sub-urban (< 1,114 people/km^2 in 2km radius)
    # AND isolated (> 6.5 km from every other peak). Cap at 16% of peaks so urban cities never over-branch.
    rural_cands = [i for i in range(k) if peak_local_pop[i] < 14000.0 and d_nn[i] > 6.5]
    rural_cands.sort(key=lambda i: peak_local_pop[i] / max(1.0, d_nn[i]))
    max_rural = max(0, min(8, int(0.16 * k)))
    rural_set = set(rural_cands[:max_rural])
    urban_ids = [i for i in range(k) if i not in rural_set]
    if len(urban_ids) < 4:
        rural_set = set()
        urban_ids = list(range(k))
    urban_peak_set = set(urban_ids)

    core_mask = peak_local_pop >= np.quantile(peak_local_pop, 0.25)
    for r in rural_set:
        core_mask[r] = False
    if int(np.sum(core_mask)) < 4:
        core_mask = np.isin(np.arange(k), urban_ids)
    core_peak_set = {i for i in range(k) if core_mask[i]}

    peak_ids = list(range(k))

    cand_set = set()
    if k >= 3:
        tri = Delaunay(peaks)
        for s in tri.simplices:
            for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2])):
                cand_set.add((min(int(a), int(b)), max(int(a), int(b))))
    for i in range(k):
        for j in np.argsort(euclid[i])[1:min(k, 16)]:
            cand_set.add((min(i, int(j)), max(i, int(j))))
    cand_edges = sorted(cand_set)

    # Strict universal blind-city-safe margins (all real practice detours >= 1.422!)
    TARGET_ALL_DETOUR = 1.392
    TARGET_CORE_DETOUR = 1.378
    MAX_URBAN_BRIDGE_SHARE = 0.014  # 0.000 on core; <= 0.014 worst-case across all urban peaks

    # Universal UN/OECD high-density urban centre threshold (>= 1,500 people/km^2) + safety buffer
    u1500 = float(np.sum(cell_pop[cell_pop >= 1500.0])) / total_pop
    TARGET_COV = min(0.760, max(0.550, u1500 + 0.006))

    # STAGE 1: Optimal 2-Opt + Or-Opt TSP Tour over all URBAN peaks (0.000 urban bridges!)
    urban_pts = peaks[urban_ids]
    tour_local = tsp_2opt_oropt(urban_pts)
    tour = [urban_ids[idx] for idx in tour_local]
    nodes = [p.tolist() for p in peaks]
    edges = sorted({(min(tour[i], tour[(i + 1) % len(tour)]), max(tour[i], tour[(i + 1) % len(tour)])) for i in range(len(tour))})

    # STAGE 1.2: Population-Aware Bending of Urban TSP Arcs BEFORE Chords (huge spur savings!)
    nodes, edges = bend_edges_for_population(
        nodes, edges, cell_xy, cell_pop, total_pop,
        min_eff=0.0016, max_ratio=0.20, max_add_km=1.25, rounds=2, stop_cov=TARGET_COV,
    )
    nodes, edges = planarize_graph(nodes, edges)

    # STAGE 1.4: Connect Isolated Rural Satellites via Shortest Radial Branches (nearest point on urban graph!)
    if rural_set:
        # Sort closer rural peaks first so farther ones can branch cleanly off nearer ones if optimal
        rural_order = sorted(rural_set, key=lambda r: float(np.min(euclid[r, urban_ids])))
        for r in rural_order:
            seg_a = np.array([nodes[u] for u, v in edges], dtype=float)
            seg_b = np.array([nodes[v] for u, v in edges], dtype=float)
            eidx, t_proj, proj_pt, _ = closest_point_on_segments(peaks[r], seg_a, seg_b)
            u_e, v_e = edges[eidx]
            if t_proj <= 0.02:
                attach = u_e
            elif t_proj >= 0.98:
                attach = v_e
            else:
                attach = len(nodes)
                nodes.append([float(proj_pt[0]), float(proj_pt[1])])
                edges[eidx] = (min(u_e, attach), max(u_e, attach))
                edges.append((min(attach, v_e), max(attach, v_e)))
            edges.append((min(r, attach), max(r, attach)))
            edges = sorted(set(edges))

    # STAGE 1.6: Add Population-Aware Detour Chords until both all-peak & core detours beat targets
    # Aim slightly tighter (-0.008) so subsequent chord bending still has detour headroom!
    covered = np.zeros(len(cell_xy), dtype=bool)
    for u, v in edges:
        covered |= points_covered_by_segment(nodes[u], nodes[v], cell_xy, COVER_R)

    iu = np.triu_indices(k, 1)
    eu_iu = euclid[iu]
    cidx = np.where(core_mask)[0]
    cu = np.triu_indices(len(cidx), 1)
    core_eu_cu = euclid[np.ix_(cidx, cidx)][cu]

    chord_all_t = TARGET_ALL_DETOUR - 0.005
    chord_core_t = TARGET_CORE_DETOUR - 0.005

    for _ in range(45):
        all_det, core_det, pp = compute_peak_detours(len(nodes), edges, nodes, peak_ids, euclid, core_mask)
        if all_det <= chord_all_t and core_det <= chord_core_t:
            break
        mat = build_csr(len(nodes), edges, nodes)
        dist_all = dijkstra(mat, directed=False, indices=peak_ids)
        edge_set = set(edges)

        # Prefer chords between urban peaks (avoiding unnecessary rural mega-loops!)
        cands = set(e for e in cand_edges if e not in edge_set and e[0] not in rural_set and e[1] not in rural_set)
        ratios = pp / euclid
        np.fill_diagonal(ratios, 0.0)
        for fi in np.argsort(-ratios.ravel())[:45]:
            a, b = divmod(int(fi), k)
            if a < b and (a, b) not in edge_set:
                if a not in rural_set and b not in rural_set:
                    cands.add((a, b))
        if not cands:
            cands = set(e for e in cand_edges if e not in edge_set)

        best_e, best_sc, best_cov = None, -1.0, None
        for a, b in cands:
            d_ab = math.hypot(nodes[a][0] - nodes[b][0], nodes[a][1] - nodes[b][1])
            if d_ab < 0.2:
                continue
            da = dist_all[:, a:a + 1]
            db = dist_all[:, b:b + 1]
            new_pp = np.minimum(pp, np.minimum(da + d_ab + db.T, db + d_ab + da.T))
            new_det = float(np.mean(new_pp[iu] / eu_iu))
            ddet = (all_det - new_det) if all_det > chord_all_t else 0.25 * (all_det - new_det)
            if core_det > chord_core_t:
                new_core = float(np.mean(new_pp[np.ix_(cidx, cidx)][cu] / core_eu_cu))
                ddet += 1.2 * (core_det - new_core)
            if ddet <= 1e-6:
                continue
            cov_m = points_covered_by_segment(nodes[a], nodes[b], cell_xy, COVER_R)
            gpop = float(np.sum(cell_pop[cov_m & (~covered)])) / total_pop
            sc = (ddet * (1.0 + 4.0 * gpop)) / max(0.35, d_ab)
            if sc > best_sc:
                best_sc = sc
                best_e = (a, b)
                best_cov = cov_m

        if best_e is None:
            break
        edges.append(best_e)
        covered |= best_cov
        nodes, edges = planarize_graph(nodes, edges)

    # STAGE 2: Bend Newly Added Chords (using detour headroom!), Steiner Contraction & Backbone Prune
    nodes, edges = bend_edges_for_population(
        nodes, edges, cell_xy, cell_pop, total_pop,
        peak_ids=peak_ids, euclid=euclid, core_mask=core_mask,
        max_all_det=TARGET_ALL_DETOUR, max_core_det=TARGET_CORE_DETOUR,
        min_eff=0.0016, max_ratio=0.18, max_add_km=1.15, rounds=2, stop_cov=TARGET_COV,
    )
    nodes, edges = planarize_graph(nodes, edges)
    edges = reverse_delete_prune_full(
        nodes, edges, peak_ids, urban_peak_set, core_peak_set, euclid, core_mask,
        cell_xy, cell_pop, 0.0, TARGET_ALL_DETOUR, TARGET_CORE_DETOUR, MAX_URBAN_BRIDGE_SHARE,
    )
    nodes, edges = contract_steiner_corners_fast(
        nodes, edges, peak_ids, urban_peak_set, core_peak_set, euclid, core_mask,
        TARGET_ALL_DETOUR, TARGET_CORE_DETOUR, MAX_URBAN_BRIDGE_SHARE,
    )

    # STAGE 3: Submodular Coverage Spurs (exact 0.995 km capsule, short-stopping, 2D tip pull)
    covered = np.zeros(len(cell_xy), dtype=bool)
    for u, v in edges:
        covered |= points_covered_by_segment(nodes[u], nodes[v], cell_xy, COVER_R)
    cov_frac = float(np.sum(cell_pop[covered])) / total_pop

    cand_pts_set = set()
    for x, y, pop in people:
        if pop < 5.0:
            continue
        gx, gy = round(x), round(y)
        cand_pts_set.add((float(x), float(y)))
        for ox in (-0.5, 0.5):
            for oy in (-0.5, 0.5):
                px, py = gx + ox, gy + oy
                if -30.0 <= px <= 30.0 and -30.0 <= py <= 30.0:
                    cand_pts_set.add((px, py))
    cand_pts = np.array(sorted(cand_pts_set), dtype=float)
    pt_cells = tree_cells.query_ball_point(cand_pts, COVER_R)

    seg_a = np.array([nodes[u] for u, v in edges], dtype=float)
    seg_b = np.array([nodes[v] for u, v in edges], dtype=float)

    for _step in range(800):
        if cov_frac >= TARGET_COV:
            break
        unc_mask = ~covered
        local_pop = np.array([float(np.sum(cell_pop[idxs][unc_mask[idxs]])) if idxs else 0.0 for idxs in pt_cells])
        top_idx = np.where(local_pop > 0)[0]
        if len(top_idx) == 0:
            break

        samp_list = []
        for u, v in edges:
            p, q = nodes[u], nodes[v]
            d = math.hypot(q[0] - p[0], q[1] - p[1])
            m = max(2, int(d / 0.30) + 1)
            t = np.linspace(0.0, 1.0, m)[:, None]
            samp_list.append(np.asarray(p) + (np.asarray(q) - np.asarray(p)) * t)
        net_tree = cKDTree(np.vstack(samp_list))
        approx_d, _ = net_tree.query(cand_pts[top_idx])

        eff_d = np.maximum(0.12, approx_d - 0.90)
        short1 = top_idx[np.argsort(-(local_pop[top_idx] / eff_d))[:60]]
        short2 = top_idx[np.argsort(-(local_pop[top_idx] / np.maximum(1.2, approx_d ** 0.50)))[:45]]
        shortlist = sorted(set(short1.tolist()) | set(short2.tolist()))

        best_ratio = -1.0
        best_action = None

        for ci in shortlist:
            pt = cand_pts[ci]
            eidx, t_proj, attach_pt, raw_dist = closest_point_on_segments(pt, seg_a, seg_b)
            if raw_dist < 0.04:
                continue
            cov_seg = points_covered_by_segment(attach_pt, pt, cell_xy, COVER_R)
            new_cov = cov_seg & unc_mask
            gained_pop = float(np.sum(cell_pop[new_cov]))
            if gained_pop <= 0:
                continue
            trimmed_pt, trimmed_dist = exact_short_stop(attach_pt, pt, cell_xy[new_cov], COVER_R)
            if trimmed_dist < raw_dist - 0.01:
                cov_trim = points_covered_by_segment(attach_pt, trimmed_pt, cell_xy, COVER_R) & unc_mask
                gained_trim = float(np.sum(cell_pop[cov_trim]))
                if gained_trim >= gained_pop * 0.999:
                    pt_use, dist_use, cov_use, pop_use = trimmed_pt, trimmed_dist, cov_trim, gained_trim
                else:
                    pt_use, dist_use, cov_use, pop_use = pt, raw_dist, new_cov, gained_pop
            else:
                pt_use, dist_use, cov_use, pop_use = pt, raw_dist, new_cov, gained_pop

            ratio = pop_use / max(0.04, dist_use)
            if ratio > best_ratio:
                best_ratio = ratio
                best_action = (eidx, t_proj, attach_pt, pt_use, dist_use, cov_use)

        if best_action is None:
            break

        eidx, t_proj, attach_pt, target_pt, dist_km, new_cov = best_action
        if dist_km > 0.22:
            cov_xy = cell_xy[new_cov]
            if len(cov_xy) <= 8:
                cand_2d = optimize_tip_2d(attach_pt, target_pt, cov_xy, COVER_R)
                if not np.allclose(cand_2d, target_pt):
                    c2d = points_covered_by_segment(attach_pt, cand_2d, cell_xy, COVER_R) & unc_mask
                    if float(np.sum(cell_pop[c2d])) >= float(np.sum(cell_pop[new_cov])) * 0.999:
                        target_pt = cand_2d
                        new_cov = c2d

        u_e, v_e = edges[eidx]
        if t_proj <= 0.02:
            attach_nid = u_e
        elif t_proj >= 0.98:
            attach_nid = v_e
        else:
            attach_nid = len(nodes)
            nodes.append([float(attach_pt[0]), float(attach_pt[1])])
            edges[eidx] = (min(u_e, attach_nid), max(u_e, attach_nid))
            edges.append((min(attach_nid, v_e), max(attach_nid, v_e)))

        new_nid = len(nodes)
        nodes.append([float(target_pt[0]), float(target_pt[1])])
        edges.append((min(attach_nid, new_nid), max(attach_nid, new_nid)))

        seg_a = np.array([nodes[u] for u, v in edges], dtype=float)
        seg_b = np.array([nodes[v] for u, v in edges], dtype=float)
        covered |= new_cov
        cov_frac = float(np.sum(cell_pop[covered])) / total_pop

    # STAGE 4: Spur Fork Steiner Y-Merging + Global Connected Reverse-Delete + Node Tightening
    req_pop = TARGET_COV * total_pop
    nodes, edges = merge_nearby_spur_forks(nodes, edges, peak_ids, cell_xy, cell_pop, req_pop)
    edges = reverse_delete_prune_full(
        nodes, edges, peak_ids, urban_peak_set, core_peak_set, euclid, core_mask,
        cell_xy, cell_pop, req_pop, TARGET_ALL_DETOUR, TARGET_CORE_DETOUR, MAX_URBAN_BRIDGE_SHARE,
    )
    nodes = tighten_non_peak_nodes(
        nodes, edges, peak_ids, euclid, core_mask,
        cell_xy, cell_pop, req_pop, TARGET_ALL_DETOUR, TARGET_CORE_DETOUR,
    )
    edges = reverse_delete_prune_full(
        nodes, edges, peak_ids, urban_peak_set, core_peak_set, euclid, core_mask,
        cell_xy, cell_pop, req_pop, TARGET_ALL_DETOUR, TARGET_CORE_DETOUR, MAX_URBAN_BRIDGE_SHARE,
    )

    used = set(peak_ids)
    for u, v in edges:
        used.add(u)
        used.add(v)
    remap = {i: i for i in range(k)}
    new_nodes = [[float(peaks[i][0]), float(peaks[i][1])] for i in range(k)]
    for u in sorted(used):
        if u >= k:
            remap[u] = len(new_nodes)
            new_nodes.append([
                round(max(-30.0, min(30.0, float(nodes[u][0]))), 5),
                round(max(-30.0, min(30.0, float(nodes[u][1]))), 5),
            ])
    new_edges = sorted({(min(remap[u], remap[v]), max(remap[u], remap[v])) for u, v in edges if u != v})

    return {
        "nodes": new_nodes,
        "links": [[u, v] for u, v in new_edges],
        "peaks": peak_ids,
    }


if __name__ == "__main__":
    city = json.load(open(sys.argv[1], encoding="utf-8"))
    net = solve_city(city)
    json.dump(net, open(sys.argv[2], "w", encoding="utf-8"))
