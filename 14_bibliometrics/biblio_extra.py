#!/usr/bin/env python3
"""Extra VOSviewer-style maps from the deduplicated Scopus file written by biblio.py.

Usage:  python biblio_extra.py biblio_out
Reads biblio_out/vosviewer_input_scopus.csv, vos_map.txt and vos_network.txt and writes
  fig_keyword_density      keyword density map (VOSviewer 'Density visualization')
  fig_country_network      co-authorship between countries
  fig_top_sources          most frequent journals / conferences
plus country_counts.csv, source_counts.csv.
Author co-authorship is too fragmented to be useful here. Co-citation and bibliographic coupling need the 'References' field, which most exports lack.
"""
import os, sys, re, math, itertools, collections
import numpy as np, pandas as pd, networkx as nx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import biblio
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OI = biblio.OI
FIX = {"USA": "United States", "UK": "United Kingdom", "Russian Federation": "Russia",
       "Korea": "South Korea", "Republic of Korea": "South Korea", "Viet Nam": "Vietnam"}


def country_of(aff):
    c = aff.strip().split(",")[-1].strip()
    return FIX.get(c, c) if c else None


def coauth_network(sets, min_docs, top):
    occ = collections.Counter(k for s in sets for k in s)
    keep = {k for k, v in occ.items() if v >= min_docs}
    link = collections.Counter()
    for s in sets:
        for p in itertools.combinations(sorted(s & keep), 2):
            link[p] += 1
    G = nx.Graph()
    for (u, v), w in link.items():
        G.add_edge(u, v, weight=w)
    for k in keep:
        G.add_node(k)
    nx.set_node_attributes(G, {k: occ[k] for k in G}, "occ")
    return G, occ


def draw_net(G, occ, out, name, note, label_all=True, size=(biblio.W2, 4.4), only_connected=True):
    if only_connected:
        G = G.subgraph([n for n in G if G.degree(n) > 0]).copy()
    comms = sorted(nx.community.louvain_communities(G, weight="weight", seed=1), key=len, reverse=True)
    cl = {k: i for i, c in enumerate(comms) for k in c}
    pos = nx.spring_layout(G, weight="weight", seed=3, iterations=600, k=2.2 / math.sqrt(max(G.number_of_nodes(), 1)))
    fig, ax = plt.subplots(figsize=size)
    wmax = max([d["weight"] for _, _, d in G.edges(data=True)] + [1])
    for u, v, d in sorted(G.edges(data=True), key=lambda e: e[2]["weight"]):
        t = d["weight"] / wmax
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color="#9a9a9a", lw=0.3 + 2.0 * t, alpha=0.2 + 0.5 * t, zorder=1)
    omax = max(occ[k] for k in G)
    texts = []
    for k in G:
        c = OI[cl[k]] if cl[k] < len(OI) else "#999999"
        ax.scatter(*pos[k], s=15 + 380 * math.sqrt(occ[k] / omax), color=c, edgecolor="white", lw=0.5, zorder=3)
        if label_all or occ[k] >= np.percentile([occ[x] for x in G], 60):
            texts.append(ax.text(pos[k][0], pos[k][1], k, fontsize=4.8 + 3 * math.sqrt(occ[k] / omax), ha="center", va="center",
                                 zorder=4, bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.6)))
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, expand=(1.15, 1.3), arrowprops=dict(arrowstyle="-", color="#777", lw=0.3))
    except ImportError:
        pass
    ax.set_axis_off(); ax.margins(0.05)
    ax.text(0, -0.01, note.format(n=G.number_of_nodes(), c=len(comms)), transform=ax.transAxes, fontsize=5.5, color="#555", va="top")
    biblio.save(fig, out, name)
    return G, comms


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "biblio_out"
    df = pd.read_csv(os.path.join(out, "vosviewer_input_scopus.csv"), encoding="utf-8-sig", dtype=str, keep_default_na=False)
    print(f"{len(df)} papers")

    # 1. keyword density (from the keyword map positions)
    m = pd.read_csv(os.path.join(out, "vos_map.txt"), sep="\t")
    x, y, w = m["x"].values, m["y"].values, m["weight<Occurrences>"].values.astype(float)
    pad = 0.06
    gx, gy = np.meshgrid(np.linspace(x.min() - pad, x.max() + pad, 400), np.linspace(y.min() - pad, y.max() + pad, 400))
    bw = 0.09 * max(np.ptp(x), np.ptp(y))
    Z = np.zeros_like(gx)
    for xi, yi, wi in zip(x, y, w):
        Z += math.sqrt(wi) * np.exp(-((gx - xi) ** 2 + (gy - yi) ** 2) / (2 * bw ** 2))
    Z /= Z.max()
    cmap = LinearSegmentedColormap.from_list("vos", ["#ffffff", "#d7e9f7", "#56B4E9", "#009E73", "#F0E442"])
    fig, ax = plt.subplots(figsize=(biblio.W2, 4.0))
    ax.imshow(Z, extent=(gx.min(), gx.max(), gy.min(), gy.max()), origin="lower", cmap=cmap, aspect="auto")
    texts = []
    wmax = w.max()
    for xi, yi, wi, lab in zip(x, y, w, m["label"]):
        texts.append(ax.text(xi, yi, lab, fontsize=4.8 + 3.2 * math.sqrt(wi / wmax), ha="center", va="center",
                             weight="bold" if lab in biblio.ANCHORS else "normal", color="#111"))
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, expand=(1.1, 1.2))
    except ImportError:
        pass
    ax.set_axis_off()
    ax.text(0, -0.01, "Keyword density: colour = weighted keyword occurrence nearby (same layout as the network map)",
            transform=ax.transAxes, fontsize=5.5, color="#555", va="top")
    biblio.save(fig, out, "fig_keyword_density")

    # 2. countries
    sets = []
    for a in df["Affiliations"]:
        s = {country_of(p) for p in a.split(";") if p.strip()}
        s.discard(None)
        sets.append(s)
    G, occ = coauth_network(sets, min_docs=8, top=None)
    pd.Series(occ).sort_values(ascending=False).rename("papers").to_csv(os.path.join(out, "country_counts.csv"))
    G2, cm = draw_net(G, occ, out, "fig_country_network",
                      "{n} countries with at least 8 papers, {c} clusters; node size = papers; line width = co-authored papers", size=(biblio.W2, 3.3))
    print("countries in map:", G2.number_of_nodes(), "top:", occ.most_common(8))

    # 4. sources
    src = df["Source title"].str.strip().value_counts()
    src.rename("papers").to_csv(os.path.join(out, "source_counts.csv"))
    top = src.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(biblio.W1, 2.9))
    ax.barh(range(len(top)), top.values, color="#0072B2", height=0.6)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([t if len(t) < 48 else t[:46] + "…" for t in top.index], fontsize=5.6)
    for i, v in enumerate(top.values):
        ax.text(v + 0.3, i, str(v), va="center", fontsize=5.6)
    ax.set_xlabel("Papers in the corpus")
    biblio.save(fig, out, "fig_top_sources")
    print("top sources:", src.head(5).to_dict())


if __name__ == "__main__":
    main()
