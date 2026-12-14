#!/usr/bin/env python3
"""Bibliometric figures and tables from Scopus CSV exports.

Usage (from the folder that holds this script):
    python biblio.py scopus_csv

scopus_csv/ holds the Scopus exports, named by query code:
    T1_*.csv ... T5_*.csv   theme queries  (growth figure, overlap, keyword map)
    G1_*.csv ... G6_*.csv   gap queries    (gap bar chart)
Several files with the same code (e.g. T5_part1.csv, T5_part2.csv) are joined.
Results go to biblio_out/. Nothing is invented: every number comes from the CSVs.
"""
import sys, os, re, glob, math, argparse, collections, itertools, datetime
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib, logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

# ---------------- style (same as the paper figures) ----------------
plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 7,
    "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.3, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 600, "lines.linewidth": 1.1})
OI = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
W1, W2 = 3.5, 7.16
THEMES = {  # code: (short label, colour, marker)
    "T1": ("Digital memcomputing", "#D55E00", "o"),
    "T2": ("FPGA/hardware combinatorial optimisation", "#0072B2", "s"),
    "T3": ("Fixed-point / low-bit FPGA", "#E69F00", "^"),
    "T4": ("Hardware-aware CNN channel/feature selection", "#009E73", "D"),
    "T5": ("Brain-tumour MRI classification (DL)", "#CC79A7", "v"),
}
SHORT = {"T1": "Memcomputing", "T2": "FPGA optimisation", "T3": "Fixed-point FPGA",
         "T4": "CNN channel sel.", "T5": "Brain-tumour MRI"}
GAPS = {
    "G1": "Memcomputing in hardware / FPGA",
    "G2": "Memcomputing for feature selection / ML",
    "G3": "QUBO / Ising feature or channel selection",
    "G4": "Brain-tumour MRI on FPGA / edge",
    "G5": "Brain-tumour MRI + selection on hardware",
    "G6": "Memcomputing + medical imaging",
}
ANCHORS = ["digital memcomputing", "fpga", "fixed-point arithmetic", "quantization", "channel pruning",
           "feature selection", "brain tumor", "magnetic resonance imaging", "qubo", "combinatorial optimization",
           "convolutional neural network"]
YEARS = list(range(2020, 2027))
# controlled anchor terms added when the title or abstract mentions them (--anchor-text);
# needed because many memcomputing papers carry no "memcomputing" keyword at all
TEXT_ANCHORS = {
    "digital memcomputing": r"memcomput|self-organi[sz]ing logic",
    "fpga": r"\bfpgas?\b|field[- ]programmable gate array",
    "fixed-point arithmetic": r"fixed[- ]point",
    "channel pruning": r"channel (?:pruning|selection)|filter pruning",
    "brain tumor": r"brain tumou?rs?",
    "qubo": r"\bqubo\b|quadratic unconstrained binary",
}


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def read_group(folder, code):
    files = sorted(glob.glob(os.path.join(folder, f"{code}_*.csv")) + glob.glob(os.path.join(folder, f"{code}.csv")))
    if not files:
        return None, []
    dfs = [pd.read_csv(f, encoding="utf-8-sig", dtype=str, keep_default_na=False) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    key = "EID" if "EID" in df.columns else ("DOI" if "DOI" in df.columns else "Title")
    df["_id"] = df[key].str.strip()
    df.loc[df["_id"] == "", "_id"] = df["Title"].str.lower().str.strip()
    df = df.drop_duplicates("_id").copy()
    df["_year"] = pd.to_numeric(df.get("Year", ""), errors="coerce")
    df["_cites"] = pd.to_numeric(df.get("Cited by", ""), errors="coerce").fillna(0).astype(int)
    return df, files


def load_thesaurus(path):
    th = {}
    if not path or not os.path.exists(path):
        return th
    with open(path, encoding="utf-8-sig") as f:
        next(f, None)
        for line in f:
            line = line.rstrip("\n\r")
            if not line.strip():
                continue
            a, _, b = line.partition("\t")
            th[a.strip().lower()] = b.strip().lower()  # empty target = ignore
    return th


def keywords(row, kind, th, anchor_text=False):
    out = set()
    if anchor_text:
        txt = (str(row.get("Title", "")) + " " + str(row.get("Abstract", ""))).lower()
        for k, rx in TEXT_ANCHORS.items():
            if re.search(rx, txt):
                out.add(k)
    cols = ["Author Keywords"] + (["Index Keywords"] if kind == "all" else [])
    for c in cols:
        for k in str(row.get(c, "")).split(";"):
            k = re.sub(r"\s+", " ", k.strip().lower())
            if not k:
                continue
            k = th.get(k, k)
            if k:
                out.add(k)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="folder with Scopus CSV exports")
    ap.add_argument("--out", default="biblio_out")
    ap.add_argument("--thesaurus", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "vosviewer_thesaurus.txt"))
    ap.add_argument("--kw", choices=["all", "author"], default="all", help="all = author + index keywords")
    ap.add_argument("--min", type=int, default=5, help="minimum keyword occurrences (VOSviewer threshold)")
    ap.add_argument("--top", type=int, default=60, help="keywords shown in the map (by total link strength)")
    ap.add_argument("--cap", type=int, default=400, help="max papers per theme in the keyword map (most cited); 0 = all")
    ap.add_argument("--export-date", default="", help="date of the Scopus export, e.g. 2026-12-12 (printed on figures)")
    ap.add_argument("--no-anchor-text", action="store_true",
                    help="do not add the anchor terms found in title/abstract (pure keyword map, as in VOSviewer)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    edate = a.export_date or datetime.date.today().isoformat()
    log = []
    def say(s=""):
        print(s); log.append(s)

    # ---------------- load ----------------
    T, G = {}, {}
    for c in THEMES:
        df, files = read_group(a.folder, c)
        if df is not None:
            T[c] = df
            say(f"{c}: {len(df)} unique records from {', '.join(os.path.basename(f) for f in files)}")
        else:
            say(f"{c}: no file")
    for c in GAPS:
        df, files = read_group(a.folder, c)
        G[c] = 0 if df is None else len(df)
        say(f"{c}: {G[c]}" + (" (no file)" if df is None else ""))
    if not T:
        sys.exit("No T*_*.csv files found in " + a.folder)

    # ---------------- growth ----------------
    rows = []
    for c, df in T.items():
        cnt = df["_year"].value_counts()
        rows.append({"code": c, "theme": THEMES[c][0], **{str(y): int(cnt.get(y, 0)) for y in YEARS}})
    gr = pd.DataFrame(rows)
    gr["total_2020_2026"] = gr[[str(y) for y in YEARS]].sum(axis=1)
    def cagr(r):
        v0, v1 = r["2020"], r["2025"]
        return round(100 * ((v1 / v0) ** (1 / 5) - 1), 1) if v0 > 0 and v1 > 0 else ""
    gr["CAGR_2020_2025_%"] = gr.apply(cagr, axis=1)
    gr.to_csv(os.path.join(a.out, "growth_counts.csv"), index=False)
    say("\nPublications per year (2026 = partial year up to the export date " + edate + ")")
    say(gr.drop(columns=["theme"]).to_string(index=False))

    fig, ax = plt.subplots(figsize=(W1, 2.45))
    for _, r in gr.iterrows():
        lab, col, mk = THEMES[r["code"]]
        y = np.array([r[str(v)] for v in YEARS], float)
        y[y == 0] = np.nan
        ax.plot(YEARS[:-1], y[:-1], color=col, marker=mk, ms=3.2, label=lab)
        ax.plot(YEARS[-2:], y[-2:], color=col, ls=(0, (2, 1.5)), lw=0.9)
        ax.plot(YEARS[-1], y[-1], color=col, marker=mk, ms=3.2, mfc="white", mew=0.8)
    ax.set_yscale("log")
    ax.set_xticks(YEARS)
    ax.set_xticklabels([str(y) if y < 2026 else "2026*" for y in YEARS])
    ax.set_ylabel("Publications per year (Scopus, log scale)")
    ax.grid(axis="y", which="major", lw=0.3, color="#d0d0d0")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, handlelength=2.2, columnspacing=1.0)
    ax.text(1.0, 1.01, f"*partial year, export {edate}", transform=ax.transAxes, ha="right", va="bottom", fontsize=5.5, color="#555")
    save(fig, a.out, "fig_growth")

    # ---------------- theme overlap (exact Scopus AND) ----------------
    codes = list(T)
    ids = {c: set(T[c]["_id"]) for c in codes}
    M = pd.DataFrame([[len(ids[i] & ids[j]) for j in codes] for i in codes], index=codes, columns=codes)
    M.to_csv(os.path.join(a.out, "overlap_matrix.csv"))
    say("\nTheme overlap (papers retrieved by both queries; diagonal = theme total)")
    say(M.to_string())
    pd.DataFrame([{"code": k, "query": v, "documents": G[k]} for k, v in GAPS.items()]).to_csv(
        os.path.join(a.out, "gap_counts.csv"), index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W2, 2.5), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.35})
    n = len(codes)
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#56B4E9", "#0072B2"])
    L = np.log10(M.values.astype(float) + 1)
    ax1.imshow(L, cmap=cmap, vmin=0, vmax=max(L.max(), 1))
    for i in range(n):
        for j in range(n):
            v = M.values[i, j]
            ax1.text(j, i, f"{v}", ha="center", va="center", fontsize=6.3,
                     color="white" if L[i, j] > 0.6 * L.max() else "black", weight="bold" if i == j else "normal")
    ax1.set_xticks(range(n)); ax1.set_yticks(range(n))
    ax1.set_xticklabels([SHORT[c] for c in codes], rotation=35, ha="right")
    ax1.set_yticklabels([SHORT[c] for c in codes])
    for s in ax1.spines.values():
        s.set_visible(False)
    ax1.tick_params(length=0)
    ax1.set_title("(a) Papers shared by two theme queries", loc="left")
    gk = list(GAPS)
    gv = [G[k] for k in gk]
    yy = np.arange(len(gk))[::-1]
    ax2.barh(yy, gv, color="#0072B2", height=0.38)
    xmax = max(gv + [1])
    for y, v, k in zip(yy, gv, gk):
        ax2.text(0, y + 0.27, f"{k}  {GAPS[k]}", va="bottom", ha="left", fontsize=6.2)
        ax2.text(v + xmax * 0.015, y, str(v), va="center", fontsize=6.3, color="#D55E00" if v == 0 else "black",
                 weight="bold" if v == 0 else "normal")
    ax2.set_yticks([]); ax2.spines["left"].set_visible(False)
    ax2.set_xlim(0, xmax * 1.12); ax2.set_ylim(-0.6, len(gk) - 0.1)
    ax2.set_xlabel(f"Scopus documents 2020-2026 (export {edate})")
    ax2.set_title("(b) Intersection (gap) queries", loc="left")
    save(fig, a.out, "fig_gap")

    # ---------------- corpus for the keyword map ----------------
    parts = []
    for c, df in T.items():
        d = df.sort_values("_cites", ascending=False)
        if a.cap and len(d) > a.cap:
            say(f"{c}: keyword map uses the {a.cap} most-cited of {len(d)} papers")
            d = d.head(a.cap)
        parts.append(d.assign(_theme=c))
    for c in GAPS:
        df, _ = read_group(a.folder, c)
        if df is not None:
            parts.append(df.assign(_theme=c))
    corp = pd.concat(parts, ignore_index=True)
    themes_of = corp.groupby("_id")["_theme"].apply(lambda s: sorted(set(s)))
    corp = corp.drop_duplicates("_id").set_index("_id")
    orig = [c for c in corp.columns if not c.startswith("_")]
    corp[orig].to_csv(os.path.join(a.out, "vosviewer_input_scopus.csv"), index=False, encoding="utf-8-sig")
    th = load_thesaurus(a.thesaurus)
    say(f"\nKeyword map corpus: {len(corp)} unique papers; keywords = {a.kw}; thesaurus entries = {len(th)}; "
        f"anchor terms from title/abstract = {'no' if a.no_anchor_text else 'yes'}")
    docs = [(i, keywords(r, a.kw, th, not a.no_anchor_text), r["_year"]) for i, r in corp.iterrows()]
    occ = collections.Counter(k for _, ks, _ in docs for k in ks)
    yrs = collections.defaultdict(list)
    for _, ks, y in docs:
        if not math.isnan(y):
            for k in ks:
                yrs[k].append(y)
    keep = {k for k, v in occ.items() if v >= a.min} | {k for k in ANCHORS if occ.get(k, 0) >= 2}
    link = collections.Counter()
    for _, ks, _ in docs:
        for p in itertools.combinations(sorted(ks & keep), 2):
            link[p] += 1
    tls = collections.Counter()
    for (u, v), w in link.items():
        tls[u] += w; tls[v] += w
    chosen = [k for k, _ in tls.most_common(a.top)]
    for k in ANCHORS:
        if k in keep and k not in chosen and tls.get(k, 0) > 0:
            chosen.append(k)
    Gr = nx.Graph()
    for k in chosen:
        Gr.add_node(k, occ=occ[k])
    for (u, v), w in link.items():
        if u in Gr and v in Gr:
            Gr.add_edge(u, v, weight=w)
    Gr.remove_nodes_from([k for k in list(Gr) if Gr.degree(k) == 0])
    if Gr.number_of_nodes() < 3:
        say("Too few keywords for a map: lower --min"); open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(log)); return
    comms = sorted(nx.community.louvain_communities(Gr, weight="weight", seed=1), key=len, reverse=True)
    cl = {k: i for i, c in enumerate(comms) for k in c}
    # VOSviewer association-strength normalisation for the layout
    tot = sum(occ[k] for k in Gr)
    for u, v, d in Gr.edges(data=True):
        d["assoc"] = d["weight"] / (occ[u] * occ[v]) * tot
    pos = nx.spring_layout(Gr, weight="assoc", seed=7, iterations=800, k=2.4 / math.sqrt(Gr.number_of_nodes()))
    pos = nx.kamada_kawai_layout(Gr, pos=pos, weight=None)
    # pull far outliers (e.g. a weakly linked anchor) in, so the figure has no large empty margin
    P = np.array(list(pos.values())); c0 = P.mean(axis=0); r = np.linalg.norm(P - c0, axis=1); rmax = np.percentile(r, 90) * 1.08
    for k in pos:
        d = pos[k] - c0; n = np.linalg.norm(d)
        if n > rmax: pos[k] = c0 + d / n * rmax
    kw = pd.DataFrame([{"keyword": k, "occurrences": occ[k], "total_link_strength": tls[k], "links": Gr.degree(k),
                        "cluster": cl[k] + 1, "avg_pub_year": round(float(np.mean(yrs[k])), 2) if yrs[k] else ""}
                       for k in Gr]).sort_values(["cluster", "occurrences"], ascending=[True, False])
    kw.to_csv(os.path.join(a.out, "keywords.csv"), index=False)
    # VOSviewer map + network files (Create > Create a map based on network data)
    idx = {k: i + 1 for i, k in enumerate(kw["keyword"])}
    with open(os.path.join(a.out, "vos_map.txt"), "w") as f:
        f.write("id\tlabel\tx\ty\tcluster\tweight<Links>\tweight<Total link strength>\tweight<Occurrences>\tscore<Avg. pub. year>\n")
        for _, r in kw.iterrows():
            x, y = pos[r["keyword"]]
            f.write(f"{idx[r['keyword']]}\t{r['keyword']}\t{x:.4f}\t{y:.4f}\t{r['cluster']}\t{r['links']}\t{r['total_link_strength']}\t{r['occurrences']}\t{r['avg_pub_year']}\n")
    with open(os.path.join(a.out, "vos_network.txt"), "w") as f:
        for u, v, d in Gr.edges(data=True):
            f.write(f"{idx[u]}\t{idx[v]}\t{d['weight']}\n")
    say(f"Map: {Gr.number_of_nodes()} keywords, {Gr.number_of_edges()} links, {len(comms)} clusters")
    for i, c in enumerate(comms):
        top = sorted(c, key=lambda k: -occ[k])[:8]
        say(f"  cluster {i + 1}: " + ", ".join(top))
    for k in ANCHORS:
        say(f"  anchor '{k}': " + (f"occ {occ[k]}, links {Gr.degree(k)}, cluster {cl[k] + 1}" if k in Gr else f"not in map (occurrences {occ.get(k, 0)})"))

    def draw(colour_by, name):
        fig, ax = plt.subplots(figsize=(W2, 4.3))
        ws = np.array([d["weight"] for _, _, d in Gr.edges(data=True)], float)
        wmax = ws.max()
        order = sorted(Gr.edges(data=True), key=lambda e: e[2]["weight"])
        for u, v, d in order:
            t = d["weight"] / wmax
            if colour_by == "cluster" and cl[u] == cl[v]:
                ec = OI[cl[u] % len(OI)] if cl[u] < len(OI) else "#999999"
            else:
                ec = "#9a9a9a"
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=ec, lw=0.25 + 1.8 * t, alpha=0.12 + 0.45 * t,
                    zorder=1, solid_capstyle="round")
        omax = max(occ[k] for k in Gr)
        if colour_by == "year":
            yv = {k: float(np.mean(yrs[k])) for k in Gr if yrs[k]}
            norm = Normalize(vmin=min(yv.values()), vmax=max(yv.values()))
            cm = plt.get_cmap("cividis")
        for k in Gr:
            s = 18 + 420 * math.sqrt(occ[k] / omax)
            if colour_by == "cluster":
                c = OI[cl[k]] if cl[k] < len(OI) else "#999999"
            else:
                c = cm(norm(yv[k])) if k in yv else "#999999"
            ax.scatter(*pos[k], s=s, color=c, edgecolor="white", lw=0.5, zorder=3)
        texts = []
        for k in Gr:
            fs = 4.6 + 3.2 * math.sqrt(occ[k] / omax)
            bold = k in ANCHORS
            texts.append(ax.text(pos[k][0], pos[k][1], k, fontsize=fs + (0.6 if bold else 0),
                                 weight="bold" if bold else "normal", ha="center", va="center", zorder=4, color="#111",
                                 bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.6)))
        try:
            from adjustText import adjust_text
            xs = [pos[k][0] for k in Gr]; ys = [pos[k][1] for k in Gr]
            adjust_text(texts, x=xs, y=ys, ax=ax, expand=(1.15, 1.3), force_text=(0.3, 0.6),
                        arrowprops=dict(arrowstyle="-", color="#777", lw=0.3))
        except ImportError:
            print("(tip: pip install adjustText  removes overlapping labels)")
        ax.set_axis_off()
        ax.margins(0.06)
        note = (f"{Gr.number_of_nodes()} keywords (min. {a.min} occurrences), {len(comms)} clusters; node size = occurrences; "
                f"line width = co-occurrence; Scopus 2020-2026, export {edate}")
        ax.text(0.0, -0.01, note, transform=ax.transAxes, fontsize=5.5, color="#555", va="top")
        if colour_by == "year":
            sm = plt.cm.ScalarMappable(norm=norm, cmap=cm)
            cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01)
            cb.set_label("Average publication year", fontsize=6); cb.ax.tick_params(labelsize=5.5)
            cb.formatter.set_useOffset(False); cb.update_ticks()
        save(fig, a.out, name)
    draw("cluster", "fig_keyword_network")
    draw("year", "fig_keyword_overlay_year")

    # ---------------- papers to cite ----------------
    cols = ["Authors", "Year", "Title", "Source title", "Cited by", "DOI"]
    top = []
    for c, df in T.items():
        d = df.sort_values("_cites", ascending=False).head(15)
        for _, r in d.iterrows():
            top.append({"theme": c, **{k: r.get(k, "") for k in cols}})
    pd.DataFrame(top).to_csv(os.path.join(a.out, "top_cited_per_theme.csv"), index=False)
    full = pd.concat([df.assign(_theme=c) for c, df in T.items()], ignore_index=True)
    mult = full.groupby("_id")["_theme"].apply(lambda s: "+".join(sorted(set(s))))
    full = full.drop_duplicates("_id").set_index("_id")
    full["themes"] = mult
    full["n_themes"] = full["themes"].str.count(r"\+") + 1
    br = full[full["n_themes"] >= 2].sort_values(["n_themes", "_cites"], ascending=False)
    br[["themes"] + [c for c in cols if c in br.columns]].to_csv(os.path.join(a.out, "bridge_papers.csv"), index=False)
    say(f"\nPapers found by 2 or more theme queries: {len(br)} (bridge_papers.csv); by 3 or more: {int((full['n_themes'] >= 3).sum())}")
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(log) + "\n")
    print(f"\nDone. Figures and tables are in {a.out}/")


if __name__ == "__main__":
    main()
