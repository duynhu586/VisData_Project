"""Visualization 8, version 3: GALACTIC finds simple rules for the K-means clusters of 161 countries.

This script needs about 5 minutes.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from galactic.algebras.concept.core import ItemUniverse
from galactic.algebras.convex.characteristics.core import Component, Number, String
from galactic.algebras.convex.descriptions.core import Concept, Context, GaloisConnection, PredicateUniverse
from galactic.algebras.convex.descriptions.numerical.hull.core import NumericalDescription
from galactic.algebras.convex.measures.entropy.core import Entropy
from galactic.algebras.convex.strategies.core import ComplementStrategy, RecursiveStrategy, SelectiveStrategy
from galactic.algebras.convex.strategies.numerical.quantile.core import QuantileStrategy

ROOT = Path(__file__).resolve().parent.parent
SUPPORT = 40  # smallest group: a little less than one cluster (52 countries)
PARTS = 10  # possible cuts: the 9 deciles
INDICATORS = {"Birth rate": "birth", "Infant deaths per 1000 births": "infant", "Share aged 65+ (%)": "aged"}
GREY = "#555555"
COLORS = {"Cluster 1": "#D55E00", "Cluster 2": "#0072B2", "Cluster 3": "#009E73"}  # same as visualization 4

table = pd.read_csv(ROOT / "data" / "vis4_indicators.csv").set_index("Country")
table = table[list(INDICATORS)].rename(columns=INDICATORS).round(1)
table["cluster"] = pd.read_csv(ROOT / "data" / "vis4_clusters.csv").set_index("Country")["Cluster"]

# GALACTIC: the cluster is not in the descriptions, it only measures the quality of a cut
descriptions = tuple(
    NumericalDescription(space=(Number(components=(Component(expr=name),), name=name),))
    for name in INDICATORS.values())
top = Concept(GaloisConnection(Context(
    ItemUniverse(table.to_dict("index")), PredicateUniverse(descriptions=descriptions))))
cuts = tuple(QuantileStrategy(description=d, quantile=PARTS, cutoff="*") for d in descriptions)
entropy = Entropy(category=String(components=(Component(expr="cluster"),), name="cluster"))
best = SelectiveStrategy(strategies=cuts, measure=entropy, ratio=1)
# Complement: also keep the countries on the other side of the best cut
strategy = RecursiveStrategy(strategies=(ComplementStrategy(strategies=(best,)),), support=SUPPORT)
concepts = sorted([top, *strategy(top)], key=lambda c: -len(c.extent))


def members(concept):
    return [item.key for item in concept.extent]


def mix(concept):
    return table.loc[members(concept), "cluster"].value_counts().reindex(COLORS, fill_value=0)


def ranges(concept):
    low, high = table.loc[members(concept)].min(), table.loc[members(concept)].max()
    return [f"{text} {low[c]}–{high[c]}{unit}" for text, c, unit in
            [("Births", "birth", ""), ("Infant deaths", "infant", ""), ("Aged 65+", "aged", "%")]]


for concept in concepts:
    print(len(concept.extent), mix(concept).to_dict(), "; ".join(ranges(concept)).replace("–", "-"))
    main = mix(concept).idxmax()
    others = table.loc[members(concept)].query("cluster != @main")
    if concept != top and len(others) <= 10:
        print("    exceptions:", others.to_dict("index"))


def parents(child):
    above = [p for p in concepts if child < p]
    return [p for p in above if not any(q < p for q in above)]


# The final groups contain each country once: follow the cuts until one cluster dominates
ends = [c for c in concepts if mix(c).max() / len(c.extent) > 0.85]
ends = [c for c in ends if not any(c < other for other in ends)]
print("Final groups:", [len(c.extent) for c in ends], "countries in total:", len({k for c in ends for k in members(c)}),
      "in the main cluster of their group:", sum(mix(c).max() for c in ends))

fig, (tree, plot) = plt.subplots(1, 2, figsize=(12.5, 7), width_ratios=[1.25, 1])
row = {}
for concept in concepts:
    row[concept] = max((row[p] + 1 for p in parents(concept)), default=0)
position = {}
for r in range(max(row.values()) + 1):
    level = sorted((c for c in concepts if row[c] == r), key=lambda c: table.loc[members(c), "aged"].mean())
    for i, concept in enumerate(level):
        position[concept] = ((i + 0.5) / len(level), -r)
for concept, (x, y) in position.items():
    for parent in parents(concept):
        tree.plot([position[parent][0], x], [position[parent][1], y], color="#AAAAAA", lw=1.2, zorder=1)
    counts = mix(concept)
    edge = COLORS[counts.idxmax()] if concept in ends else GREY
    tree.text(x, y, "\n".join([f"{len(concept.extent)} countries", *ranges(concept), ""]), ha="center", va="center",
              fontsize=10, zorder=2,
              bbox={"boxstyle": "round,pad=0.4", "fc": "white", "ec": edge, "lw": 3 if concept in ends else 1})
    # Bar with the part of each cluster
    start = x - 0.125
    for name, count in counts.items():
        width = 0.25 * count / counts.sum()
        tree.barh(y - 0.25, width, 0.09, left=start, color=COLORS[name], zorder=3)
        if count > 3:
            tree.text(start + width / 2, y - 0.253, count, ha="center", va="center", fontsize=8.5, color="white", zorder=4)
        start += width
tree.set_xlim(0, 1)
tree.set_ylim(-max(row.values()) - 0.4, 0.4)
tree.axis("off")
tree.set_title("A. Groups found by GALACTIC (bar: countries of each cluster)", loc="left", fontsize=11.5)

old = next(c for c in ends if mix(c).idxmax() == "Cluster 3")
young = next(c for c in ends if mix(c).idxmax() == "Cluster 2")
aged_cut = table.loc[members(old), "aged"].min()
infant_cut = table.loc[members(young), "infant"].min()
for name, group in table.groupby("cluster"):
    plot.scatter(group["aged"], group["infant"], s=28, color=COLORS[name], edgecolor="white", lw=0.4, label=name)
plot.axvline(aged_cut, color=GREY, ls="--", lw=1.2)
plot.plot([0, aged_cut], [infant_cut] * 2, color=GREY, ls="--", lw=1.2)
plot.text(aged_cut + 0.3, 72, f"Cut 1: aged 65+\nat least {aged_cut}%", fontsize=10, color=GREY, va="top")
plot.text(aged_cut + 0.3, infant_cut, f"Cut 2: at least {infant_cut}\ninfant deaths", fontsize=10, color=GREY, va="center")
offsets = {"China": (-6, -13, "right"), "India": (7, 1, "left"), "Myanmar": (7, 2, "left"), "Mauritius": (4, 13, "center"),
           "South Africa": (14, -13, "left")}
for country, (dx, dy, side) in offsets.items():
    plot.annotate(country, table.loc[country, ["aged", "infant"]], (dx, dy), textcoords="offset points", ha=side, fontsize=9)
plot.set_xlim(0, 30)
plot.set_ylim(0, 80)
plot.set_xlabel("Share of population aged 65+ (%), 2019")
plot.set_ylabel("Infant deaths per 1,000 births, 2019")
plot.spines[["top", "right"]].set_visible(False)
plot.legend(frameon=False, fontsize=10, loc="center right")
plot.set_title("B. The two cuts and some exceptions", loc="left", fontsize=11.5)
right = sum(mix(c).max() for c in ends)
fig.suptitle(f"Two simple rules are enough to find the cluster of {right} of the {len(table)} countries",
             x=0.02, ha="left", fontsize=14.5, fontweight="bold")
fig.text(0.02, 0.012, "Births per 1,000 people. Infant deaths per 1,000 births. Clusters: K-means of visualization 4. "
         "Source: Population and Demography dataset.", fontsize=9, color=GREY)
fig.tight_layout(rect=(0, 0.03, 1, 0.97))
fig.savefig(ROOT / "figures" / "vis8b_rules.png", dpi=200)
