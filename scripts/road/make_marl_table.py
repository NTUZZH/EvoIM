"""Write Table 1 of the IMP-act paper (arXiv 2612.32677) as results/reference/road_marl_table.csv.

    python scripts/road/make_marl_table.py [--paper impact.txt]

The values below were transcribed from the paper. The script compares every number with the copy of the table in
the README of the benchmark repository and, if a text version of the paper is given, with the table in it. It
writes the file only if all values agree.

``delta_percent`` is the change of the expected return against the expert heuristic H_PS, positive is better. The
learned policies are the best over ten training seeds and one hundred checkpoints, evaluated on 10,000 episodes.
``cost`` and its interval are derived: |return of H_PS| x (1 - delta / 100).
"""
import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
METHODS = ("H_PS", "VDN_BA", "VDN", "QMIX", "MAPPO", "IPPO")
# setting: (map, budget, return of H_PS as printed, {method: (delta, low, high)})
TABLE = {
    "ToyExample-v2": ("ToyExample", 6.5e6, "-473.98M", (
        (0.00, -0.60, 0.65), (16.39, 15.81, 16.89), (14.34, 13.75, 14.87), (14.68, 14.06, 15.22),
        (14.31, 13.70, 14.83), (11.91, 11.34, 12.52))),
    "ToyExample-v2-unconstrained": ("ToyExample", None, "-137.06M", (
        (0.00, -0.40, 0.37), None, (2.45, 2.09, 2.76), (2.90, 2.56, 3.21), (2.35, 1.92, 2.75),
        (1.73, 1.33, 2.15))),
    "Cologne-v1-critical-budget": ("Cologne", 150e6, "-17.03B", (
        (0.00, -0.27, 0.26), (14.31, 14.07, 14.54), (13.07, 12.82, 13.31), (12.40, 12.18, 12.64),
        (10.66, 10.43, 10.91), (-5.78, -6.05, -5.54))),
    "Cologne-v1": ("Cologne", 200e6, "-12.53B", (
        (0.00, -0.34, 0.33), (18.81, 18.47, 19.18), (17.10, 16.75, 17.45), (17.25, 16.90, 17.58),
        (12.29, 11.97, 12.63), (2.84, 2.48, 3.22))),
    "Cologne-v1-moderate-budget": ("Cologne", 300e6, "-5.78B", (
        (0.00, -0.57, 0.61), (24.07, 23.75, 24.38), (21.80, 21.46, 22.15), (22.38, 22.02, 22.71),
        (22.63, 22.29, 22.97), (21.06, 20.73, 21.41))),
    "Cologne-v1-unconstrained": ("Cologne", None, "-3.85B", (
        (0.00, -0.20, 0.21), None, (-0.55, -0.77, -0.36), (0.62, 0.43, 0.81), (0.53, 0.31, 0.77),
        (0.28, 0.03, 0.54))),
    "CologneBonnDusseldorf-v1": ("CologneBonnDusseldorf", 800e6, "-43.81B", (
        (0.00, -0.26, 0.28), (22.64, 22.37, 22.89), (20.40, 20.10, 20.65), (24.11, 23.83, 24.36),
        (11.67, 11.30, 11.97), (5.01, 4.67, 5.35))),
    "CologneBonnDusseldorf-v1-unconstrained": ("CologneBonnDusseldorf", None, "-14.67B", (
        (0.00, -0.15, 0.16), None, (-5.69, -5.85, -5.54), (-0.07, -0.21, 0.06), (-1.39, -1.56, -1.21),
        (-1.38, -1.56, -1.20))),
}
README_COLUMNS = {
    "ToyExample": ("ToyExample-v2", "ToyExample-v2-unconstrained"),
    "Cologne": ("Cologne-v1-moderate-budget", "Cologne-v1", "Cologne-v1-critical-budget",
                "Cologne-v1-unconstrained"),
    "CologneBonnDusseldorf": ("CologneBonnDusseldorf-v1", "CologneBonnDusseldorf-v1-unconstrained")}
CELL = r"([+-]?\d+\.\d+)%\**\s*\[\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*\]"


def from_readme(path):
    """The same structure as TABLE, read from the README of the benchmark."""
    out, columns = {}, None
    for line in path.read_text().splitlines():
        if line.startswith("### "):
            columns = README_COLUMNS.get(line[4:].strip())
        if columns is None or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        label = re.sub(r"<[^>]+>|\\\*", "", cells[0]).strip()
        if label == "Algorithm":
            for name, cell in zip(columns, cells[1:]):
                out[name] = (re.search(r"= (-[\d.]+[MB])", cell)[1], [])
        elif label.replace("HPS", "H_PS").replace("VDNBA", "VDN_BA") in METHODS:
            for name, cell in zip(columns, cells[1:]):
                match = re.search(CELL, cell)
                out[name][1].append(tuple(map(float, match.groups())) if match else None)
    return out


def from_paper(path):
    """Rows of Table 1 in a text version of the paper made with ``pdftotext -layout``."""
    text = path.read_text().replace("\u2212", "-").replace("\u2013", "–")
    text = text[text.index("Table 1: Normalized expected return"):]
    lines = text[:text.index("Results and discussion")].splitlines()
    names = iter(TABLE)
    out = {}
    for above, line in zip(lines, lines[1:]):
        found = re.search(r"HPS : (-[\d.]+[MB])", line)
        if found:
            deltas = [float(x) for x in re.findall(r"([+-]?\d+\.\d+)%", above)]
            limits = [(float(a), float(b)) for a, b in
                      re.findall(r"\[\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*\]", line)]
            cells = [(d, *ci) for d, ci in zip(deltas, limits)]
            if len(cells) == 5:
                cells.insert(1, None)
            out[next(names)] = (found[1], cells)
    return out


def compare(source, table):
    wrong = [name for name, (_, _, value, cells) in TABLE.items()
             if name not in table or table[name][0] != value or list(table[name][1]) != list(cells)]
    print(f"{source}: {len(TABLE) - len(wrong)} of {len(TABLE)} settings agree")
    return not wrong


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paper", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "reference" / "road_marl_table.csv")
    args = parser.parse_args()
    ok = compare("README", from_readme(ROOT / "third_party" / "imp-act" / "README.md"))
    if args.paper:
        ok &= compare("paper", from_paper(args.paper))
    if not ok:
        sys.exit("the transcription does not agree with a source; nothing written")
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["setting", "map", "budget", "method", "heuristic_return", "delta_percent", "ci_low_percent",
                         "ci_high_percent", "cost", "cost_ci_low", "cost_ci_high"])
        for name, (network, budget, printed, cells) in TABLE.items():
            base = float(printed[:-1]) * {"M": 1e6, "B": 1e9}[printed[-1]]
            for method, cell in zip(METHODS, cells):
                if cell is None:
                    continue
                delta, low, high = cell
                cost = [f"{-base * (1 - x / 100):.6g}" for x in (delta, high, low)]
                writer.writerow([name, network, "" if budget is None else f"{budget:.0f}", method, f"{base:.0f}",
                                 f"{delta:.2f}", f"{low:.2f}", f"{high:.2f}", *cost])


if __name__ == "__main__":
    main()
