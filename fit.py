"""Fit only public practice outcomes; no external libraries or random state."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from main import game_features, sigmoid, week_features


DEFAULT_KIT = Path("../kit/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-kit")


def load_weeks(kit):
    weeks = []
    for source in sorted((kit / "examples/input").glob("p*.in")):
        snapshot = json.loads(source.read_text())
        reference = json.loads((kit / "examples/reference" / (source.stem + ".out")).read_text())
        weeks.append((source.stem, snapshot, reference))
    return weeks


def fit_trees(rows, labels, logits, rounds=100):
    """Histogram Newton boosting, with bounded leaves and ridge shrinkage."""
    dimension = len(rows[0])
    cuts = []
    for j in range(dimension):
        values = sorted(set(row[j] for row in rows))
        cuts.append(sorted(set(values[min(len(values) - 1, len(values) * k // 24)]
                               for k in range(1, 24))))
    from bisect import bisect_left
    bins = [[bisect_left(cuts[j], row[j]) for j in range(dimension)] for row in rows]
    trees = []
    for _ in range(rounds):
        predictions = [sigmoid(z) for z in logits]
        gradients = [label - p for label, p in zip(labels, predictions)]
        hessians = [max(0.005, p * (1 - p)) for p in predictions]

        def build(indices, depth):
            total_g = sum(gradients[i] for i in indices)
            total_h = sum(hessians[i] for i in indices)
            leaf = max(-0.3, min(0.3, 0.1 * total_g / (total_h + 3)))
            if depth == 0 or len(indices) < 32:
                return leaf
            best = None
            best_gain = 0.03
            for j in range(dimension):
                bucket_g = [0.0] * (len(cuts[j]) + 1)
                bucket_h = [0.0] * len(bucket_g)
                bucket_n = [0] * len(bucket_g)
                for i in indices:
                    b = bins[i][j]
                    bucket_g[b] += gradients[i]
                    bucket_h[b] += hessians[i]
                    bucket_n[b] += 1
                left_g = left_h = 0.0
                left_n = 0
                for b, cut in enumerate(cuts[j]):
                    left_g += bucket_g[b]
                    left_h += bucket_h[b]
                    left_n += bucket_n[b]
                    if left_n < 12 or len(indices) - left_n < 12:
                        continue
                    gain = (left_g ** 2 / (left_h + 3) +
                            (total_g - left_g) ** 2 / (total_h - left_h + 3) -
                            total_g ** 2 / (total_h + 3))
                    if gain > best_gain:
                        best_gain = gain
                        best = j, cut
            if best is None:
                return leaf
            j, cut = best
            left = [i for i in indices if rows[i][j] <= cut]
            right = [i for i in indices if rows[i][j] > cut]
            return [j, cut, build(left, depth - 1), build(right, depth - 1)]

        tree = build(list(range(len(rows))), 3)
        trees.append(tree)
        for i, row in enumerate(rows):
            node = tree
            while isinstance(node, list):
                j, cut, left, right = node
                node = left if row[j] <= cut else right
            logits[i] += node
    return trees


def fit_logistic(design, labels, ridge, sweeps):
    """Cyclic Newton steps, with a quadratic loss approximation per sweep."""
    size, dimension = len(design), len(design[0])
    columns = [list(column) for column in zip(*design)] + [[1.0] * size]
    coefficients = [0.0] * dimension
    coefficients.append(math.log(sum(labels) / (size - sum(labels))))
    logits = [coefficients[-1]] * size
    for _ in range(sweeps):
        probabilities = [sigmoid(value) for value in logits]
        residuals = [label - p for label, p in zip(labels, probabilities)]
        curvature = [max(1e-6, p * (1 - p)) for p in probabilities]
        for j, column in enumerate(columns):
            penalty = ridge * size if j < dimension else 0
            gradient = sum(x * r for x, r in zip(column, residuals))
            gradient -= penalty * coefficients[j]
            diagonal = sum(x * x * h for x, h in zip(column, curvature)) + penalty
            step = max(-1, min(1, gradient / max(1e-9, diagonal)))
            coefficients[j] += step
            for i, value in enumerate(column):
                shift = step * value
                logits[i] += shift
                residuals[i] -= curvature[i] * shift
    return coefficients[:-1], coefficients[-1], logits


def train(weeks, ridge=0.003, rounds=100, sweeps=60):
    rows, labels, aggregate, counts = [], [], [], []
    for _, snapshot, reference in weeks:
        week = week_features(snapshot)
        aggregate.append(week[:2])
        positives = set(reference["breakouts"])
        counts.append(len(positives))
        for game in snapshot["games"]:
            if game["visits"] < 25000:
                rows.append(game_features(game, week))
                labels.append(int(game["id"] in positives))
    size, dimension = len(rows), len(rows[0])
    mean = [sum(row[j] for row in rows) / size for j in range(dimension)]
    scale = [max(0.01, math.sqrt(sum((row[j] - mean[j]) ** 2 for row in rows) / size))
             for j in range(dimension)]
    design = [[max(-8, min(8, (v - m) / s)) for v, m, s in zip(row, mean, scale)]
              for row in rows]
    coef, bias, logits = fit_logistic(design, labels, ridge, sweeps)
    trees = fit_trees(rows, labels, logits, rounds=rounds)
    return {"mean": mean, "scale": scale, "coef": coef, "bias": bias, "trees": trees,
            "weeks": aggregate, "counts": counts, "bandwidth": [0.035, 0.035],
            "policy_temperature": 0.5, "policy_offset": 1.0}


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, default=DEFAULT_KIT)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    weeks = load_weeks(args.kit)
    if args.validate:
        from eval import official_score
        from main import predict
        for index, (name, snapshot, reference) in enumerate(weeks):
            model = train(weeks[:index] + weeks[index + 1:])
            picks = predict(snapshot, model)
            print(name, "held-out", f"{official_score(snapshot, reference, picks):.4f}", len(picks), flush=True)
    else:
        model = train(weeks)
        Path(__file__).with_name("weights.json").write_text(
            json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n")
        print("Fitted", len(weeks), "practice weeks.")


if __name__ == "__main__":
    run()
