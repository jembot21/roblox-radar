"""Deterministic breakout ranking with fitted game and platform signals."""
import json
import math
import statistics
import sys
from pathlib import Path


def average(values):
    return sum(values) / max(1, len(values))


def history(game):
    return [max(0, float(v)) for v in game.get("daily_visits", [])] or [0.0]


def log_trend(values):
    """Least-squares daily slope on log traffic; a single day has zero slope."""
    midpoint = (len(values) - 1) / 2
    numerator = sum((day - midpoint) * math.log1p(value)
                    for day, value in enumerate(values))
    denominator = sum((day - midpoint) ** 2 for day in range(len(values)))
    return numerator / max(1, denominator)


def momentum_features(game, days, active, fav, session):
    """Traffic persistence and bounded 30-day projections, after the v2 features."""
    visits = game["visits"]
    recent_daily = average(days[-3:])
    active_daily = average(active[-3:])
    whole_slope = log_trend(active)
    week_slope = log_trend(active[-7:])
    latest_slope = log_trend(active[-4:])
    retention = (fav + session) / 2
    roughness = sum(abs(math.log1p(a) - math.log1p(b))
                    for a, b in zip(active, active[1:])) / max(1, len(active) - 1)

    def projection(multiplier):
        exponent = max(-4, min(4, whole_slope * 10 * multiplier))
        return math.log1p(visits + 30 * active_daily * math.exp(exponent))

    return [log_trend(days[-7:]) - log_trend(days[:7]),
            math.log(100000 / max(1, visits + 30 * recent_daily)),
            math.log((recent_daily + 1) / (average(days) + 1)),
            whole_slope, week_slope, latest_slope,
            week_slope - whole_slope, latest_slope - week_slope,
            whole_slope * fav, whole_slope * session,
            week_slope * fav, week_slope * session,
            roughness, projection(1), projection(retention)]


def drift(game):
    days = history(game)
    half = max(1, len(days) // 2)
    return math.log((average(days[-half:]) + 1) /
                    (average(days[:half]) + 1))


def week_features(snapshot):
    games = snapshot.get("games", [])
    established = sorted(drift(g) for g in games if g["visits"] >= 25000)
    if not established:
        established = sorted(drift(g) for g in games) or [0.0]
    trim = len(established) // 5
    middle = established[trim:len(established) - trim] if trim else established
    eligible = [g for g in games if g["visits"] < 25000]
    return [statistics.median(established), average(middle),
            average([drift(g) for g in eligible]),
            math.log1p(sum(g["visits"] for g in games) / max(1, len(games))),
            math.log1p(sum(sum(history(g)) for g in games) / max(1, len(games)))]


def game_features(game, week):
    days = history(game)
    n = len(days)
    half = max(1, n // 2)
    early = average(days[:half])
    late = average(days[-half:])
    last3 = average(days[-3:])
    prior3 = average(days[-6:-3]) if n > 3 else early
    total = sum(days)
    logs = [math.log1p(v) for v in days]
    center = (n - 1) / 2
    slope = sum((i - center) * v for i, v in enumerate(logs)) / max(
        1, sum((i - center) ** 2 for i in range(n)))
    visits = max(0, game.get("visits", 0))
    favorites = game.get("favorites", 0) / max(1, visits)
    session = game.get("avg_session_min", 0) / 15
    age = math.log1p(game.get("days_since_release", n))
    growth = math.log((late + 1) / (early + 1))
    recent = math.log((last3 + 1) / (prior3 + 1))
    fav = favorites * 20
    active = days[-min(n, max(1, int(game.get("days_since_release", n)))):]
    active_half = max(1, len(active) // 2)
    active_growth = math.log((average(active[-active_half:]) + 1) /
                             (average(active[:active_half]) + 1))
    ordered = sorted(days)
    peak_ratio = math.log((max(days) + 1) / (statistics.median(days) + 1))
    return [math.log1p(visits), age, fav, session,
            math.log1p(early), math.log1p(late), math.log1p(last3),
            math.log1p(days[-1]), growth, recent, slope,
            max(days) / max(1, total), sum(v == 0 for v in days) / n,
            math.log1p(total), total / max(1, visits),
            fav * session, fav * growth, session * growth,
            fav * fav, session * session, growth * growth,
            age * growth, recent * growth,
            week[0], week[1], week[2], week[3], week[4],
            week[0] * growth, week[0] * session,
            active_growth, peak_ratio, math.log1p(average(ordered[:-2])),
            math.log((average(days[-3:]) + 1) / (max(days) + 1)),
            active_growth * session, active_growth * fav,
            math.log1p(average(active)), len(active) / n] + momentum_features(
                game, days, active, fav, session)


def sigmoid(value):
    return 1 / (1 + math.exp(-max(-40, min(40, value))))


def probability(features, model):
    z = model["bias"]
    for value, mean, scale, weight in zip(
            features, model["mean"], model["scale"], model["coef"]):
        z += max(-8, min(8, (value - mean) / scale)) * weight
    for tree in model.get("trees", []):
        node = tree
        while isinstance(node, list):
            index, threshold, left, right = node
            node = left if features[index] <= threshold else right
        z += node
    # Fixed LOO-selected policy parameters affect the expected-score decision.
    # They are a score tuning transform, rather than fitted calibration.
    return sigmoid(z / model.get("policy_temperature", 1.0) +
                   model.get("policy_offset", 0.0))


def count_distribution(week, model):
    # A smooth kernel over week archetypes retains uncertainty near boundaries.
    distances = [sum(((week[j] - row[j]) / model["bandwidth"][j]) ** 2
                     for j in range(2)) / 2 for row in model["weeks"]]
    offset = min(distances)
    mass = [math.exp(-(d - offset)) for d in distances]
    norm = sum(mass)
    return [(count, value / norm) for count, value in zip(model["counts"], mass)]


def predict(snapshot, model):
    eligible = [g for g in snapshot.get("games", []) if g["visits"] < 25000]
    if not eligible:
        return []
    week = week_features(snapshot)
    counts = count_distribution(week, model)
    ranked = sorted(((probability(game_features(g, week), model), g["id"])
                     for g in eligible), key=lambda pair: (-pair[0], pair[1]))
    discounts = [1 / math.log2(i + 2) for i in range(10)]
    denominators = [0.0]
    for value in discounts:
        denominators.append(denominators[-1] + value)
    # Empty earns one exactly when there are no breakouts. Each nonempty
    # prefix competes with it using the official discounted-score denominator.
    best_score = sum(p for count, p in counts if count == 0)
    best_length = 0
    numerator = 0.0
    for k, (prob, _) in enumerate(ranked[:10], 1):
        numerator += prob * discounts[k - 1]
        score = sum(mass * numerator / denominators[max(k, min(count, 10))]
                    for count, mass in counts if count > 0)
        if score > best_score:
            best_score, best_length = score, k
    return [game_id for _, game_id in ranked[:best_length]]


def run():
    model = json.loads(Path(__file__).with_name("weights.json").read_text())
    if len(sys.argv) == 3:
        pairs = [(Path(sys.argv[1]), Path(sys.argv[2]))]
    else:
        pairs = [(path, Path("/output") / (path.stem + ".out"))
                 for path in sorted(Path("/input").glob("*.in"))]
    for source, destination in pairs:
        snapshot = json.loads(source.read_text())
        result = predict(snapshot, model)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps({"ranked": result}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    run()
