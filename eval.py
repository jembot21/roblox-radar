"""Evaluate actual file-based entry runs with the official discount formula."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
from fit import DEFAULT_KIT


def official_score(snapshot, reference, picks):
    eligible = {g["id"] for g in snapshot["games"] if g["visits"] < 25000}
    if (not isinstance(picks, list) or len(picks) > 10 or
            any(not isinstance(p, str) for p in picks) or
            len(set(picks)) != len(picks) or any(p not in eligible for p in picks)):
        return 0.0
    truth = set(reference.get("breakouts", reference.get("ranked", [])))
    if not truth:
        return float(not picks)
    length = max(len(picks), min(len(truth), 10))
    numerator = sum(1 / math.log2(i + 2) for i, game_id in enumerate(picks) if game_id in truth)
    return numerator / sum(1 / math.log2(i + 2) for i in range(length))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, default=DEFAULT_KIT)
    args = parser.parse_args()
    passed = 0
    with tempfile.TemporaryDirectory(prefix="radar-eval-") as scratch:
        for source in sorted((args.kit / "examples/input").glob("*.in")):
            reference = json.loads((args.kit / "examples/reference" / (source.stem + ".out")).read_text())
            outputs = []
            duration = 0.0
            for attempt in range(2):
                target = Path(scratch) / f"{source.stem}-{attempt}.out"
                start = time.perf_counter()
                subprocess.run([sys.executable, str(Path(__file__).with_name("main.py")),
                                str(source), str(target)], check=True, timeout=2)
                duration = max(duration, time.perf_counter() - start)
                outputs.append(target.read_bytes())
            if outputs[0] != outputs[1]:
                raise AssertionError("Nondeterministic output: " + source.stem)
            result = json.loads(outputs[0])
            picks = result["ranked"] if isinstance(result, dict) else result
            score = official_score(json.loads(source.read_text()), reference, picks)
            bar = 1.0 if source.stem == "ex1" else 0.4
            success = score >= bar
            passed += success
            print(f"{source.stem:3}  {score:.6f}  bar={bar:.1f}  {'PASS' if success else 'FAIL'}"
                  f"  picks={len(picks):2}  time={duration:.3f}s")
    print(f"Passed {passed}/13; both runs produced identical bytes.")


if __name__ == "__main__":
    run()
