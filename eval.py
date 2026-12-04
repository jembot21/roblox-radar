"""Run the actual entry point, validate answers, and apply the official score."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
sys.dont_write_bytecode = True
from fit import examples_path, load, fit
from main import rank


def score(picks,truth):
    if not truth:
        return float(not picks)
    denominator = sum(1/math.log2(i+1) for i in range(1,max(len(picks),min(10,len(truth)))+1))
    return sum(1/math.log2(i+1) for i,g in enumerate(picks,1) if g in truth)/denominator


def validate(picks,snapshot):
    eligible = {g['id'] for g in snapshot['games'] if g['visits'] < 25000}
    assert isinstance(picks,list) and len(picks)<=10
    assert all(isinstance(g,str) and g in eligible for g in picks)
    assert len(set(picks)) == len(picks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cross-validate',action='store_true')
    parser.add_argument('--iterations',type=int,default=350,help='training iterations per held-out fold')
    args = parser.parse_args()
    if args.cross_validate:
        weeks = load()
        for name,snapshot,reference in weeks:
            weights = fit([w for w in weeks if w[0]!=name],args.iterations)
            picks = rank(snapshot,weights)
            value = score(picks,reference['breakouts'])
            print(f'{name} held-out {value:.4f} picks={len(picks)}',flush=True)
    else:
        root = examples_path()
        with tempfile.TemporaryDirectory() as tmp:
            for source in sorted((root/'input').glob('*.in')):
                snapshot = json.loads(source.read_text())
                reference = json.loads((root/'reference'/(source.stem+'.out')).read_text())
                output = Path(tmp)/'answer.out'
                started = time.perf_counter()
                subprocess.run([sys.executable,str(Path(__file__).with_name('main.py')),str(source),str(output)],check=True)
                elapsed = time.perf_counter()-started
                first = output.read_bytes()
                subprocess.run([sys.executable,str(Path(__file__).with_name('main.py')),str(source),str(output)],check=True)
                assert output.read_bytes() == first, 'non-deterministic output'
                picks = json.loads(first)['ranked']
                validate(picks,snapshot)
                truth = reference.get('breakouts',reference.get('ranked',[]))
                value = score(picks,truth)
                bar = 1.0 if source.stem=='ex1' or not truth else 0.4
                print(f'{source.stem:3} score={value:.4f} bar={bar:.1f} {"PASS" if value>=bar else "FAIL"} picks={len(picks):2} hits={len(set(picks)&set(truth)):2}/{len(truth):2} time={elapsed:.3f}s')
