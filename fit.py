"""Fit only the twelve public practice weeks; no identifiers enter features."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
sys.dont_write_bytecode = True
from main import features, week_features, sigmoid, probability
import bisect


def examples_path():
    return next((Path(__file__).resolve().parent.parent/'kit').glob('*/examples'))


def load():
    root = examples_path()
    return [(p.stem,json.loads(p.read_text()),json.loads((root/'reference'/(p.stem+'.out')).read_text())) for p in sorted((root/'input').glob('p*.in'))]


def train(rows, penalty=0.03, iterations=1100):
    n = len(rows)
    dim = len(rows[0][0])
    center = [statistics.mean(x[j] for x,y in rows) for j in range(dim)]
    scale = [max(0.01,statistics.pstdev(x[j] for x,y in rows)) for j in range(dim)]
    data = [([1.0]+[(a-m)/s for a,m,s in zip(x,center,scale)],y) for x,y in rows]
    rate = 0.12
    prevalence = (sum(y for x,y in rows)+0.5)/(n+1)
    coef = [math.log(prevalence/(1-prevalence))]+[0.0]*dim
    # Full-batch Adam: repeatable, without random shuffling or third-party BLAS.
    momentum, variance = [0.0]*(dim+1), [0.0]*(dim+1)
    for step in range(1,iterations+1):
        grad = [0.0]*(dim+1)
        for x,y in data:
            error = sigmoid(sum(a*b for a,b in zip(x,coef)))-y
            for j,a in enumerate(x):
                grad[j] += error*a/n
        for j in range(dim+1):
            grad[j] += penalty*coef[j]/n if j else 0
            momentum[j] = 0.9*momentum[j]+0.1*grad[j]
            variance[j] = 0.999*variance[j]+0.001*grad[j]*grad[j]
            coef[j] -= rate*(momentum[j]/(1-0.9**step))/(math.sqrt(variance[j]/(1-0.999**step))+1e-8)
    return [center,scale,coef]


def fit(weeks,iterations=700):
    rows, zero, kinds = [], [], [[],[],[]]
    for _,snapshot,reference in weeks:
        w = week_features(snapshot)
        truth = set(reference['breakouts'])
        zero.append(([w[0]],int(not truth)))
        if truth:
            kinds[0 if len(truth)<=3 else 1 if len(truth)<=8 else 2].append((w[0],len(truth)))
        for g in snapshot['games']:
            if g['visits'] < 25000:
                rows.append((features(g,w),int(g['id'] in truth)))
    counts = [[statistics.mean(x[0] for x in kind) for kind in kinds],
              [statistics.mean(x[1] for x in kind) for kind in kinds]]
    model = train(rows,iterations=iterations)
    return {'game':model,'trees':boost(rows,model),'zero':train(zero,penalty=0.001,iterations=1200),'counts':counts}


def boost(rows,model,rounds=120):
    """Shallow histogram trees fit nonlinear corrections to logistic log odds."""
    n = len(rows)
    columns = [j for j in range(len(rows[0][0])) if j not in range(20,27) and j != 38]
    thresholds = {}
    for j in columns:
        values = sorted(set(x[j] for x,y in rows))
        thresholds[j] = sorted(set(values[min(len(values)-2,len(values)*i//24)] for i in range(1,24))) if len(values)>1 else []
    bins = {j:[bisect.bisect_left(thresholds[j],x[j]) for x,y in rows] for j in columns}
    logits = []
    for x,y in rows:
        p = probability(x,model)
        logits.append(math.log(max(1e-12,p)/max(1e-12,1-p)))
    trees = []
    for _ in range(rounds):
        ps = [sigmoid(z) for z in logits]
        residuals = [y-p for (x,y),p in zip(rows,ps)]
        hessians = [max(0.005,p*(1-p)) for p in ps]
        def grow(indices,depth):
            total = sum(residuals[i] for i in indices)
            hessian = sum(hessians[i] for i in indices)
            leaf = 0.08*max(-2,min(2,total/(hessian+3)))
            if depth == 0 or len(indices)<40:
                for i in indices:
                    logits[i] += leaf
                return [leaf]
            best, split = 0.1,None
            for j in columns:
                ts = thresholds[j]
                gradients, hs, ns = [0.0]*(len(ts)+1),[0.0]*(len(ts)+1),[0]*(len(ts)+1)
                bs = bins[j]
                for i in indices:
                    b = bs[i]
                    gradients[b] += residuals[i]
                    hs[b] += hessians[i]
                    ns[b] += 1
                left_g,left_h,left_n = 0.0,0.0,0
                for b in range(len(ts)):
                    left_g += gradients[b]
                    left_h += hs[b]
                    left_n += ns[b]
                    if left_n<20 or len(indices)-left_n<20:
                        continue
                    gain = left_g**2/(left_h+3)+(total-left_g)**2/(hessian-left_h+3)-total**2/(hessian+3)
                    if gain>best:
                        best,split = gain,(j,b)
            if split is None:
                for i in indices:
                    logits[i] += leaf
                return [leaf]
            j,b = split
            left = [i for i in indices if bins[j][i]<=b]
            right = [i for i in indices if bins[j][i]>b]
            return [j,thresholds[j][b],grow(left,depth-1),grow(right,depth-1)]
        trees.append(grow(list(range(n)),3))
    return trees


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--iterations',type=int,default=700)
    args = parser.parse_args()
    weights = fit(load(),args.iterations)
    Path(__file__).with_name('weights.json').write_text(json.dumps(weights,separators=(',',':'),sort_keys=True)+'\n')
