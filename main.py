"""Deterministic, standard-library breakout forecasting and file protocol."""
import json
import math
from pathlib import Path
import statistics
import sys


def mean(xs):
    return sum(xs) / max(1, len(xs))


def week_features(snapshot):
    games = snapshot['games']
    established = [g for g in games if g['visits'] >= 25000]
    def drift(g):
        d = g['daily_visits']
        h = max(1, len(d) // 2)
        return math.log((mean(d[-h:]) + 1) / (mean(d[:h]) + 1))
    ds = sorted(drift(g) for g in established)
    eligible = [g for g in games if g['visits'] < 25000]
    return [statistics.median(ds) if ds else 0,
            mean(ds[len(ds)//4:len(ds)*3//4]) if ds else 0,
            mean([drift(g) for g in eligible]),
            math.log1p(sum(g['visits'] for g in games)),
            math.log1p(sum(sum(g['daily_visits'][-3:]) for g in games))]


def features(g, week):
    d = g['daily_visits']
    v = g['visits']
    age = g['days_since_release']
    f = g['favorites'] / max(1, v)
    session = g['avg_session_min']
    half = max(1, len(d)//2)
    a, b = mean(d[:half]), mean(d[-half:])
    recent = mean(d[-3:])
    growth = math.log((b+1)/(a+1))
    acceleration = math.log((recent+1)/(mean(d[-6:-3])+1))
    logs = [math.log1p(x) for x in d]
    mid = (len(d)-1)/2
    slope = sum((i-mid)*x for i,x in enumerate(logs)) / max(1, sum((i-mid)**2 for i in range(len(d))))
    spike = max(d, default=0)/max(1,sum(d))
    active = d[-min(age,len(d)):]
    active_logs = [math.log1p(x) for x in active]
    mid_active = (len(active)-1)/2
    active_slope = sum((i-mid_active)*x for i,x in enumerate(active_logs))/max(1,sum((i-mid_active)**2 for i in range(len(active))))
    residual = mean([(x-mean(active_logs)-active_slope*(i-mid_active))**2 for i,x in enumerate(active_logs)])
    without_peak = list(d)
    without_peak[d.index(max(d))] = int(statistics.median(d))
    robust_growth = math.log((mean(without_peak[-half:])+1)/(mean(without_peak[:half])+1))
    return [math.log1p(v), f*20, session/10, math.log1p(age),
            math.log1p(a), math.log1p(b), math.log1p(recent),
            growth, acceleration, slope, spike,
            sum(x == 0 for x in d)/len(d),
            math.log1p(max(d, default=0)),
            math.log((d[-1]+1)/(recent+1)),
            math.log((sum(d)+1)/(v+1)),
            f*session, f*growth*10, session*growth/10,
            growth*math.log1p(age),
            max(0, math.log1p(age)-3.4),
            *week, week[0]*growth, week[0]*session,
            active_slope, residual, robust_growth,
            math.log((max(d)+1)/(statistics.median(active)+1)),
            min(session,20)/10, min(f,0.08)*20,
            max(0,session-20)/10, max(0,f-0.08)*20,
            active_slope*min(session,20)/10,
            active_slope*min(f,0.08)*20,
            math.log1p(recent)*active_slope,
            active_slope*week[0]]


def sigmoid(x):
    return 1/(1+math.exp(-max(-40,min(40,x))))


def probability(x, model):
    center, scale, coef = model
    return sigmoid(coef[0]+sum(w*(a-m)/s for a,m,s,w in zip(x,center,scale,coef[1:])))


def game_probability(x, weights):
    p = probability(x,weights['game'])
    logit = math.log(max(1e-12,p)/max(1e-12,1-p))
    for tree in weights.get('trees',[]):
        node = tree
        while len(node) != 1:
            j,threshold,left,right = node
            node = left if x[j] <= threshold else right
        logit += node[0]
    return sigmoid(logit)


def count_distribution(probabilities):
    # Bucket ten includes every count >= 10, exactly as the score does.
    dist = [1.0]+[0.0]*10
    for p in probabilities:
        dist = [dist[0]*(1-p)] + [dist[i]*(1-p)+dist[i-1]*p for i in range(1,10)] + [dist[10]+dist[9]*p]
    return dist


def rank(snapshot, weights):
    week = week_features(snapshot)
    eligible = [g for g in snapshot['games'] if g['visits'] < 25000]
    if not eligible:
        return []
    # Week-level classifier is trained independently of individual game labels.
    p_zero = probability([week[0]], weights['zero'])
    centers, counts = weights['counts']
    drift = week[0]
    if drift <= centers[0]:
        expected = counts[0]
    elif drift >= centers[-1]:
        expected = counts[-1]
    else:
        j = next(i for i in range(1,len(centers)) if drift <= centers[i])
        t = (drift-centers[j-1])/(centers[j]-centers[j-1])
        expected = counts[j-1]*(1-t)+counts[j]*t
    scored = sorted(((game_probability(features(g,week),weights),g['id']) for g in eligible),key=lambda x:(-x[0],x[1]))
    # Shift odds to the estimated positive-week count, preserving rank order.
    logits = [math.log(max(1e-12,p)/max(1e-12,1-p)) for p,_ in scored]
    lo, hi = -25.0, 25.0
    for _ in range(45):
        shift = (lo+hi)/2
        if sum(sigmoid(x+shift) for x in logits) < min(expected,len(eligible)):
            lo = shift
        else:
            hi = shift
    ps = [sigmoid(x+(lo+hi)/2) for x in logits]
    positive = max(1e-12,1-math.prod(1-p for p in ps))
    discounts = [0]+[1/math.log2(i+1) for i in range(1,11)]
    denominator = [0]+[sum(discounts[1:i+1]) for i in range(1,11)]
    conditional = [count_distribution(ps[:i]+ps[i+1:]) for i in range(min(10,len(ps)))]
    best, length = p_zero, 0
    for k in range(1,min(10,len(ps))+1):
        score = sum(discounts[i+1]*ps[i]*sum(mass/denominator[max(k,min(10,n+1))] for n,mass in enumerate(conditional[i])) for i in range(k))
        score *= (1-p_zero)/positive
        if score > best:
            best, length = score, k
    return [gid for _,gid in scored[:length]]


def main():
    weights = json.loads(Path(__file__).with_name('weights.json').read_text())
    if len(sys.argv) == 3:
        pairs = [(Path(sys.argv[1]),Path(sys.argv[2]))]
    else:
        pairs = [(p,Path('/output')/(p.stem+'.out')) for p in sorted(Path('/input').glob('*.in'))]
    for source,destination in pairs:
        snapshot = json.loads(source.read_text())
        answer = rank(snapshot,weights)
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_text(json.dumps({'ranked':answer},separators=(',',':'))+'\n')


if __name__ == '__main__':
    main()
