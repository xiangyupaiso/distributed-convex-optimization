"""仅依赖 Python 标准库。从正式日志复核份额约束、误差界、计数和组内结果一致性。"""
from collections import defaultdict, Counter
from pathlib import Path
import json
from math import isclose, isfinite
from statistics import median

ROOT = Path(__file__).parent/'results'


def check():
    bounds = defaultdict(list)
    trials = defaultdict(list)
    status = Counter()
    points = 0
    for file in ['main-p1.jsonl','main-p2.jsonl','main-p4.jsonl','extra.jsonl']:
        rows = (json.loads(line) for line in (ROOT/file).read_text('utf8').splitlines())
        runs = defaultdict(list)
        for r in rows:
            key = tuple(r[k] for k in ('groups','delta','p','method','rep'))
            runs[key].append(r)
        for (n,d,p,m,rep), seq in runs.items():
            assert all(r['status']=='running' for r in seq[:-1])
            low, up, seconds = 0., float('inf'), 0.
            for i,r in enumerate(seq,1):
                points += 1
                assert r['iteration']==i and r['seconds']>=seconds and r['N']==800164
                w, l, a = r['weight'], r['loss'], r['share']
                assert len(w)==len(a)==len(l)==n and min(w)>-1e-10
                assert abs(sum(w)-1)<1e-10 and sum(abs(x-y) for x,y in zip(w,a))<=2*d+1e-10
                h = r['reg']+sum(x*y for x,y in zip(w,l))
                low = max(low,h-r['inner_bound'])
                assert abs(r['lower']-low)<1e-10 and r['upper']<=up+1e-11
                up, seconds = r['upper'], r['seconds']
                assert all(isfinite(x) for x in [low,up,seconds,r['score']])
                assert up >= low-1e-10 and isclose(r['score'],(up-low)/max(1,abs(up)),abs_tol=1e-10)
                if r['mixed']:
                    assert len(r['beta'])==i and min(r['beta'])>=0 and abs(sum(r['beta'])-1)<1e-9
                    assert up <= r['master']+2e-8
                assert (r['status']=='solved') == (r['score']<=r['tol'] and seconds<=r['budget'])
            assert r['status']!='running'
            if r['status']=='outer_limit':
                assert r['iteration']==80
            status[r['status']]+=1
            trials[n,d,p,m].append((rep,r['seconds']))
            bounds[n,d].append((low,up))
    for key, pairs in bounds.items():
        a, b = max(x for x,y in pairs), min(y for x,y in pairs)
        assert a<=b+1e-9
        print('公共目标区间',key,round(a,9),round(b,9))
    assert all(sorted(x[0] for x in v)==[1,2,3] for v in trials.values())
    assert len(trials)==28, len(trials)
    print('检查点',points,'运行次数',dict(status))
    for m in ('C0','C1','C2'):
        print('12 组 4 进程',m,round(median(x[1] for x in trials[12,.2,4,m]),6))


if __name__=='__main__':
    check()
