"""Reproduce the finite-support experiment and store per-trial values."""
import csv
import json
import time

from .finite import simulate


def run(config, out):
    out.mkdir(exist_ok=True, parents=True)
    for mode in ('hard', 'regular'):
        cfg = config[mode]
        target = out / f'{mode}.csv'
        start = time.monotonic()
        with target.with_suffix('.tmp').open('w') as f:
            table = csv.writer(f)
            table.writerow(['T', 'policy', 'trial', 'hindsight', 'reward', 'regret', 'bellman_value'])
            for T, name, opt, alg, expected in simulate(**cfg, seed=config['seed'], mode=mode):
                gap = opt - alg
                if gap.min() < 0:
                    raise ValueError("A simulated policy beat hindsight")
                table.writerows((T, name, i, a, b, a-b, expected) for i,(a,b) in enumerate(zip(opt,alg)))
                print(f'{time.monotonic()-start:.1f}s  {name:8s}  T={T:6d}   n={len(opt)}   regret={gap.mean():.4f}', flush=True)
        target.with_suffix('.tmp').replace(target)
    (out/'design.json').write_text(json.dumps(config, indent=2)+'\n')
