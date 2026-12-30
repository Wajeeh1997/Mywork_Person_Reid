"""Bootstrap confidence intervals over query images for the re-ID paper.

Input : the folder produced by reid_per_query.py (files like  vit_market_60ep__DukeMTMC.npz).
Output: bootstrap_ci.csv and bootstrap_ci.md in the same folder.
Usage : python reid_bootstrap_ci.py per_query [--n-boot 10000] [--exclude market_r50_full]

Resampling unit = person identity by default (--by identity): all query images of a sampled person are kept together, because
queries of one person are not independent. --by query resamples single query images (narrower intervals). The same
resample is used for every model, so differences are paired.
Intervals describe test-set sampling only. Training-run variation is reported separately as the SD over runs.
"""
import argparse, csv, glob, os, re
import numpy as np


def family(run):
    r = run.lower()
    if "deit" in r:
        return "DeiT-B/16 (IN-1k)"
    matched = "matched" in r
    if "vit" in r:
        return "ViT-B/16 (CNN recipe)" if matched else "ViT-B/16"
    if "r50ibn" in r or "r50-ibn" in r:
        return "ResNet-50-IBN (ViT recipe)" if matched else "ResNet-50-IBN"
    if "r50" in r:
        return "ResNet-50 (ViT recipe)" if matched else "ResNet-50"
    return run


def train_set(run):
    r = run.lower()
    return "Market1501" if "market" in r else ("DukeMTMC" if "duke" in r else "?")


def run_index(run):
    m = re.search(r"_r(\d+)(?:_|$)", run)
    return int(m.group(1)) if m else 1


def ci(x, lo=2.5, hi=97.5):
    return np.percentile(x, [lo, hi])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--by", choices=["identity", "query"], default="identity")
    ap.add_argument("--exclude", nargs="*", default=[], help="run folder names to leave out (duplicates)")
    a = ap.parse_args()

    data = {}                                           # (family, train, test) -> {run_index: (rank1, ap, paths)}
    for f in sorted(glob.glob(os.path.join(a.folder, "*__*.npz"))):
        run, test = os.path.basename(f)[:-4].split("__")
        if run in a.exclude:
            continue
        d = np.load(f, allow_pickle=True)
        v = d["valid"]
        data.setdefault((family(run), train_set(run), test), {})[run_index(run)] = (
            d["rank1"][v], d["ap"][v], d["query_path"][v], run, d["query_pid"][v])
    rng = np.random.default_rng(a.seed)
    rows = []
    idx_cache = {}
    groups = {}

    def boot_mean(vals, paths, pids, test):
        """Bootstrap distribution of the mean of vals (per query), resampling identities or queries."""
        if a.by == "query":
            n = len(vals)
            if ("q", n) not in idx_cache:
                idx_cache[("q", n)] = rng.integers(0, n, size=(a.n_boot, n))
            return vals[idx_cache[("q", n)]].mean(1)
        uniq, inv = np.unique(pids, return_inverse=True)
        m = len(uniq)
        if ("i", test, m) not in idx_cache:
            idx_cache[("i", test, m)] = rng.integers(0, m, size=(a.n_boot, m))
        ix = idx_cache[("i", test, m)]
        S = np.bincount(inv, weights=vals, minlength=m)
        C = np.bincount(inv, minlength=m).astype(float)
        return S[ix].sum(1) / C[ix].sum(1)

    mean_pq = {}
    for key, runs in sorted(data.items()):
        fam, tr, te = key
        ks = sorted(runs)
        paths = runs[ks[0]][2]
        for k in ks:
            assert np.array_equal(runs[k][2], paths), f"query sets differ between runs of {key}"
        r1 = np.mean([runs[k][0] for k in ks], axis=0)    # average over repeated runs, per query
        mp = np.mean([runs[k][1] for k in ks], axis=0)
        pids = runs[ks[0]][4]
        mean_pq[key] = (r1, mp, paths, pids)
        b1, bm = 100 * boot_mean(r1, paths, pids, te), 100 * boot_mean(mp, paths, pids, te)
        run_r1 = [100 * runs[k][0].mean() for k in ks]
        run_mp = [100 * runs[k][1].mean() for k in ks]
        sd = lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")
        rows.append(dict(model=fam, train=tr, test=te, n_runs=len(ks), n_queries=len(r1),
                         n_identities=len(np.unique(pids)),
                         rank1=100 * r1.mean(), rank1_lo=ci(b1)[0], rank1_hi=ci(b1)[1], rank1_sd_runs=sd(run_r1),
                         map=100 * mp.mean(), map_lo=ci(bm)[0], map_hi=ci(bm)[1], map_sd_runs=sd(run_mp)))

    diffs = []
    pairs = [("ViT-B/16", "ResNet-50-IBN"), ("ViT-B/16", "ResNet-50"), ("ResNet-50-IBN", "ResNet-50"),
             ("ViT-B/16", "DeiT-B/16 (IN-1k)"), ("DeiT-B/16 (IN-1k)", "ResNet-50-IBN"),
             # recipe-matched controls (only produced if the matched runs exist)
             ("ViT-B/16", "ResNet-50 (ViT recipe)"), ("ViT-B/16", "ResNet-50-IBN (ViT recipe)"),
             ("ResNet-50 (ViT recipe)", "ResNet-50"), ("ResNet-50-IBN (ViT recipe)", "ResNet-50-IBN"),
             ("ResNet-50-IBN (ViT recipe)", "ResNet-50 (ViT recipe)"),
             ("ViT-B/16 (CNN recipe)", "ResNet-50"), ("ViT-B/16 (CNN recipe)", "ResNet-50-IBN"),
             ("ViT-B/16", "ViT-B/16 (CNN recipe)")]
    for (tr, te) in sorted({(k[1], k[2]) for k in data}):
        for A, B in pairs:
            ka, kb = (A, tr, te), (B, tr, te)
            if ka in mean_pq and kb in mean_pq:
                assert np.array_equal(mean_pq[ka][2], mean_pq[kb][2])
                for j, name in ((0, "rank1"), (1, "map")):
                    d_obs = 100 * (mean_pq[ka][j].mean() - mean_pq[kb][j].mean())
                    d_b = 100 * (boot_mean(mean_pq[ka][j], mean_pq[ka][2], mean_pq[ka][3], te)
                                 - boot_mean(mean_pq[kb][j], mean_pq[kb][2], mean_pq[kb][3], te))
                    lo, hi = ci(d_b)
                    diffs.append(dict(comparison=f"{A} - {B}", train=tr, test=te, metric=name,
                                      diff=d_obs, lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))

    out_csv = os.path.join(a.folder, "bootstrap_ci.csv")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["model"])
        w.writeheader(); w.writerows(rows)
    out_diff = os.path.join(a.folder, "bootstrap_differences.csv")
    with open(out_diff, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(diffs[0]) if diffs else ["comparison"])
        w.writeheader(); w.writerows(diffs)
    md = ["| Model | Train | Test | Runs | Rank-1 (95% CI) | SD over runs | mAP (95% CI) | SD over runs |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['model']} | {r['train']} | {r['test']} | {r['n_runs']} | "
                  f"{r['rank1']:.2f} ({r['rank1_lo']:.2f}-{r['rank1_hi']:.2f}) | {r['rank1_sd_runs']:.2f} | "
                  f"{r['map']:.2f} ({r['map_lo']:.2f}-{r['map_hi']:.2f}) | {r['map_sd_runs']:.2f} |")
    md += ["", "| Comparison | Train | Test | Metric | Difference (points) | 95% CI | CI excludes 0 |", "|---|---|---|---|---|---|---|"]
    for d in diffs:
        md.append(f"| {d['comparison']} | {d['train']} | {d['test']} | {d['metric']} | {d['diff']:+.2f} | "
                  f"{d['lo']:+.2f} to {d['hi']:+.2f} | {d['excludes_zero']} |")
    open(os.path.join(a.folder, "bootstrap_ci.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
