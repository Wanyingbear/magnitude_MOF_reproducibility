"""Verify the eight experiments and optionally write the detailed diagnostics."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
TASKS = DATA / "tasks"


def r2(y, p):
    return 1 - ((y-p)**2).sum(-1) / ((y-y.mean(-1, keepdims=True))**2).sum(-1)


def errors(y, p):
    return np.abs(p-y).mean(-1), np.sqrt(((p-y)**2).mean(-1))


def restricted(y, pred, mask):
    return np.stack([r2(a[k], b[:,k]) for a, b, k in zip(y, pred, mask)])


def compare(code, z, yt, yv, score, mae, rmse, details):
    controls = {"minimum": "minimum_test_pred", "erph": "ref_erph",
                "betti_mean": "ref_betti_mean", "q25_betti": "ref_q25_betti"}
    references = {}
    for method, key in controls.items():
        if key not in z:
            continue
        other = z[key]
        rr = r2(yt, other)
        ma, rm = errors(yt, other)
        delta = score-rr
        by_split = delta.mean(1)
        references[method] = rr.mean()
        rec = dict(code=code, reference=method, reference_r2=rr.mean(),
                   delta_r2=delta.mean(), sd_delta=by_split.std(ddof=1),
                   min_delta=by_split.min(), max_delta=by_split.max(),
                   split_wins=(by_split>0).sum(), model_wins=(delta>0).sum(),
                   mae=ma.mean(), rmse=rm.mean(), delta_mae=(mae-ma).mean(),
                   delta_rmse=(rmse-rm).mean())
        if method == "minimum":
            vr = r2(yv, z["minimum_validation_pred"])
            rec["validation_r2"] = vr.mean()
            rec["validation_wins_for_main"] = (r2(yv,z["validation_pred"]).mean(1)>vr.mean(1)).sum()
        details["comparisons"].append(rec)
    return references


def scale_selection(code, z, yt, yv, extra_scales, valid, score, details):
    # The main experiment supplies t=0.25. The sweep stores only the other scales.
    t = np.r_[0.25, extra_scales]
    order = t.argsort()
    t = t[order]
    v = np.concatenate((valid[None],r2(yv,z["sweep_validation_pred"])))[order].mean(2)
    s = np.concatenate((score[None],r2(yt,z["sweep_test_pred"])))[order].mean(2)
    for scale, val, test in zip(t, v, s):
        details["scales"].append(dict(code=code, t=scale, validation_r2=val.mean(),
                                      test_r2=test.mean()))
    pooled = v.mean(1).argmax()
    selected = s[v.argmax(0), np.arange(s.shape[1])].mean()
    details["selection"].append(dict(code=code, by_validation=t[pooled],
                                     test_at_choice=s[pooled].mean(), split_selected=selected))
    return selected


def evaluate(code, z, ids, keys, common, splits, seeds, scales, details):
    rows, y, tr, va, te = (z[k] for k in ("rows","labels","train","validation","test"))
    if len(np.unique(rows)) != len(y):
        raise ValueError(f"Unexpected task membership for {code}")
    for a, b, c in zip(tr, va, te, strict=True):
        np.testing.assert_array_equal(np.sort(np.r_[a,b,c]), np.arange(len(y)))
    yt, yv = y[te][:,None,:], y[va][:,None,:]
    p = z["test_pred"]
    score, valid = r2(yt,p), r2(yv,z["validation_pred"])
    mae, rmse = errors(yt,p)
    xp, xo = p-p.mean(-1,keepdims=True), yt-yt.mean(-1,keepdims=True)
    pearson = (xp*xo).sum(-1)**2 / ((xp*xp).sum(-1)*(xo*xo).sum(-1))
    for i, split in enumerate(splits):
        for j, seed in enumerate(seeds):
            details["models"].append(dict(code=code, split=split, seed=seed,
                validation_r2=valid[i,j], test_r2=score[i,j], mae=mae[i,j],
                rmse=rmse[i,j], pearson_r2=pearson[i,j]))

    def unseen(labels):
        return np.stack([~np.isin(labels[b], labels[a]) for a,b in zip(tr,te)])

    keep = unseen(np.array([s[:6] for s in ids[rows]]))
    exact = unseen(keys[rows])
    joint = np.isin(rows[te], common)
    prefix = restricted(y[te], p, keep)
    cross = np.isin(te, va)
    audit = dict(code=code, test_occurrences=te.size, cross_validation_occurrences=cross.sum(),
                 cross_validation_pct=100*cross.mean(), same_prefix_occurrences=(~keep).sum(),
                 change_pp=100*(prefix-score).mean(), excluded_rows=(~exact).sum(),
                 n_eligible=len(common), min_n=joint.sum(1).min(), max_n=joint.sum(1).max())
    if "ref_erph" in z:
        rr = restricted(y[te], z["ref_erph"], keep)
        audit.update(restricted_erph_r2=rr.mean(), restricted_gain_pp=100*(prefix-rr).mean(),
                     restricted_wins=((prefix-rr).mean(1)>0).sum())
    details["restrictions"].append(audit)
    refs = compare(code,z,yt,yv,score,mae,rmse,details)
    selected = np.nan
    if code.endswith("N"):
        selected = scale_selection(code,z,yt,yv,scales,valid,score,details)
    return dict(code=code, n=len(y), test_r2=score.mean(), split_sd=score.mean(1).std(ddof=1),
                mae=mae.mean(), rmse=rmse.mean(), erph_r2=refs.get("erph",np.nan),
                minimum_r2=refs["minimum"], common_r2=restricted(y[te],p,joint).mean(),
                exact_exclusion_r2=restricted(y[te],p,exact).mean(),
                prefix_exclusion_r2=prefix.mean(), split_selected_r2=selected)


def main(export):
    reference = pd.read_csv(DATA/"summary.csv",index_col="code")
    tasks = list(reference.index)
    groups = []
    for code in tasks:
        with np.load(TASKS/(code+".npz")) as z:
            groups.append(set(z["rows"]))
    pool = list(set.intersection(*groups))
    with np.load(DATA/"features.npz") as f:
        ids, splits, seeds, scales = (f[k] for k in ("ids","split_seeds","model_seeds","extra_scales"))
        x = np.column_stack((f["erph"], f["local"]))
    if x.shape != (5595,7290) or len(pool)!=3916 or len(set.union(*groups))!=len(ids):
        raise ValueError("Unexpected design matrix or screening sets")
    keys = np.array([sha256(v.tobytes()).hexdigest() for v in x])
    del x
    details = {k: [] for k in ("models","comparisons","restrictions","scales","selection")}
    rows = []
    for code in tasks:
        with np.load(TASKS/(code+".npz")) as z:
            rows.append(evaluate(code,z,ids,keys,pool,splits,seeds,scales,details))
    scores = pd.DataFrame(rows).set_index("code")
    np.testing.assert_allclose(scores.values,reference[scores.columns].values,
                               rtol=1e-11,atol=1e-14,equal_nan=True)
    cols = ["test_r2","common_r2","prefix_exclusion_r2"]
    print(scores[cols].to_string())
    print("Diffusion means")
    print(scores.loc[["DN","DO","IN","IO"],cols].mean().to_string())
    print(f"Verified {len(details['models'])} main fits across {len(rows)} tasks.")
    if export:
        export.mkdir(parents=True,exist_ok=False)
        for k, records in details.items():
            pd.DataFrame(records).to_csv(export/(k+".csv"), index=False)
        print("Detailed scores written to",export)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--export",type=Path,help="Write detailed tables into a new directory")
    main(parser.parse_args().export)
