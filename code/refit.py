"""Rebuild one fitted predictor using the archived feature matrix and split."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parents[1] / "data"

def run(code, split, seed, erph=False):
    with np.load(DATA / "features.npz") as features, np.load(DATA / "tasks" / (code+".npz")) as z:
        rows = z["rows"]
        x = features["erph"][rows]
        if erph:
            if "ref_erph" not in z:
                raise ValueError("Matched ERPH predictions are available for HN, HO, IN and IO.")
        else:
            x = np.column_stack((x, features["local"][rows]))
        i = list(features["split_seeds"]).index(split)
        j = list(features["model_seeds"]).index(seed)
        train, val, test = (z[k][i] for k in ("train", "validation", "test"))
        y = z["labels"]
        expected = z["ref_erph" if erph else "test_pred"][i,j]
    xs = StandardScaler(copy=False)
    xt = np.asfortranarray(xs.fit_transform(x[train]))
    xh = xs.transform(x[np.r_[val,test]])
    ys = StandardScaler()
    yt = ys.fit_transform(y[train,None]).ravel()
    reg = GradientBoostingRegressor(loss="squared_error", learning_rate=.005,
            n_estimators=10000, max_depth=7, min_samples_leaf=1, min_samples_split=2,
            subsample=.5, max_features="sqrt", random_state=seed).fit(xt,yt)
    pred = ys.inverse_transform(reg.predict(xh)[:,None]).ravel()[len(val):]
    print(code, "split",split,"model seed",seed,"input width",x.shape[1])
    print("Test R2",r2_score(y[test],pred),"archived",r2_score(y[test],expected))
    print("Maximum absolute prediction difference",np.max(np.abs(pred-expected)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("code",choices="HN HO UN UO DN DO IN IO".split())
    ap.add_argument("--split",type=int,choices=range(23,33),default=23)
    ap.add_argument("--seed",type=int,choices=range(13,23),default=13)
    ap.add_argument("--erph",action="store_true")
    run(**vars(ap.parse_args()))
