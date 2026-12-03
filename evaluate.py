"""Reproducible experiments. Run: python evaluate.py   (regenerates everything in results/)."""
import hashlib  # fingerprints files, so we can prove the dataset never changed
import importlib.metadata  # reads the installed version of each package
import json  # reads and writes JSON files (challenges, environment record)
import platform  # tells us the Python version on this machine

import matplotlib  # draws the charts
matplotlib.use("Agg")  # draw without opening a window (works on a server too)
import matplotlib.pyplot as plt  # the chart-drawing tools
import numpy as np  # numbers, random draws and percentiles
import pandas as pd  # tables of data and results
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,  # ready-made scores and charts
                             precision_recall_fscore_support)  # precision, recall and F1 per action

import core  # our own code: classifiers, checker and profiles
from core import ACTIONS, REJECT, ROOT, SEED  # the eight actions, the REJECT label, the folder, the seed

OUT = ROOT / "results"  # every result file goes in the results/ folder
N_BOOT, N_PERM = 2000, 200  # 2000 bootstrap resamples, 200 permutation shuffles
THRESHOLDS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]  # the abstention thresholds we test

# --- scoring helpers ---
# metrics() — turns a set of true labels and predictions into one row of
# scores: accuracy, macro precision, macro recall, macro F1 and the count.
def metrics(y, p):  # one row of scores: accuracy and macro precision/recall/F1
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=ACTIONS, average="macro", zero_division=0)  # macro average across the eight actions; 0 if an action is never predicted
    return dict(accuracy=accuracy_score(y, p), macro_precision=pr, macro_recall=rc, macro_f1=f1, n=len(y))  # pack the four scores and the count into one row


# cluster_bootstrap() — builds confidence intervals by resampling whole phrase
# families (not single requests), so the interval respects the family structure
# of the data instead of pretending the 256 requests are independent.
def cluster_bootstrap(df, cols, rng):  # confidence intervals by resampling whole families
    """Resample whole phrase families (the independent unit), not individual rows."""
    fam = df.groupby("family")[cols].sum()  # add up the scores inside each family
    n = df.groupby("family").size().to_numpy()  # how many requests each family has
    vals = fam.to_numpy(dtype=float)  # the family totals as numbers
    idx = rng.integers(0, len(fam), size=(N_BOOT, len(fam)))  # pick 2000 random samples of families, with replacement
    return vals[idx].sum(axis=1) / n[idx].sum(axis=1, keepdims=True)  # (N_BOOT, len(cols)) accuracies


# ci() — takes a list of numbers and returns the middle 95% of them (the 2.5th
# to 97.5th percentiles) as a confidence interval.
def ci(x):  # the middle 95% of a list of numbers
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))  # the 2.5th and 97.5th percentiles


# confusion_png() — draws one confusion-matrix picture (true action against
# predicted action) and saves it as a PNG in results/, so the report can show it.
def confusion_png(y, p, name, title):  # draws and saves one confusion-matrix picture
    cm = confusion_matrix(y, p, labels=ACTIONS)  # count true vs predicted for every pair of actions
    fig, ax = plt.subplots(figsize=(10, 9))  # a new picture, 10 by 9 inches
    ConfusionMatrixDisplay(cm, display_labels=[a.split(":")[1] for a in ACTIONS]).plot(  # draw the matrix with short action names
        ax=ax, xticks_rotation=60, colorbar=False)  # tilt the labels so they fit, no colour bar
    ax.set_title(title)  # title on top of the picture
    fig.tight_layout()  # tidy the spacing
    fig.savefig(OUT / (name + "_confusion.png"), dpi=140)  # save it in results/
    plt.close(fig)  # free the memory

# --- grouped cross-validation ---
# grouped_cv() — grouped 4-fold cross-validation. It trains on three folds and
# tests on the fourth, rotating so every family is tested once, and no family
# ever appears in both the training and test parts of a fold.
def grouped_cv(data, kind):  # out-of-fold predictions for grouped cross-validation
    """Out-of-fold predictions + max probabilities; every row is predicted by a model that never saw its family."""
    data = data.copy()  # work on a copy, so the original table is untouched
    data["fold"] = data.family.map(core.fold_of)  # give every request its fold number (0-3)
    pred, conf = pd.Series(index=data.index, dtype=object), pd.Series(index=data.index, dtype=float)  # empty columns to fill in
    for k in sorted(data.fold.unique()):  # one round per fold: 0, 1, 2, 3
        tr, te = data[data.fold != k], data[data.fold == k]  # train on the other three folds, test on this one
        m = core.make_model(kind).fit(tr.text, tr.label)  # train a fresh model
        proba = m.predict_proba(te.text)  # probabilities for the test requests
        pred[te.index] = m.classes_[proba.argmax(axis=1)]  # the most likely action for each test request
        conf[te.index] = proba.max(axis=1)  # the confidence of each prediction
    return data.assign(pred=pred, conf=conf)  # return the data with predictions and confidences added

# --- running the experiment ---
# main() — runs the whole experiment step by step: fixed split, grouped CV,
# paired difference, lexicon coverage, security counts, abstention and the
# permutation test, then writes every table and chart into results/.
def main():  # runs the whole experiment, step by step
    OUT.mkdir(exist_ok=True)  # create results/ if it is not there yet
    rng = np.random.default_rng(SEED)  # random numbers from seed 42, so the bootstrap is repeatable
    data, model = core.train()  # train the approved model on the training split
    test = data[data.split == "test"].copy()  # the 64 held-out test requests
    train_df = data[data.split == "train"]  # the 192 training requests

    # ---- 1. approved fixed-split comparison (identical protocol to the supervisor draft) ----
    majority = train_df.label.value_counts().sort_index().index[0]  # the first label alphabetically (training is balanced, so there is no real majority)
    methods = {  # the three methods we compare on the fixed split
        "Keyword": [core.keyword(t) for t in test.text],  # keyword prediction for every test request
        "TFIDF_LR": list(model.predict(test.text)),  # TF-IDF prediction for every test request
        "Majority_baseline": [majority] * len(test),  # the same label for every request (the chance baseline)
    }
    rows, preds, sec, chal = [], [], [], []  # four empty lists to collect the results
    for name, yp in methods.items():  # one round per method
        rows.append(dict(method=name, **metrics(test.label, yp)))  # score this method and save the row
        if name != "Majority_baseline":  # no picture for the baseline
            confusion_png(test.label, yp, name, name + " held out requests")  # draw and save its confusion matrix
        for (_, r), p in zip(test.iterrows(), yp):  # one round per test request
            preds.append(dict(method=name, id=r.id, text=r.text, true_action=r.label, predicted_action=p, correct=p == r.label))  # save this prediction
            if name != "Majority_baseline":  # no security cases for the baseline
                for o in core.security_outcomes(r.label, p):  # run this prediction through all seven profiles
                    sec.append(dict(method=name, id=r.id, true_action=r.label, predicted_action=p, **o))  # save one security row per profile
    for name, fn in [("Keyword", core.keyword), ("TFIDF_LR", lambda t: model.predict([t])[0])]:  # one round per method, for the challenge cases
        for case in json.loads((ROOT / "data/challenges.json").read_text()):  # read the 12 challenge cases
            p = fn(case["text"]); intended = case["intended_actions"]  # predict, and read what the case intended
            chal.append(dict(method=name, **case, predicted_action=p,  # save the case with its prediction
                             single_action_suitable=len(intended) == 1 and p == intended[0]))  # suitable only if exactly one action was intended and it matches
    pd.DataFrame(rows).to_csv(OUT / "classification_metrics.csv", index=False)  # save the scores table
    pd.DataFrame(preds).to_csv(OUT / "predictions.csv", index=False)  # save every prediction
    sec = pd.DataFrame(sec); sec.to_csv(OUT / "security_cases.csv", index=False)  # save every security case
    cols = ["false_allow", "false_deny", "wrong_prediction", "wrong_prediction_blocked", "allowed_wrong_action", "legitimate_support"]  # the six security counts
    summary = sec.groupby("method")[cols].sum(); summary.to_csv(OUT / "security_summary.csv")  # add the counts up per method and save them
    pd.DataFrame(chal).to_json(OUT / "challenge_results.json", orient="records", indent=2)  # save the challenge results as JSON

    # ---- 2. robustness: grouped 4-fold CV over ALL 64 phrase families + cluster bootstrap ----
    cv_rows, cv_pred = [], []  # empty lists for the CV scores and predictions
    kw_pred = data.assign(pred=[core.keyword(t) for t in data.text], conf=np.nan)  # keyword prediction for all 256 requests (no confidence, so NaN)
    oof = {"Keyword": kw_pred, "TFIDF_LR": grouped_cv(data, "tfidf_lr"), "CHAR_LR_exploratory": grouped_cv(data, "char_lr")}  # out-of-fold predictions for all three methods
    corr = {}  # will hold the three result tables
    for name, d in oof.items():  # one round per method
        d = d.assign(correct=(d.pred == d.label).astype(int)); corr[name] = d  # mark each prediction right (1) or wrong (0) and store the table
        lo, hi = ci(cluster_bootstrap(d, ["correct"], rng)[:, 0])  # 95% confidence interval for this method's accuracy
        per_fold = d.groupby(d.family.map(core.fold_of)).correct.mean().round(4).tolist()  # accuracy on each of the four folds
        cv_rows.append(dict(method=name, **metrics(d.label, d.pred), acc_ci95_low=lo, acc_ci95_high=hi,  # score the method and add its interval
                            families=d.family.nunique(), per_fold_accuracy=str(per_fold)))  # how many families, and the per-fold scores
        cv_pred.append(d.assign(method=name)[["method", "id", "family", "label", "pred", "conf", "correct"]])  # keep the columns we need
    pd.DataFrame(cv_rows).to_csv(OUT / "cv_metrics.csv", index=False)  # save the CV scores
    pd.concat(cv_pred).to_csv(OUT / "cv_predictions.csv", index=False)  # save every CV prediction

    # paired difference TF-IDF minus Keyword, resampling the same families (CV and fixed split)
    paired = []  # empty list for the paired-difference rows
    for scope, sel in [("grouped_cv_64_families", lambda d: d), ("fixed_split_16_families", lambda d: d[d.split == "test"])]:  # first all families, then only the test families
        a, b = sel(corr["TFIDF_LR"]), sel(corr["Keyword"])  # the two methods' tables for this scope
        both = a[["id", "family", "correct"]].merge(b[["id", "correct"]], on="id", suffixes=("_tf", "_kw"))  # join them side by side on the request id
        both["diff"] = both.correct_tf - both.correct_kw  # +1 if TF-IDF was right and keyword wrong, -1 the other way, 0 if they agree
        diffs = cluster_bootstrap(both, ["diff"], np.random.default_rng(SEED))[:, 0]  # bootstrap the average difference over families
        lo, hi = ci(diffs)  # 95% confidence interval for the difference
        paired.append(dict(scope=scope, tfidf_minus_keyword=both["diff"].mean(), ci95_low=lo, ci95_high=hi))  # save the row
    pd.DataFrame(paired).to_csv(OUT / "paired_difference.csv", index=False)  # save the paired differences

    # label-permutation test: is grouped-CV accuracy better than chance-by-construction?
    obs = float(corr["TFIDF_LR"].correct.mean()); perm_acc = []  # the real CV accuracy, and an empty list for the shuffled ones
    for _ in range(N_PERM):  # repeat 200 times
        shuffled = data.assign(label=rng.permutation(data.label.to_numpy()))  # shuffle the labels, so the model learns from noise
        d = grouped_cv(shuffled, "tfidf_lr"); perm_acc.append(float((d.pred == d.label).mean()))  # CV accuracy on the shuffled labels
    (OUT / "permutation_test.json").write_text(json.dumps(dict(  # save the test as JSON
        observed_cv_accuracy=obs, permutations=N_PERM, permuted_mean=float(np.mean(perm_acc)),  # real accuracy, 200 shuffles, their average
        permuted_max=float(np.max(perm_acc)), p_value=float((1 + sum(a >= obs for a in perm_acc)) / (N_PERM + 1))), indent=2))  # best shuffled accuracy, and the p-value

    # ---- 3. why does the keyword baseline fail? lexicon coverage (out-of-vocabulary) ----
    cov = []  # empty list for the coverage rows
    for scope, d in [("train", data[data.split == "train"]), ("test", test), ("all_256_cv", data)]:  # training, test, and all requests
        hit = d.text.map(lambda t: any(core.keyword_scores(t)))  # True if at least one keyword matched
        acc_all = np.mean([core.keyword(t) == l for t, l in zip(d.text, d.label)])  # keyword accuracy on all of these requests
        acc_cov = np.mean([core.keyword(t) == l for t, l in zip(d.text[hit], d.label[hit])]) if hit.any() else np.nan  # accuracy only where a keyword matched (NaN if none matched)
        cov.append(dict(scope=scope, n=len(d), lexicon_coverage=hit.mean(), forced_accuracy=acc_all, accuracy_when_covered=acc_cov))  # save the row
    pd.DataFrame(cov).to_csv(OUT / "keyword_coverage.csv", index=False)  # save the coverage table

    # ---- 4. extension (needs supervisor approval): abstention on low-confidence predictions ----
    ab, ab_sec = [], []  # empty lists for the abstention curve and the abstention security table
    for t in THRESHOLDS:  # one round per threshold: 0.0, 0.2, ... 0.7
        d = corr["TFIDF_LR"]; kept = d.conf >= t  # the CV predictions, and which ones are confident enough to answer
        ab.append(dict(threshold=t, coverage=kept.mean(), accuracy_on_answered=d.correct[kept].mean() if kept.any() else np.nan))  # coverage and accuracy on the answered ones
        p = core.predict_or_reject(model, test.text, t)  # fixed-split predictions with REJECT below this threshold
        s = pd.DataFrame([o for (_, r), pr in zip(test.iterrows(), p) for o in core.security_outcomes(r.label, pr)])  # security outcomes for every rejected/answered prediction
        ab_sec.append(dict(threshold=t, rejected=sum(x == REJECT for x in p), **s[cols].sum().to_dict()))  # how many rejected, plus the summed security counts
    pd.DataFrame(ab).to_csv(OUT / "abstention_curve.csv", index=False)  # save the abstention curve
    pd.DataFrame(ab_sec).to_csv(OUT / "abstention_security.csv", index=False)  # save the abstention security table
    fig, ax = plt.subplots(figsize=(6, 4)); a = pd.DataFrame(ab)  # a new picture for the abstention curve
    ax.plot(a.coverage, a.accuracy_on_answered, "o-"); ax.set_xlabel("Coverage (fraction answered)")  # dots joined by a line; label the x-axis
    ax.set_ylabel("Accuracy on answered"); ax.set_title("TF-IDF LR abstention curve (grouped CV)"); fig.tight_layout()  # label the y-axis, title it, tidy it
    fig.savefig(OUT / "abstention_curve.png", dpi=140); plt.close(fig)  # save the picture and free the memory

    versions = {k: importlib.metadata.version(k) for k in ["scikit-learn", "pandas", "numpy", "matplotlib", "pytest"]}  # the version of each package used
    try: versions["streamlit"] = importlib.metadata.version("streamlit")  # add the Streamlit version too
    except importlib.metadata.PackageNotFoundError: versions["streamlit"] = "not installed in this run"  # or record that it was not installed
    (OUT / "environment.json").write_text(json.dumps(dict(  # save the environment record as JSON
        python=platform.python_version(), packages=versions, seed=SEED, bootstrap=N_BOOT, permutations=N_PERM,  # Python version, packages, seed, 2000 bootstraps, 200 permutations
        dataset_sha256=hashlib.sha256((ROOT / "data/requests.csv").read_bytes()).hexdigest()), indent=2))  # fingerprint of the dataset file
    for f in ["classification_metrics", "cv_metrics", "paired_difference", "keyword_coverage", "abstention_curve", "abstention_security"]:  # the six tables to print
        print("\n==", f); print(pd.read_csv(OUT / (f + ".csv")).round(4).to_string(index=False))  # print each table with 4 decimal places
    print("\n==", "security_summary"); print(summary.to_string()); print((OUT / "permutation_test.json").read_text())  # print the security summary and the permutation test


if __name__ == "__main__":  # only run main() when this file is run directly, not when it is imported
    main()  # run the whole experiment
