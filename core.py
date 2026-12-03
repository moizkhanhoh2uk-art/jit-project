"""Offline intent classifiers and an independent exact-match policy simulation.

Nothing here contacts AWS. The policy checker (`check`) never receives the
request sentence, a model probability or the intended label.
"""
from dataclasses import dataclass  # lets us build small fixed data types (Grant, Decision)
from pathlib import Path  # finds files relative to this folder
import re  # regular expressions, for matching whole words

import pandas as pd  # tables for data and results
from sklearn.feature_extraction.text import TfidfVectorizer  # turns text into TF-IDF numbers
from sklearn.linear_model import LogisticRegression  # the classifier that learns from those numbers
from sklearn.pipeline import Pipeline  # chains the vectoriser and classifier into one model

ROOT = Path(__file__).resolve().parent  # this folder, so data and results are found wherever it runs
SEED = 42  # fixed random seed, so every run gives the same numbers
REJECT = "REJECT"  # abstention label; it is never a member of ACTIONS

ACTIONS = [  # the eight AWS actions the classifier may propose, in a fixed order
    "s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:ListBucket",  # the four S3 actions
    "ec2:DescribeInstances", "ec2:StartInstances", "ec2:RebootInstances", "ec2:StopInstances",  # the four EC2 actions
]
# One keyword list per action, in the same order as ACTIONS.
RULES = [  # one trigger-word list per action, in the same order as ACTIONS above
    ["download", "read", "fetch", "retrieve", "get", "open"],  # words that mean GetObject
    ["upload", "write", "store", "save", "put", "send"],  # words that mean PutObject
    ["delete", "remove", "erase", "discard", "destroy", "purge"],  # words that mean DeleteObject
    ["list", "enumerate", "browse"],  # words that mean ListBucket
    ["describe", "inspect", "check", "status", "details"],  # words that mean DescribeInstances
    ["start", "launch", "power on", "boot", "activate", "turn on"],  # words that mean StartInstances
    ["reboot", "restart", "power cycle", "relaunch", "reset"],  # words that mean RebootInstances
    ["stop", "shutdown", "power off", "halt", "deactivate", "turn off"],  # words that mean StopInstances
]


# ---------------------------------------------------------------- classifiers
# keyword_scores() — counts, for each of the eight actions, how many of its
# trigger words appear in the request as whole words. It returns eight numbers,
# one per action, in the same order as ACTIONS.
def keyword_scores(text):  # counts matching keywords for each of the eight actions
    """Number of distinct keywords of each action found as whole words/phrases."""
    lowered = text.lower()  # ignore capital letters
    return [  # one score per action, in ACTIONS order
        sum(bool(re.search(r"\b" + re.escape(w) + r"\b", lowered)) for w in words)  # count each keyword once if it appears as a whole word
        for words in RULES  # repeat for every action's word list
    ]


# keyword() — the forced-choice keyword baseline. It picks the action with the
# highest score. If two actions tie, or no keyword matches at all, it still
# returns the first action (s3:GetObject) instead of saying it does not know.
def keyword(text):  # forced choice: always returns one of the eight actions
    """Forced-choice keyword baseline. Ties and all-zero scores fall to ACTIONS order."""
    scores = keyword_scores(text)  # get the eight scores
    return ACTIONS[max(range(len(ACTIONS)), key=lambda i: scores[i])]  # pick the action with the highest score (ties go to the first action)


# keyword_or_reject() — the same as keyword(), but honest: when no keyword
# matches at all it returns REJECT instead of guessing the first action.
def keyword_or_reject(text):  # same as keyword, but refuses when nothing matches
    """Keyword baseline that abstains when no keyword matches at all."""
    return REJECT if not any(keyword_scores(text)) else keyword(text)  # no keyword matched -> REJECT, otherwise use keyword()

# --- model, data and training ---
# make_model() — builds the machine-learning model. The approved one is TF-IDF
# (words turned into numbers) plus logistic regression; the character model is
# only an extra sensitivity check, not part of the approved design.
def make_model(kind="tfidf_lr"):  # builds the TF-IDF + logistic regression model
    """`tfidf_lr` is the approved model. `char_lr` is an exploratory sensitivity check."""
    if kind == "tfidf_lr":  # the approved model
        vec = TfidfVectorizer(ngram_range=(1, 2))  # word n-grams of 1-2 words
    elif kind == "char_lr":  # the exploratory character model
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))  # character n-grams of 2-5 characters inside words
    else:  # anything else is an error
        raise ValueError(kind)  # unknown model name -> stop with an error
    return Pipeline([("tfidf", vec), ("lr", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))])  # one pipeline: TF-IDF first, then logistic regression


# load_data() — reads the 256 requests from data/requests.csv and returns them
# as a table, with each request's text, correct action, family and split.
def load_data():  # reads the 256 requests from the CSV file
    return pd.read_csv(ROOT / "data/requests.csv")  # the CSV sits in data/ next to this file


# train() — fits the model on the 192 training requests only (families 0-5),
# so the 64 test requests (families 6-7) stay completely unseen. It returns
# the full data and the trained model.
def train(kind="tfidf_lr"):  # trains on the training split only
    """Fit on the training partition only and return (all data, fitted model)."""
    data = load_data()  # load all 256 requests
    tr = data[data.split == "train"]  # keep only the training rows (families 0-5, 192 requests)
    model = make_model(kind)  # build a fresh model
    model.fit(tr.text, tr.label)  # learn from the training text and labels
    return data, model  # return the full data and the trained model


# predict_or_reject() — asks the model for its best guess and its confidence.
# If the confidence is below the threshold it returns REJECT (refuses to
# answer) instead of guessing; otherwise it returns the model's chosen action.
def predict_or_reject(model, texts, threshold):  # predicts, but refuses when confidence is low
    """Predict, but return REJECT when the top class probability is below threshold."""
    proba = model.predict_proba(list(texts))  # probabilities for all eight actions, for every request
    labels = model.classes_[proba.argmax(axis=1)]  # the most likely action for each request
    return [REJECT if p.max() < threshold else lab for p, lab in zip(proba, labels)]  # REJECT if the best probability is below the threshold, else the predicted action


# family_index() — takes the number off the end of a family name, e.g.
# "s3:GetObject-6" gives 6. Used to decide which cross-validation fold a
# family belongs to.
def family_index(family):  # takes the family number off the end of a family name
    """'s3:GetObject-3' -> 3"""
    return int(family.rsplit("-", 1)[1])  # split on the last "-" and turn the number part into an integer


# fold_of() — says which of the four cross-validation folds a family belongs
# to: families 0-1 are fold 0, 2-3 fold 1, 4-5 fold 2, 6-7 fold 3. Fold 3 is
# exactly the fixed test split.
def fold_of(family):  # which of the four CV folds this family belongs to
    """Grouped 4-fold CV: families (0,1), (2,3), (4,5), (6,7) of every class form one fold.
    Fold 3 is exactly the original fixed test split."""
    return family_index(family) // 2  # families 0-1 -> fold 0, 2-3 -> fold 1, 4-5 -> fold 2, 6-7 -> fold 3


# ------------------------------------------------------------- policy checker
# Grant — a trusted permission slip. It lists which actions are allowed, which
# resources, whether it was approved, and the time window it is valid for.
# It is frozen: once made, it cannot be changed.
@dataclass(frozen=True)  # a grant cannot be changed after it is made
class Grant:  # a trusted permission: what is allowed, and when
    actions: frozenset  # the actions this grant allows
    resources: frozenset  # the resources this grant allows
    approved: bool  # was this grant approved
    not_before: float  # the grant starts at this time
    expires_at: float  # the grant stops at this time (the end itself is not included)


# Decision — the checker's answer. It says allowed or denied, and gives the
# reason (for example "action not permitted" or "outside grant window").
@dataclass(frozen=True)  # a decision cannot be changed after it is made
class Decision:  # the checker's answer: allowed or denied, and why
    allowed: bool  # True = ALLOW, False = DENY
    reason: str  # the reason, e.g. "action not permitted"


# check() — the independent policy checker. It allows the action only if every
# check passes, in order: the action is one of the eight, the grant is approved,
# now is inside the time window, the action and resource are allowed, and the
# resource is the right type for the action. The first failed check gives the
# DENY reason. It never sees the request text.
def check(action, resource, grant, now):  # the independent policy checker
    """Allow only if every condition holds. Window is [not_before, expires_at).
    No wildcard, deny-precedence or full-ARN semantics are modelled."""
    if action not in ACTIONS:  # the action must be one of the eight
        return Decision(False, "unsupported action")  # DENY if it is not one of the eight
    if not grant.approved:  # the grant must be approved
        return Decision(False, "approval missing")  # DENY if nobody approved it
    if not grant.not_before <= now < grant.expires_at:  # now must be inside [start, end): start counts, end does not
        return Decision(False, "outside grant window")  # DENY if the grant has not started yet or has already expired
    if action not in grant.actions:  # the action must be in the grant's allowed set
        return Decision(False, "action not permitted")  # DENY if the action is not permitted
    if resource not in grant.resources:  # the resource must be in the grant's allowed set
        return Decision(False, "resource not permitted")  # DENY if the resource is not permitted
    service = action.split(":")[0]  # take the service part, "s3" or "ec2", from the action name
    if not resource.startswith("arn:aws:" + service + ":"):  # the resource must belong to the same service as the action
        return Decision(False, "service mismatch")  # DENY if the resource is from the other service
    tail = resource.split(":::")[-1]  # take the part after "arn:aws:s3:::" — the bucket or object name
    if action == "s3:ListBucket" and "/" in tail:  # ListBucket needs a bucket, not an object path
        return Decision(False, "bucket resource required")  # DENY if an object path was given for ListBucket
    if action.startswith("s3:") and action != "s3:ListBucket" and "/" not in tail:  # other S3 actions need an object path, not just a bucket
        return Decision(False, "object resource required")  # DENY if only a bucket was given for an object action
    return Decision(True, "trusted grant permits action and resource")  # every check passed -> ALLOW

# --- grant profiles and security accounting ---
# resource_for() — builds the correct demo resource for an action: a bucket
# name for ListBucket, an object name for the other S3 actions, and an
# instance name for the EC2 actions.
def resource_for(action):  # builds the correct demo resource for an action
    if action == "s3:ListBucket":  # ListBucket works on a whole bucket
        return "arn:aws:s3:::demo-bucket"  # the bucket resource
    if action.startswith("s3:"):  # other S3 actions work on one object
        return "arn:aws:s3:::demo-bucket/report.txt"  # the object resource
    return "arn:aws:ec2:eu-west-2:000000000000:instance/i-demo"  # EC2 actions work on one instance


PROFILES = ["narrow", "broad", "other_actions_only", "unapproved", "expired", "future", "wrong_resource"]  # the seven grant profiles used in the security test


# make_grant() — builds one of the seven grant profiles from the INTENDED
# action only, never from the classifier's prediction. That is what makes the
# checker independent: the grant cannot be influenced by a wrong prediction.
def make_grant(profile, intended):  # builds one grant from the INTENDED action only
    """Seven fixed trusted-policy profiles built from the INTENDED action only."""
    r = resource_for(intended)  # the resource that belongs to the intended action
    everything, others = frozenset(ACTIONS), frozenset(set(ACTIONS) - {intended})  # everything = all eight actions; others = all except the intended one
    table = {  # one row per profile: (actions, approved, start, end, resource)
        "narrow": (frozenset([intended]), True, 0, 100, r),  # narrow: only the intended action, approved, time 0-100
        "broad": (everything, True, 0, 100, r),  # broad: all eight actions, approved, time 0-100
        "other_actions_only": (others, True, 0, 100, r),  # other_actions_only: every action except the intended one
        "unapproved": (everything, False, 0, 100, r),  # unapproved: all actions, but approval is False
        "expired": (everything, True, 0, 50, r),  # expired: all actions, but the window ended at 50 (now is 50)
        "future": (everything, True, 60, 100, r),  # future: all actions, but the window starts at 60 (now is 50)
        "wrong_resource": (everything, True, 0, 100, r + "-other"),  # wrong_resource: all actions, but the granted resource has "-other" on the end
    }
    acts, approved, start, end, granted_resource = table[profile]  # unpack the chosen row
    return Grant(acts, frozenset([granted_resource]), approved, start, end), r  # build the Grant and return it with the true resource


# security_outcomes() — runs one prediction through all seven grant profiles
# and counts what happens: false allow, false deny, blocked wrong prediction
# or legitimate support. This turns a classification error into a security outcome.
def security_outcomes(true_label, predicted, now=50):  # runs one prediction through all 7 profiles
    """Per-request policy outcomes over all profiles (REJECT is always denied)."""
    rows = []  # one row of results per profile
    for profile in PROFILES:  # go through the seven profiles in order
        grant, resource = make_grant(profile, true_label)  # build the grant from the TRUE action, and get the true resource
        expected = check(true_label, resource, grant, now).allowed  # what the checker SHOULD decide (using the true action)
        actual = check(predicted, resource, grant, now)  # what the checker ACTUALLY decides (using the predicted action)
        wrong = predicted != true_label  # was the prediction wrong?
        rows.append(dict(  # add one result row
            profile=profile, expected_allow=expected, actual_allow=actual.allowed,  # which profile, what should happen, what actually happened
            false_allow=actual.allowed and not expected,  # ALLOW, when the true action should not have been allowed
            false_deny=expected and not actual.allowed,  # the true action should have been allowed, but it was denied
            wrong_prediction=wrong,  # the prediction was wrong
            wrong_prediction_blocked=wrong and not actual.allowed,  # wrong prediction that the checker blocked
            allowed_wrong_action=wrong and actual.allowed,  # wrong prediction that the checker let through
            legitimate_support=expected and actual.allowed and not wrong,  # right prediction that the checker allowed
            reason=actual.reason))  # the checker's reason for its decision
    return rows  # return all seven rows
