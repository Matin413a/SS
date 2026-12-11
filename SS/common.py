"""Shared setup for the experiment scripts (data split, tuned hyper-parameters, model builders)."""
import os, pickle
import numpy as np
from recsys.data import Dataset, user_split, to_pref, binarise
from recsys.models import *
from recsys.evaluate import *
from recsys.twotower import TwoTower

OUT = "results"


def load_cache(name):
    return pickle.load(open(f"{OUT}/cache/{name}.pkl", "rb"))


def tuned():
    best = load_cache("classic")["best"]
    bw = load_cache("hybrid")["best"]
    tts = [load_cache(f"tt{i}") for i in range(5)]
    bt = max(tts, key=lambda r: r["val_ndcg"])
    return best, bw, bt["cfg"], max(bt["best_epoch"], 2)


def build_classic(train_pref, tags, friends, best, bw):
    mods = {}
    mods["Popularity"] = Popularity().fit(train_pref)
    mods["Co-listened (heuristic)"] = CoListened(best["colisten"]).fit(train_pref)
    mods["Content-based (tags)"] = ContentBased().fit(train_pref, tags=tags)
    mods["User-based kNN"] = UserKNN(*best["userknn"]).fit(train_pref)
    mods["Item-based kNN"] = ItemKNN(*best["itemknn"]).fit(train_pref)
    mods["Hybrid (classic)"] = Hybrid([mods["Item-based kNN"], mods["Content-based (tags)"], mods["User-based kNN"]], bw, "Hybrid (classic)")
    return mods
