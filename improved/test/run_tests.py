"""Tests of the chain on made-up records, against the generator's answer key, and planted errors that must fail.

    python3 test/run_tests.py <inputs folder> <key folder> <checks file>

The key is written by test/make_fake.py by construction. code/ never reads it. No number of the paper is used here: the paper's data are
private, so no printed target can be checked.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))
import pipeline  # noqa: E402
import similarity  # noqa: E402

LINES = []


def check(name, ok, detail):
    LINES.append(f"{'PASSED' if ok else 'FAILED'}\t{name}\t{detail}")
    print(LINES[-1])
    return ok


def against_key(inputs, key, cfg, embedder="standin"):
    """Runs the chain and returns (problems, summary, pairs). Empty problems = agrees with the key."""
    kp = pd.read_csv(os.path.join(key, "pairs.csv"), dtype=str)
    ks = pd.read_csv(os.path.join(key, "session_seconds.csv"), dtype={"session_id": str}).set_index("session_id")
    summary, p, counts = pipeline.run(inputs, cfg, embedder)
    probs = []
    got = set(zip(p["c_session"], p["s_session"]))
    want = set(zip(kp["c_session"], kp["s_session"]))
    if cfg.N_PAIRS >= len(want) and cfg.N_USERS >= counts["dual_product_users"]:
        if got != want:
            probs.append(f"pairs: {len(got - want)} not in key, {len(want - got)} of key missing")
    elif not got <= want:
        probs.append(f"pairs: {len(got - want)} sampled pairs not in key")
    for side in ("c", "s"):
        k = ks.reindex(p[f"{side}_session"])
        diff = np.abs(p[f"{side}_sec"].to_numpy() - k["seconds"].to_numpy())
        tol = 0.002 * k["n_turns"].to_numpy() + 0.002  # the files keep milliseconds
        if np.isnan(diff).any() or (diff > tol).any():
            probs.append(f"{side} seconds: {int(np.nansum(diff > tol)) + int(np.isnan(diff).sum())} sessions differ from key (max {np.nanmax(diff):.3f} s)")
        if (p[f"{side}_n_turns"].to_numpy() != k["n_turns"].to_numpy()).any():
            probs.append(f"{side} turns differ from key")
    kc = ks.reindex(p["c_session"])["seconds"].mean()
    kss = ks.reindex(p["s_session"])["seconds"].mean()
    if abs(summary["ratio_of_means"] - kc / kss) > 1e-6 * kc / kss:
        probs.append(f"ratio {summary['ratio_of_means']:.6f} vs key {kc / kss:.6f}")
    return probs, summary, p, counts, (kc, kss)


def unit_tests():
    cfg = pipeline.Settings.default()
    # strict threshold and one-to-one greedy
    sim = np.array([[0.995, 0.999], [0.999, 0.990]])
    out = pipeline.greedy_match(sim, np.array([1.0, 2.0]), np.array([1.0, 2.0]), cfg)
    check("unit: greedy one-to-one, global order", sorted((i, j) for i, j, _ in out) == [(0, 1), (1, 0)], str(out))
    sim = np.array([[0.990, 0.5]])
    check("unit: similarity of exactly 0.99 is not kept (> 0.99)", pipeline.greedy_match(sim, np.array([1.0]), np.array([1.0, 2.0]), cfg) == [], "")
    # global vs computer-first differ on this matrix: Computer 0 (earlier) prefers S0 at 0.995; Computer 1 has S0 at 0.999 only
    sim = np.array([[0.995, 0.993], [0.999, 0.2]])
    g = sorted((i, j) for i, j, _ in pipeline.greedy_match(sim, np.array([1.0, 2.0]), np.array([1.0, 2.0]), cfg))
    cf = sorted((i, j) for i, j, _ in pipeline.greedy_match(sim, np.array([1.0, 2.0]), np.array([1.0, 2.0]),
                                                             pipeline.Settings.default(MATCH_ORDER="computer_first")))
    check("unit: switch MATCH_ORDER changes the pairs on a built case", g == [(0, 1), (1, 0)] and cf == [(0, 0)], f"global {g}, computer_first {cf}")
    # stand-in: formatting differences give 1, one changed word gives less than 0.99
    v = similarity.standin_vectors(["alpha beta gamma delta epsilon zeta eta", "Alpha  beta\ngamma delta epsilon zeta eta?",
                                    "alpha beta gamma delta epsilon zeta theta"])
    s = similarity.cosine_matrix(v, v)
    check("unit: stand-in similarity, formatting vs one word", s[0, 1] > 0.999999 and s[0, 2] < 0.99, f"{s[0, 1]:.6f}, {s[0, 2]:.6f}")
    # window: both end days included
    t = pd.DataFrame({"turn_index": [1, 1, 1, 1], "submitted_at": pd.to_datetime(
        ["2026-02-26T23:59:59Z", "2026-02-27T00:00:00Z", "2026-05-27T23:59:59Z", "2026-05-28T00:00:00Z"], utc=True)})
    check("unit: window keeps 27 Feb and 27 May, drops 26 Feb and 28 May", list(pipeline.initial_queries(t, cfg).index) == [1, 2], "")


def main():
    inputs, key, out = sys.argv[1:4]
    unit_tests()
    cfg = pipeline.Settings.default()
    probs, summ, p, counts, (kc, ks) = against_key(inputs, key, cfg)
    check("chain agrees with the answer key (pairs, seconds, turns, ratio)", not probs,
          f"ratio ours {summ['ratio_of_means']:.6f} vs key {kc / ks:.6f}; pairs {len(p)}; " + "; ".join(probs))
    check("Computer seconds capped at 3 hours", (p["c_sec"] <= 3 * 3600 + 1e-9).all() and (p["c_sec_uncapped"] > 3 * 3600).any(),
          f"pairs above cap before capping: {(p['c_sec_uncapped'] > 3 * 3600).sum()}")
    # sampling of users and pairs
    cfg_s = pipeline.Settings.default(N_PAIRS=500)
    probs_s, _, ps, cs, _ = against_key(inputs, key, cfg_s)
    check("sample of 500 pairs: 500 distinct pairs, all in key, several per user possible",
          not probs_s and len(ps) == 500 and ps[["c_session", "s_session"]].drop_duplicates().shape[0] == 500
          and ps["user_id"].value_counts().max() > 1, f"{len(ps)} pairs, max per user {ps['user_id'].value_counts().max()}")
    cfg_u = pipeline.Settings.default(N_USERS=200)
    probs_u, _, pu, cu, _ = against_key(inputs, key, cfg_u)
    check("sample of 200 users: 200 users drawn, pairs only from them, all in key", not probs_u and cu["users_sampled"] == 200
          and pu["user_id"].nunique() <= 200, f"users {cu['users_sampled']}, users with pairs {pu['user_id'].nunique()}")

    # planted errors: each must make the key check fail
    planted = []
    orig = {n: getattr(pipeline, n) for n in ("computer_side", "last_response", "session_times", "summarise", "initial_queries")}

    def no_do_filter(init, turns, users, c):
        return init[(init["product"] == "computer") & init["user_id"].isin(users)]
    planted.append(("wrong filter: no do-tool filter", {}, ("computer_side", no_do_filter)))

    def first_response(resp):
        return resp.groupby(["session_id", "turn_index"], as_index=False)["response_end_at"].min()
    planted.append(("wrong aggregation: first response ends the turn", {}, ("last_response", first_response)))

    def cap_per_turn(turns, resp, sessions, c):
        g = orig["session_times"](turns, resp, sessions, c.__class__({**c, "COMPUTER_CAP_SECONDS": None}))
        t = turns[turns["session_id"].isin(sessions)].merge(pipeline.last_response(resp), on=["session_id", "turn_index"], how="left")
        start = t["submitted_at"].where(t["product"] == "computer", t["received_at"]).fillna(t["submitted_at"])
        t["sec"] = (t["response_end_at"] - start).dt.total_seconds()
        t.loc[t["product"] == "computer", "sec"] = t.loc[t["product"] == "computer", "sec"].clip(upper=3 * 3600)
        g["sec"] = t.groupby("session_id")["sec"].sum()
        return g
    planted.append(("wrong aggregation: cap each turn, not the session", {}, ("session_times", cap_per_turn)))

    def merge_turn_only(turns, resp, sessions, c):
        t = turns[turns["session_id"].isin(sessions)].copy()
        last = resp.groupby("turn_index", as_index=False)["response_end_at"].max()
        t = t.merge(last, on="turn_index", how="left")
        start = t["submitted_at"].where(t["product"] == "computer", t["received_at"]).fillna(t["submitted_at"])
        t["sec"] = (t["response_end_at"] - start).dt.total_seconds()
        g = t.groupby("session_id").agg(product=("product", "first"), sec=("sec", "sum"), n_turns=("turn_index", "size"),
                                        any_missing=("sec", lambda x: x.isna().any()), n_negative=("sec", lambda x: int((x < 0).sum())))
        g["sec_uncapped"] = g["sec"]
        g.loc[g["product"] == "computer", "sec"] = g.loc[g["product"] == "computer", "sec"].clip(upper=3 * 3600)
        return g
    planted.append(("wrong merge key: responses joined on turn number only", {}, ("session_times", merge_turn_only)))
    planted.append(("wrong filter: no limit of 100 recent Search queries", {"MAX_SEARCH_QUERIES": None}, None))
    planted.append(("wrong filter: similarity threshold 0.95", {"SIM_THRESHOLD": 0.95}, None))

    def window_end_excluded(turns, c):
        init = orig["initial_queries"](turns, c)
        return init[init["submitted_at"] < pd.Timestamp(c.WINDOW_END, tz="UTC")]
    planted.append(("wrong filter: last day of the window left out", {}, ("initial_queries", window_end_excluded)))

    def mean_of_ratios(p, c):
        s = orig["summarise"](p, c)
        s["ratio_of_means"] = s["diag_mean_of_pair_ratios"]
        return s
    planted.append(("wrong aggregation: mean of pair ratios for the main ratio", {}, ("summarise", mean_of_ratios)))

    for name, over, patch in planted:
        if patch:
            setattr(pipeline, patch[0], patch[1])
        try:
            pr, s, *_ = against_key(inputs, key, pipeline.Settings.default(**over))
            caught = bool(pr)
            detail = "; ".join(pr) if pr else "NOT CAUGHT"
        except Exception as e:  # a crash also stops the wrong chain
            caught, detail = True, f"stopped with {type(e).__name__}"
        finally:
            for n, f in orig.items():
                setattr(pipeline, n, f)
        check(f"planted error must fail: {name}", caught, detail)

    # diagnostics, not errors: the other readings of open choices (not part of PASSED/FAILED)
    for name, over in (("DO_TOOL_SCOPE=session", {"DO_TOOL_SCOPE": "session"}), ("MATCH_ORDER=computer_first", {"MATCH_ORDER": "computer_first"}),
                       ("MISSING_RESPONSE=drop_session", {"MISSING_RESPONSE": "drop_session"})):
        pr, s, pp, cc, _ = against_key(inputs, key, pipeline.Settings.default(**over))
        LINES.append(f"DIAGNOSTIC\t{name}\tpairs {len(pp)}, ratio {s['ratio_of_means']:.4f}; against key: {'; '.join(pr) or 'same'}")
        print(LINES[-1])

    with open(out, "w") as f:
        f.write("result\tcheck\tdetail\n" + "\n".join(LINES) + "\n")
    n_fail = sum(l.startswith("FAILED") for l in LINES)
    print(f"{sum(l.startswith('PASSED') for l in LINES)} passed, {n_fail} failed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
