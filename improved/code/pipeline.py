"""From session records to the matched comparison of machine time, Computer against Search.

Written from the paper (arXiv 2606.07489 v2): Section 4 p.12, Section 6.1 p.15-16, Section 6.2 p.16 with footnotes 4 to 6, Figure 4 p.17.
The authors' records are private; this code has run on made-up files only.
"""
import os
import sys

import numpy as np
import pandas as pd

import similarity

TURN_COLS = ["user_id", "product", "session_id", "turn_index", "query_text", "submitted_at", "received_at", "tools", "domain"]
RESP_COLS = ["session_id", "turn_index", "response_index", "response_end_at"]


class Settings(dict):
    """The switches of settings.py as a dict, so a run or a test can change one without editing the file."""
    __getattr__ = dict.__getitem__

    @classmethod
    def default(cls, **over):
        import settings as s
        d = {k: getattr(s, k) for k in dir(s) if k.isupper()}
        unknown = set(over) - set(d)
        if unknown:
            raise KeyError(f"unknown settings: {sorted(unknown)}")
        d.update(over)
        return cls(d)


# ---------- reading ----------

def load(folder):
    paths = {n: os.path.join(folder, n) for n in ("turns.csv", "responses.csv")}
    for n, p in paths.items():
        if not os.path.exists(p):
            sys.exit(f"STOP: input file missing: {n} (expected in the inputs folder given as argument)")
    turns = pd.read_csv(paths["turns.csv"], dtype={"user_id": str, "session_id": str, "query_text": str, "tools": str,
                                                   "domain": str, "product": str}, keep_default_na=False, na_values=[""])
    resp = pd.read_csv(paths["responses.csv"], dtype={"session_id": str})
    for name, df, cols in (("turns.csv", turns, TURN_COLS), ("responses.csv", resp, RESP_COLS)):
        miss = [c for c in cols if c not in df.columns]
        if miss:
            sys.exit(f"STOP: {name} lacks columns {miss}")
    for c in ("submitted_at", "received_at"):
        turns[c] = pd.to_datetime(turns[c], utc=True, errors="raise")
    resp["response_end_at"] = pd.to_datetime(resp["response_end_at"], utc=True, errors="raise")
    turns["turn_index"] = turns["turn_index"].astype(int)
    resp["turn_index"] = resp["turn_index"].astype(int)
    bad = set(turns["product"].unique()) - {"computer", "search"}
    if bad:
        sys.exit(f"STOP: unknown product values {sorted(bad)}")
    return turns, resp


# ---------- steps ----------

def initial_queries(turns, cfg):
    """Step 1. Initial queries (first message of a session) submitted inside the window (Section 6.1 p.15)."""
    start = pd.Timestamp(cfg.WINDOW_START, tz="UTC")
    end = pd.Timestamp(cfg.WINDOW_END, tz="UTC") + pd.Timedelta(days=1)  # both days included
    init = turns[turns["turn_index"] == 1]
    return init[(init["submitted_at"] >= start) & (init["submitted_at"] < end)].copy()


def sample_users(init, cfg):
    """Step 2. Dual-product users, then a random draw of N_USERS of them (Section 4 p.12; Section 6.1 p.15)."""
    by = init.groupby("user_id")["product"].agg(lambda s: set(s))
    dual = sorted(u for u, p in by.items() if {"computer", "search"} <= p)
    if len(dual) <= cfg.N_USERS:
        return dual, len(dual)
    rng = np.random.default_rng(cfg.SEED_USERS)
    return sorted(rng.choice(np.array(dual, dtype=object), size=cfg.N_USERS, replace=False).tolist()), len(dual)


def has_do_tool(tools_cell, do_tools):
    if not isinstance(tools_cell, str) or not tools_cell:
        return False
    return any(t.strip() in do_tools for t in tools_cell.split(";"))


def computer_side(init, turns, users, cfg):
    """Step 3. Computer initial queries that invoked a 'do' tool (Section 6.1 p.15; switch DO_TOOL_SCOPE)."""
    c = init[(init["product"] == "computer") & init["user_id"].isin(users)].copy()
    do = set(cfg.DO_TOOLS)
    if cfg.DO_TOOL_SCOPE == "initial_turn":
        keep = c["tools"].map(lambda x: has_do_tool(x, do))
    elif cfg.DO_TOOL_SCOPE == "session":
        t = turns[turns["session_id"].isin(c["session_id"])]
        ok = set(t.loc[t["tools"].map(lambda x: has_do_tool(x, do)), "session_id"])
        keep = c["session_id"].isin(ok)
    else:
        raise ValueError(cfg.DO_TOOL_SCOPE)
    return c[keep]


def search_side(init, users, cfg):
    """Step 4. Up to MAX_SEARCH_QUERIES most recent Search initial queries per user (Section 4 p.12; Section 6.1 p.16)."""
    s = init[(init["product"] == "search") & init["user_id"].isin(users)]
    s = s.sort_values(["user_id", "submitted_at", "session_id"], ascending=[True, False, True])
    if cfg.MAX_SEARCH_QUERIES is not None:
        s = s.groupby("user_id", sort=False).head(cfg.MAX_SEARCH_QUERIES)
    return s


def greedy_match(sim, c_order, s_order, cfg):
    """Step 6 for one user. sim: C x S matrix. Returns list of (i, j, sim) one-to-one, sim > threshold."""
    ii, jj = np.nonzero(sim > cfg.SIM_THRESHOLD)
    if len(ii) == 0:
        return []
    vals = sim[ii, jj]
    used_c, used_s, out = set(), set(), []
    if cfg.MATCH_ORDER == "global_desc":
        order = np.lexsort((s_order[jj], c_order[ii], -vals))  # highest similarity first; ties: earliest Computer, then earliest Search
        for k in order:
            i, j = ii[k], jj[k]
            if i in used_c or j in used_s:
                continue
            used_c.add(i); used_s.add(j); out.append((i, j, float(vals[k])))
    elif cfg.MATCH_ORDER == "computer_first":
        for i in np.argsort(c_order, kind="stable"):
            cand = [(sim[i, j], -s_order[j], j) for j in range(sim.shape[1]) if sim[i, j] > cfg.SIM_THRESHOLD and j not in used_s]
            if cand:
                v, _, j = max(cand)
                used_s.add(j); out.append((i, j, float(v)))
    else:
        raise ValueError(cfg.MATCH_ORDER)
    return out


def match_pairs(comp, srch, embed, cfg):
    """Steps 5 and 6. Embed, cosine within user, greedy one-to-one, keep > threshold."""
    rows = []
    s_by_user = {u: g for u, g in srch.groupby("user_id")}
    for u, cg in comp.groupby("user_id"):
        sg = s_by_user.get(u)
        if sg is None or len(sg) == 0:
            continue
        vecs = embed(cg["query_text"].tolist() + sg["query_text"].tolist())
        vc, vs = vecs[: len(cg)], vecs[len(cg):]
        sim = similarity.cosine_matrix(vc, vs)
        c_order = cg["submitted_at"].rank(method="first").to_numpy()
        s_order = sg["submitted_at"].rank(method="first").to_numpy()
        for i, j, v in greedy_match(sim, c_order, s_order, cfg):
            rows.append((u, cg["session_id"].iat[i], sg["session_id"].iat[j], v))
    return pd.DataFrame(rows, columns=["user_id", "c_session", "s_session", "similarity"])


def sample_pairs(pool, cfg):
    """Step 7. Random draw of N_PAIRS pairs, without replacement, several per user allowed (Section 4 p.12)."""
    pool = pool.sort_values(["user_id", "c_session"]).reset_index(drop=True)
    if len(pool) <= cfg.N_PAIRS:
        return pool
    rng = np.random.default_rng(cfg.SEED_PAIRS)
    idx = np.sort(rng.choice(len(pool), size=cfg.N_PAIRS, replace=False))
    return pool.iloc[idx].reset_index(drop=True)


def last_response(resp):
    """End of the last LLM response of each turn (Section 6.2 p.16: 'to the last LLM-response end within the turn')."""
    return resp.groupby(["session_id", "turn_index"], as_index=False)["response_end_at"].max()


def session_times(turns, resp, sessions, cfg):
    """Step 8. Machine time per session, seconds, with the number of turns.
    Computer: per turn, last response end minus user submission; summed; capped at COMPUTER_CAP_SECONDS (Section 6.2 p.16, fn 4-5).
    Search: per turn, last token minus server receipt; summed (Section 6.2 p.16; Figure 4 caption)."""
    t = turns[turns["session_id"].isin(sessions)].copy()
    last = last_response(resp[resp["session_id"].isin(sessions)])
    t = t.merge(last, on=["session_id", "turn_index"], how="left", validate="one_to_one")
    start = t["submitted_at"].where(t["product"] == "computer", t["received_at"])
    if cfg.SEARCH_START_FALLBACK:
        start = start.fillna(t["submitted_at"])
    t["sec"] = (t["response_end_at"] - start).dt.total_seconds()
    t["missing"] = t["sec"].isna()
    g = t.groupby("session_id").agg(product=("product", "first"), sec=("sec", "sum"), n_turns=("turn_index", "size"),
                                    any_missing=("missing", "any"), n_negative=("sec", lambda x: int((x < 0).sum())))
    g["sec_uncapped"] = g["sec"]
    comp = g["product"] == "computer"
    if cfg.COMPUTER_CAP_SECONDS is not None:
        g.loc[comp, "sec"] = g.loc[comp, "sec"].clip(upper=cfg.COMPUTER_CAP_SECONDS)
    if cfg.SEARCH_CAP_SECONDS is not None:
        g.loc[~comp, "sec"] = g.loc[~comp, "sec"].clip(upper=cfg.SEARCH_CAP_SECONDS)
    return g


def attach_times(pairs, times, init, cfg):
    p = pairs.merge(times.add_prefix("c_"), left_on="c_session", right_index=True, how="left", validate="one_to_one")
    p = p.merge(times.add_prefix("s_"), left_on="s_session", right_index=True, how="left", validate="one_to_one")
    lab = init.set_index("session_id")["domain"]
    side = "c_session" if cfg.DOMAIN_SIDE == "computer" else "s_session"
    p["domain"] = p[side].map(lab).fillna("unlabelled")
    n_before = len(p)
    if cfg.MISSING_RESPONSE == "drop_session":
        p = p[~(p["c_any_missing"] | p["s_any_missing"])]
    elif cfg.MISSING_RESPONSE != "zero":
        raise ValueError(cfg.MISSING_RESPONSE)
    return p.reset_index(drop=True), n_before - len(p)


def summarise(p, cfg):
    """Step 9. Means across matched pairs and their ratio from unrounded values (Section 6.2 p.16, footnote 6)."""
    mc, ms = p["c_sec"].mean(), p["s_sec"].mean()
    tc, ts = p["c_n_turns"].mean(), p["s_n_turns"].mean()
    out = {
        "pairs": len(p),
        "computer_mean_sec": mc, "search_mean_sec": ms, "ratio_of_means": mc / ms,
        "computer_mean_turns": tc, "search_mean_turns": ts,
        "computer_median_sec": p["c_sec"].median(), "search_median_sec": p["s_sec"].median(),
        "computer_share_over_cap": float((p["c_sec_uncapped"] > cfg.COMPUTER_CAP_SECONDS).mean()) if cfg.COMPUTER_CAP_SECONDS else 0.0,
    }
    out["median_ratio"] = out["computer_median_sec"] / out["search_median_sec"]
    if cfg.PER_QUERY_RULE == "ratio_of_means":
        out["per_query_ratio"] = (mc / tc) / (ms / ts)
    else:
        out["per_query_ratio"] = (p["c_sec"] / p["c_n_turns"]).mean() / (p["s_sec"] / p["s_n_turns"]).mean()
    out["diag_mean_of_pair_ratios"] = float((p["c_sec"] / p["s_sec"].where(p["s_sec"] > 0)).mean())
    return out


def by_domain(p):
    g = p.groupby("domain").agg(pairs=("c_sec", "size"), computer_mean_sec=("c_sec", "mean"), search_mean_sec=("s_sec", "mean"))
    g["ratio"] = g["computer_mean_sec"] / g["search_mean_sec"]
    return g.sort_values("ratio", ascending=False)


def run(folder, cfg, embedder="standin"):
    """The whole chain. Returns the summary, the sampled pairs with times, and the counts of each step."""
    turns, resp = load(folder)
    counts = {"turn_rows": len(turns), "response_rows": len(resp)}
    init = initial_queries(turns, cfg)
    counts["initial_queries_in_window"] = len(init)
    users, n_dual = sample_users(init, cfg)
    counts["dual_product_users"] = n_dual
    counts["users_sampled"] = len(users)
    comp = computer_side(init, turns, users, cfg)
    srch = search_side(init, users, cfg)
    counts["computer_queries_with_do_tool"] = len(comp)
    counts["search_queries_kept"] = len(srch)
    pool = match_pairs(comp, srch, similarity.get_embedder(embedder), cfg)
    counts["matched_pairs_pool"] = len(pool)
    pairs = sample_pairs(pool, cfg)
    counts["pairs_sampled"] = len(pairs)
    times = session_times(turns, resp, set(pairs["c_session"]) | set(pairs["s_session"]), cfg)
    p, dropped = attach_times(pairs, times, init, cfg)
    counts["pairs_dropped_missing_response"] = dropped
    counts["turns_with_negative_time"] = int(times["n_negative"].sum())
    return summarise(p, cfg), p, counts
