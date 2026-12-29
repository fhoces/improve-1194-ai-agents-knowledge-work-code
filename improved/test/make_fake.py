"""Made-up session records shaped as the paper describes them (Sections 4, 6.1, 6.2), with an answer key built by construction.

    python3 test/make_fake.py <inputs folder> <key folder> [--dual 800] [--seed 1]

Nothing here comes from the paper's results. Durations, turn counts and shares are my own choices. The design sizes of the paper
(up to 100 recent Search queries) shape the groups: some users have more than 100 Search sessions.

What is planted, each known by construction (written to the key, never read by code/):
 - near-duplicate Search twins of Computer initial queries (formatting differences only: case, spaces, line breaks, end punctuation)
 - twins that must NOT match: Computer query without a "do" tool in its first turn (a do tool only in a later turn), twin older than the
   user's 100 most recent Search queries, either side outside the window, twin with one word changed
 - one-to-one: two Computer queries with the same text and one Search twin (the earlier Computer query takes it)
 - ties: a Computer query with two identical Search twins (the earlier Search query is taken)
 - Computer turns with several LLM responses (the last one ends the turn), turns with no response, sessions above 3 hours in one turn,
   and sessions above 3 hours only when their turns are summed
 - Search turns with a server receipt a fraction of a second after submission, a few with the receipt blank
"""
import argparse
import os
import random
import string
from datetime import datetime, timedelta, timezone

DOMAINS = ["Technology", "Business", "Finance", "Science", "Education", "Health", "Local", "Politics", "Arts", "Travel",
           "Shopping", "Sports", "Legal", "Jobs", "Entertainment", "Food", "Home", "Other"]
DO = ["browser_action", "code_execution", "file_write", "drive_upload", "connector_call", "api_call"]
NOT_DO = ["web_search", "fetch_url", "read_file", "image_search"]
W0 = datetime(2026, 2, 27, tzinfo=timezone.utc)
W1 = datetime(2026, 5, 28, tzinfo=timezone.utc)  # exclusive end
CAP = 3 * 3600


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)
        syl = ["ba", "ko", "ri", "mel", "tan", "su", "ve", "dor", "pli", "quo", "zan", "fe", "gul", "ny", "ash", "tro", "pe", "lix"]
        self.words = sorted({"".join(self.r.choice(syl) for _ in range(self.r.randint(2, 4))) for _ in range(4000)})
        self.turns, self.resp = [], []
        self.key_pairs, self.key_sec = [], {}
        self.n_sid = 0

    def hexid(self, n=12):
        return "".join(self.r.choice("0123456789abcdef") for _ in range(n))

    def text(self):
        return " ".join(self.r.choice(self.words) for _ in range(self.r.randint(10, 24)))

    def variant(self, t):
        """Formatting change only: the stand-in and the paper's footnote 2 treat these as the same query."""
        r = self.r
        k = r.randint(0, 4)
        if k == 0:
            return t.capitalize() + "?"
        if k == 1:
            w = t.split(" ")
            i = r.randrange(1, len(w))
            return " ".join(w[:i]) + "\n" + " ".join(w[i:])
        if k == 2:
            return "  " + t.replace(" ", "  ", 2) + " "
        if k == 3:
            return t.upper() + "."
        return t + " !!"

    def one_word_off(self, t):
        w = t.split(" ")
        i = self.r.randrange(len(w))
        w[i] = self.r.choice([x for x in self.words if x != w[i]])
        return " ".join(w)

    def window_time(self, lo=W0, hi=W1):
        return lo + timedelta(seconds=self.r.uniform(0, (hi - lo).total_seconds() - 1))

    def session(self, user, product, start, text, domain, do_first, do_later=False, kind="plain"):
        """Writes one session's turns and responses. Returns its session_id. Records the true machine seconds in the key."""
        r = self.r
        sid = self.hexid(16)
        if product == "computer":
            n = 1 + min(int(r.expovariate(1 / 2.5)), 25)
            if kind == "long_turn":
                n = max(n, 1)
            if kind == "long_sum":
                n = max(n, 4)
        else:
            n = 1 + min(int(r.expovariate(1 / 1.2)), 15)
        t = start
        total = 0.0
        for k in range(1, n + 1):
            if product == "computer":
                dur = r.lognormvariate(4.6, 1.3)  # median about 100 s a turn
                if kind == "long_turn" and k == 1:
                    dur = r.uniform(4 * 3600, 9 * 3600)
                if kind == "long_sum":
                    dur = r.uniform(0.9 * 3600, 1.6 * 3600)
                tools = []
                if k == 1:
                    tools = (r.sample(DO, r.randint(1, 3)) if do_first else []) + r.sample(NOT_DO, r.randint(0, 2))
                else:
                    tools = r.sample(DO + NOT_DO, r.randint(0, 3)) if r.random() < 0.6 else []
                    if do_later and k == 2:
                        tools = tools + ["code_execution"]
                r.shuffle(tools)
                received = t + timedelta(seconds=r.uniform(0.05, 0.6)) if r.random() < 0.5 else None
                no_resp = k > 1 and r.random() < 0.03
                nresp = 0 if no_resp else r.randint(1, 7)
                ends = sorted(r.uniform(0.05, 0.95) * dur for _ in range(nresp - 1)) + ([dur] if nresp else [])
                turn_sec = dur if nresp else 0.0
                tstart = t
            else:
                received_off = r.uniform(0.05, 0.6)
                blank = r.random() < 0.01
                received = None if blank else t + timedelta(seconds=received_off)
                lat = r.lognormvariate(2.2, 0.55)  # median about 9 s
                tools = r.sample(NOT_DO, r.randint(0, 2)) if r.random() < 0.5 else []
                no_resp = r.random() < 0.005
                ends = [] if no_resp else [received_off + lat]
                turn_sec = 0.0 if no_resp else (lat if not blank else received_off + lat)
                tstart = t
            q = text if k == 1 else self.text()
            self.turns.append({"user_id": user, "product": product, "session_id": sid, "turn_index": k, "query_text": q,
                               "submitted_at": iso(tstart), "received_at": iso(received) if received else "",
                               "tools": ";".join(tools), "domain": domain if k == 1 else ""})
            for i, e in enumerate(ends, 1):
                self.resp.append({"session_id": sid, "turn_index": k, "response_index": i,
                                  "response_end_at": iso(tstart + timedelta(seconds=e))})
            total += turn_sec
            last = max(ends) if ends else 0.0
            t = tstart + timedelta(seconds=last + r.uniform(20, 3 * 3600))
        capped = min(total, CAP) if product == "computer" else total
        self.key_sec[sid] = (product, capped, n)
        return sid


def build(n_dual, n_conly, n_sonly, seed):
    g = Gen(seed)
    r = g.r
    users = [g.hexid() for _ in range(n_dual + n_conly + n_sonly)]
    for ui, u in enumerate(users):
        dual = ui < n_dual
        has_c = dual or ui < n_dual + n_conly
        has_s = dual or ui >= n_dual + n_conly
        big = dual and r.random() < 0.15
        n_s = r.randint(105, 160) if big else r.randint(2, 60)
        # Search times: the user's background Search sessions, spread over the window
        s_times = sorted(g.window_time() for _ in range(n_s)) if has_s else []
        oldest = s_times[0] if s_times else None
        # twins go after the 50th most recent background session, so that with the few sessions planted later they stay in the newest 100
        newest_100_cut = s_times[-50] if len(s_times) >= 100 else None
        if has_s:
            for st in s_times:
                g.session(u, "search", st, g.text(), r.choice(DOMAINS), False)
        if not has_c:
            continue
        for _ in range(r.randint(1, 6)):
            dom = r.choice(DOMAINS)
            txt = g.text()
            ct = g.window_time()
            roll = r.random()
            kind = "long_turn" if roll < 0.03 else ("long_sum" if roll < 0.06 else "plain")
            case = r.choices(["twin", "none", "no_do", "do_later", "decoy", "old", "c_out", "s_out", "dup_c", "tie"],
                             [40, 20, 8, 5, 6, 5, 4, 4, 4, 4])[0]
            if case in ("old",) and not big:
                case = "twin"
            if not has_s:
                case = "none"
            if case == "c_out":
                ct = W0 - timedelta(days=r.uniform(0.01, 10)) if r.random() < 0.5 else W1 + timedelta(days=r.uniform(0.01, 5))
            do_first = case not in ("no_do", "do_later")
            cs = g.session(u, "computer", ct, txt, dom, do_first, do_later=(case == "do_later"), kind=kind)
            if case == "none":
                continue
            if case == "decoy":
                g.session(u, "search", g.window_time(), g.one_word_off(txt), dom, False)
                continue
            if case == "old":
                g.session(u, "search", oldest - timedelta(seconds=r.uniform(60, 3600)), g.variant(txt), dom, False)
                continue
            if case == "s_out":
                g.session(u, "search", W0 - timedelta(days=r.uniform(0.01, 5)), g.variant(txt), dom, False)
                continue
            # twin placed among recent sessions for big users, anywhere in the window for the others
            lo = newest_100_cut + timedelta(seconds=1) if newest_100_cut else W0
            ss = g.session(u, "search", g.window_time(lo), g.variant(txt), dom, False)
            if case == "tie":
                st2 = g.window_time(lo)
                ss2 = g.session(u, "search", st2, txt, dom, False)
                # the identical twin sits in the same place; earlier Search submission wins the tie
                t_ss = [x for x in g.turns if x["session_id"] in (ss, ss2) and x["turn_index"] == 1]
                first = min(t_ss, key=lambda x: x["submitted_at"])["session_id"]
                g.key_pairs.append((cs, first))
                continue
            if case == "dup_c":
                ct2 = ct + timedelta(hours=r.uniform(1, 48))
                if ct2 >= W1:
                    ct2 = ct - timedelta(hours=r.uniform(1, 48))
                cs2 = g.session(u, "computer", ct2, txt, dom, True)
                earlier = cs if ct <= ct2 else cs2
                g.key_pairs.append((earlier, ss))
                continue
            if case in ("no_do", "do_later", "c_out"):
                g.key_pairs_excluded = getattr(g, "key_pairs_excluded", []) + [(cs, ss, case)]
                continue
            g.key_pairs.append((cs, ss))
    return g


def write(g, inputs, key):
    import csv
    os.makedirs(inputs, exist_ok=True)
    os.makedirs(key, exist_ok=True)
    turns = sorted(g.turns, key=lambda x: (x["submitted_at"], x["session_id"], x["turn_index"]))
    resp = sorted(g.resp, key=lambda x: (x["response_end_at"], x["session_id"]))
    for name, rows in (("turns.csv", turns), ("responses.csv", resp)):
        with open(os.path.join(inputs, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    with open(os.path.join(key, "pairs.csv"), "w") as f:
        f.write("c_session,s_session\n")
        for a, b in g.key_pairs:
            f.write(f"{a},{b}\n")
    with open(os.path.join(key, "session_seconds.csv"), "w") as f:
        f.write("session_id,product,seconds,n_turns\n")
        for s, (p, sec, n) in g.key_sec.items():
            f.write(f"{s},{p},{sec!r},{n}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("key")
    ap.add_argument("--dual", type=int, default=800)
    ap.add_argument("--conly", type=int, default=150)
    ap.add_argument("--sonly", type=int, default=250)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    g = build(a.dual, a.conly, a.sonly, a.seed)
    write(g, a.inputs, a.key)
    print(f"turn rows {len(g.turns)}, response rows {len(g.resp)}, key pairs {len(g.key_pairs)}, sessions {len(g.key_sec)}")
