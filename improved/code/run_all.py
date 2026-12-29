"""One command for the whole chain.

    python3 code/run_all.py <inputs folder> [--out <folder>] [--embedder standin|module:function] [--set NAME=VALUE ...]

<inputs folder> holds turns.csv and responses.csv (columns in pipeline.py). --embedder: the model that embeds the queries is not named
in the paper; give a function of your own, or keep the stand-in, which calls no model. --set changes one switch of settings.py.
"""
import argparse
import ast
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out"))
    ap.add_argument("--embedder", default="standin")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    a = ap.parse_args()
    over = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            over[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            over[k] = v
    cfg = pipeline.Settings.default(**over)
    summary, pairs, counts = pipeline.run(a.inputs, cfg, a.embedder)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "counts.tsv"), "w") as f:
        f.write("step\tcount\n")
        for k, v in counts.items():
            f.write(f"{k}\t{v}\n")
    with open(os.path.join(a.out, "result.json"), "w") as f:
        json.dump({"embedder": a.embedder, "settings_changed": over, **summary}, f, indent=1, sort_keys=True)
    pipeline.by_domain(pairs).to_csv(os.path.join(a.out, "by_domain.tsv"), sep="\t", float_format="%.4f")
    print("counts:", ", ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"pairs {summary['pairs']}: Computer mean {summary['computer_mean_sec'] / 60:.2f} min, Search mean "
          f"{summary['search_mean_sec']:.2f} s, ratio {summary['ratio_of_means']:.2f}x; turns {summary['computer_mean_turns']:.2f} vs "
          f"{summary['search_mean_turns']:.2f}, per query {summary['per_query_ratio']:.2f}x; medians "
          f"{summary['computer_median_sec'] / 60:.2f} min vs {summary['search_median_sec']:.2f} s ({summary['median_ratio']:.2f}x)")
    print("embedder:", a.embedder, "| made-up or real inputs: the code cannot tell; it has run on made-up files only")


if __name__ == "__main__":
    main()
