"""python -m previz run recipe.json --out DIR [--mode plan|render]   |   python -m previz moves [query]"""
import argparse
import json
import sys


def main():
    ap = argparse.ArgumentParser(prog="previz")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("recipe"); r.add_argument("--out", required=True)
    r.add_argument("--mode", default="plan", choices=["plan", "render", "data"])
    m = sub.add_parser("moves"); m.add_argument("query", nargs="*")
    a = ap.parse_args()
    if a.cmd == "moves":
        from .library import search
        print(json.dumps(search(" ".join(a.query), limit=50), indent=1))
        return
    from .engine import run, RecipeError
    try:
        rep = run(json.load(open(a.recipe)), a.out, a.mode,
                  progress=lambda p: print(f"PROGRESS {p:.3f}", flush=True))
    except RecipeError as e:
        print(json.dumps({"error": str(e)})); sys.exit(2)
    print("REPORT " + json.dumps(rep))


if __name__ == "__main__":
    main()
