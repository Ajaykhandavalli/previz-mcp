"""Saved, reusable pieces kept apart from shots: sets, characters, props, and projects that group them.

Each item is a JSON file PREVIZ_DATA/assets/<kind>/<name>.json:
  {"name", "desc", "project" (optional), "saved", "data": {...}}

  sets        data {"base": built-in set, "remove": [object names, "prefix*"], "add": [boxes/cylinders]}
              A recipe uses it as "set": "<name>" (or {"name": "<name>", "remove": [...], "add": [...]} to add more).
  characters  data {"height": m, "look": "how they look, for the video prompt", "props": [prop entries]}
              A recipe actor uses it as {"character": "<name>", ...}; the actor's own fields win.
  props       data {"base": built-in prop type, "size": [w, l, t] (box only), "look": "for the video prompt", "hand": "r"|"l"}
              A prop entry uses it as {"type": "<name>"}.
  projects    data {"notes": "..."}  Shots, sets, characters and props can name a project to group them.

Archived items move to assets/_archive/<kind>/ (nothing is deleted).
"""
import json
import os
import re
import threading
import time

DATA = os.environ.get("PREVIZ_DATA", "/data")
ROOT = os.path.join(DATA, "assets")
KINDS = ("sets", "characters", "props", "projects")
NAME_OK = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
MAX_ITEMS = 500
_lock = threading.Lock()


class AssetError(ValueError):
    pass


def _dir(kind):
    if kind not in KINDS:
        raise AssetError(f"kind must be one of {', '.join(KINDS)}")
    d = os.path.join(ROOT, kind)
    os.makedirs(d, exist_ok=True)
    return d


def get(kind, name):
    """The saved item, or None."""
    if not isinstance(name, str) or not NAME_OK.match(name):
        return None
    p = os.path.join(_dir(kind), name + ".json")
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p))
    except Exception:
        return None


def list_items(kind, project=None):
    """Items of a kind; with project, only that project's items and shared ones (no project)."""
    out = []
    d = _dir(kind)
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".json"):
            continue
        try:
            it = json.load(open(os.path.join(d, fn)))
        except Exception:
            continue
        if project and it.get("project") not in (None, "", project):
            continue
        out.append(it)
    return out


def save(kind, name, data, desc="", project=None):
    if not isinstance(name, str) or not NAME_OK.match(name):
        raise AssetError("name must be 3-41 characters: lowercase letters, digits and _ (start with a letter)")
    if not isinstance(data, dict):
        raise AssetError("data must be a JSON object")
    if project and kind != "projects":
        if not isinstance(project, str) or get("projects", project) is None:
            raise AssetError(f"no project named '{project}' (save the project first)")
    data = _check(kind, name, data)
    item = {"name": name, "desc": str(desc or "")[:300], "project": project or None,
            "saved": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "data": data}
    if len(json.dumps(item)) > 100000:
        raise AssetError("item too large")
    with _lock:
        d = _dir(kind)
        p = os.path.join(d, name + ".json")
        if not os.path.exists(p) and len(os.listdir(d)) >= MAX_ITEMS:
            raise AssetError(f"{MAX_ITEMS} {kind} saved already; archive some first")
        json.dump(item, open(p, "w"), indent=1)
    return item


def archive(kind, name):
    with _lock:
        p = os.path.join(_dir(kind), name + ".json")
        if not NAME_OK.match(name or "") or not os.path.exists(p):
            raise AssetError(f"no {kind[:-1]} named '{name}'")
        a = os.path.join(ROOT, "_archive", kind)
        os.makedirs(a, exist_ok=True)
        os.replace(p, os.path.join(a, f"{name}-{time.strftime('%Y%m%d-%H%M%S')}.json"))
    return {"archived": name, "kind": kind}


# ---------------------------------------------------------------- validation (uses the recipe checker)

def _check(kind, name, data):
    from .engine import normalize, RecipeError, PROPS
    from .sets import SETS
    try:
        if kind == "sets":
            from . import catalog as _cat
            if name in SETS or _cat.set_has(name):
                raise AssetError(f"'{name}' is a built-in or catalog set name; pick another")
            from . import catalog
            base = data.get("base", "empty")
            if base not in SETS and not catalog.set_has(base):
                raise AssetError(f"base must be a built-in set ({', '.join(SETS)}) or a catalog set (search_sets)")
            s = normalize({"set": {"name": base, "remove": data.get("remove", []), "add": data.get("add", [])}})["set"]
            out = {"base": base, "remove": [str(x) for x in s["remove"]][:300], "add": s["add"][:200]}
            if data.get("marks"):
                out["marks"] = {str(k)[:30]: [float(v[0]), float(v[1])] for k, v in dict(data["marks"]).items()}
            return out
        if kind == "characters":
            h = float(data.get("height", 1.70))
            if not 0.9 <= h <= 2.3:
                raise AssetError("height must be 0.9 to 2.3 m")
            props = list(data.get("props", []))
            normalize({"actors": [{"name": "check", "height": h, "moves": ["stand"], "props": props}]})
            return {"height": h, "look": str(data.get("look", ""))[:300], "props": props}
        if kind == "props":
            if name in PROPS:
                raise AssetError(f"'{name}' is a built-in prop name; pick another")
            base = data.get("base", "box")
            if base not in PROPS:
                raise AssetError(f"base must be a built-in prop: {', '.join(PROPS)}")
            pr = {"type": base}
            if base == "box":
                pr["size"] = data.get("size", [0.1, 0.1, 0.1])
            a = normalize({"actors": [{"name": "check", "moves": ["stand"], "props": [pr]}]})["actors"][0]["props"][0]
            out = {"base": base, "look": str(data.get("look", ""))[:200], "hand": "l" if data.get("hand") == "l" else "r"}
            if base == "box":
                out["size"] = a["size"]
            return out
        if kind == "projects":
            return {"notes": str(data.get("notes", ""))[:2000]}
    except RecipeError as e:
        raise AssetError(str(e))
    except (TypeError, ValueError, KeyError) as e:
        if isinstance(e, AssetError):
            raise
        raise AssetError(f"bad {kind[:-1]}: {e}")
    raise AssetError(f"kind must be one of {', '.join(KINDS)}")
