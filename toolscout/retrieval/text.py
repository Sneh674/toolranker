import re
STOP = set("a an the to of for and or in on at by with from my me i is are be this that it into as".split())


def tokenize(s: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", s.lower().replace("_", " "))
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in toks if t not in STOP]  # light stemming
