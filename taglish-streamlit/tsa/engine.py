"""Analysis engine: file parsing, text cleaning, language detection, the two built-in
rule-based scorers, candidate matching, and aggregation.

No Streamlit imports here, so everything can be unit tested or reused in a notebook.
"""
from __future__ import annotations

import io
import json
import math
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Optional

import pandas as pd

KEYS = ("pos", "neu", "neg")
LABELS = {"pos": "Positive", "neu": "Neutral", "neg": "Negative"}

# --------------------------------------------------------------------------- lexicons
STOP = set(
    "ang ng sa mga na ay at ko mo niya nila namin natin ito iyan iyon yan yun yung ni kay para pero kaya kasi "
    "lang naman din rin po ba pa pang nang dito doon don daw raw si sina mag nag may meron wala walang the a an "
    "and or but of to in on for is are was were be been it this that these those with as by from you he she we "
    "they my your his her our their me him them so if not no do does did have has had will would can could just "
    "very about what when why how who there into than then also ano bakit paano kailan sino mas sana talaga grabe "
    "ngayon bukas kagabi tungkol ukol candidate namang hindi gusto kaysa agad finally great job https http amp".split()
)
POS_TL = {"maayos": 1, "magaling": 1, "mahusay": 1, "galing": 1, "salamat": .8, "maganda": .8, "mabilis": .7, "malinaw": .8, "tama": .7,
              "panalo": .9, "asenso": 1, "bayani": 1, "tapat": 1, "husay": 1, "ayos": .7, "sulit": .7, "hanga": .8, "tiwala": .8, "suporta": .8,
              "totoong": .4, "bilib": .9, "nakakabilib": .9, "masaya": .8, "mabuti": .7, "maaasahan": .9, "pagasa": .7}
POS_EN = {"solid": 1, "good": .8, "great": 1, "excellent": 1, "best": 1, "support": .7, "proud": 1, "win": .8, "winner": .8, "helpful": .8,
              "improve": .7, "improved": .7, "progress": .8, "deserves": .8, "deserve": .8, "trust": .7, "honest": 1, "thank": .7, "thanks": .7,
              "love": 1, "amazing": 1, "awesome": 1, "finally": .4, "effective": .8, "strong": .7, "inspiring": 1, "hope": .5, "agree": .5,
              "impressive": .9, "fair": .5}
NEG_TL = {"palpak": 1, "pangit": 1, "bulok": 1, "kurakot": 1, "nakaw": 1, "magnanakaw": 1, "sinungaling": 1, "nakakahiya": 1, "hiya": .6,
              "hirap": .8, "gutom": .8, "mahal": .5, "bwisit": 1, "galit": .7, "kulang": .7, "walang": .4, "wala": .4, "puro": .6, "tanga": 1,
              "bobo": 1, "pabaya": 1, "abuso": 1, "korap": 1, "peke": .9, "sablay": .8, "ayoko": .7, "ayaw": .5, "reklamo": .5, "isyu": .4,
              "kontrobersya": .7, "iskandalo": .9, "kahihiyan": .8, "dismayado": .9, "nakakainis": .8, "nakakagalit": .9, "pasaway": .6}
NEG_EN = {"bad": .8, "worst": 1, "failure": 1, "failed": .9, "fail": .8, "corrupt": 1, "corruption": 1, "scandal": 1, "liar": 1, "lies": .9,
              "fake": .9, "useless": 1, "shame": .8, "disgusting": 1, "terrible": 1, "awful": 1, "hate": 1, "angry": .7, "problem": .4,
              "controversy": .7, "resign": .8, "resignation": .7, "incompetent": 1, "mess": .8, "broken": .7, "overpriced": .6, "poor": .6,
              "weak": .7, "disappointing": .9, "disappointed": .9, "fraud": 1, "stolen": .9, "steal": .9, "greedy": 1, "trash": 1, "clown": .8,
              "scam": 1}
PHRASES = [
    (re.compile(r"promises? lang|pangako lang|puro pangako|puro promises?|puro salita|salita lang|same promises"), -1.0),
    (re.compile(r"hindi ramdam|di ramdam"), -.8),
    (re.compile(r"walang (pag-?asa|silbi|nagawa|ginagawa|konkretong)"), -1.0),
    (re.compile(r"wala namang"), -.5),
    (re.compile(r"ningas kugon|same old"), -.8),
    (re.compile(r"may nagawa|totoong plano"), .6),
]
NEGATORS = {"hindi", "di", "ndi", "wag", "huwag", "ayaw", "not", "no", "never", "dont", "cant", "isnt", "wasnt",
            "wont", "didnt", "doesnt"}
INTENS = {"sobra", "sobrang", "napaka", "very", "super", "grabe", "talaga", "so", "really", "lubhang"}
EMO_POS = re.compile("[👍❤💚💙🙏😍👏🔥💪🎉😊]")
EMO_NEG = re.compile("[👎😡🤬😠💩🤡😤😞🤮]")
TLW = set("ang ng sa mga na ay ko mo niya nila namin natin ito yan yun yung ni kay para pero kaya kasi lang naman "
          "din rin po ba pa pang nang dito daw raw si hindi wala walang sana talaga pala sige oo mas sobra grabe "
          "ano bakit paano kailan sino ako ikaw siya tayo kami sila kayo akin iyo atin muna tungkol".split())
ENW = set("the a an and or but of to in on for is are was were be it this that with as at by from i you he she we "
          "they my your his our their me not no do does did have has will would can just very so if what when why "
          "how who there about all more".split())
STEMS = ("kurakot", "nakaw", "corrupt", "bulok", "palpak", "magnanakaw")

_APOS = re.compile(r"['’]")
_NONWORD = re.compile(r"[\W_]+")
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_RT = re.compile(r"^RT\s+@\w+:?\s*", re.I)
_MEDIA = re.compile(r"^(\[?\s*(image|photo|video|gif|sticker|audio|media)[^\]]*\]?|<\s*media omitted\s*>)$", re.I)
_HAS_LETTER = re.compile(r"[^\W\d_]")


def _lookup(tok: str):
    if tok in POS_TL:
        return POS_TL[tok], "tl"
    if tok in POS_EN:
        return POS_EN[tok], "en"
    if tok in NEG_TL:
        return -NEG_TL[tok], "tl"
    if tok in NEG_EN:
        return -NEG_EN[tok], "en"
    for s in STEMS:
        if len(tok) > len(s) and tok.startswith(s):
            return -1.0, "tl"
    return None


def tokenize(text: str) -> list[str]:
    t = _APOS.sub("", text.lower()).replace("@", " ").replace("#", " ")
    return [x for x in _NONWORD.sub(" ", t).split() if x]


def score(raw: str, toks: list[str], mode: int) -> float:
    """Scorer 1: Tagalog-weighted, no negation. Scorer 2: multilingual with negation, intensifiers, emoji.
    Returns a value in (-1, 1)."""
    total = 0.0
    low = raw.lower()
    for rx, w in PHRASES:
        if rx.search(low):
            total += w
    for i, tok in enumerate(toks):
        hit = _lookup(tok)
        if not hit:
            continue
        w, lang = hit
        if mode == 1:
            w *= 1.0 if lang == "tl" else .7
        else:
            w *= 1.0 if lang == "en" else .8
            prev1 = toks[i - 1] if i >= 1 else None
            prev2 = toks[i - 2] if i >= 2 else None
            if prev1 in NEGATORS or prev2 in NEGATORS:
                w = -.7 * w
            elif prev1 in INTENS:
                w *= 1.4
        total += w
    if mode == 2:
        total += .6 * (len(EMO_POS.findall(raw)) - len(EMO_NEG.findall(raw)))
    return math.tanh(total / 1.2)


def label_of(s: float) -> str:
    return "pos" if s > .2 else "neg" if s < -.2 else "neu"


def detect_lang(toks: list[str]) -> str:
    tl = sum(1 for t in toks if t in TLW)
    en = sum(1 for t in toks if t in ENW)
    n = tl + en
    if not n:
        return "Other"
    r = tl / n
    return "Tagalog" if r > .75 else "English" if r < .25 else "Taglish"


# --------------------------------------------------------------------------- file parsing
TEXT_KEYS = ["text", "full_text", "comment", "comments", "tweet", "content", "body", "message", "post", "caption"]
DATE_KEYS = ["created_at", "date", "timestamp", "time", "datetime", "posted_at"]
RE1 = re.compile(r"roberta.?(tagalog|tl)|^(pred|model)[_ -]?1$|tagalog")
RE2 = re.compile(r"xlm|^(pred|model)[_ -]?2$")


def _find_key(keys, cands):
    low = [str(k).strip().lower() for k in keys]
    for c in cands:
        if c in low:
            return keys[low.index(c)]
    return None


def _norm_label(v) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in {"positive", "pos", "1", "+1", "+", "label_2", "good"}:
        return "pos"
    if s in {"negative", "neg", "-1", "-", "label_0", "bad"}:
        return "neg"
    if s in {"neutral", "neu", "0", "label_1"}:
        return "neu"
    return None


def _to_date(v) -> Optional[datetime]:
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return datetime.fromtimestamp(v / 1000 if v > 1e11 else v, tz=timezone.utc)
    s = str(v).strip()
    if re.fullmatch(r"\d{9,13}", s):
        return _to_date(int(s))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ts = pd.to_datetime(s, utc=True, errors="coerce")
    return None if pd.isna(ts) else ts.to_pydatetime()


def _from_records(recs: list[dict]) -> list[dict]:
    keys = list(dict.fromkeys(k for r in recs for k in list(r.keys())[:60]))
    tk = _find_key(keys, TEXT_KEYS)
    if tk is None:
        best = -1.0
        for k in keys:
            sample = [len(r[k]) if isinstance(r.get(k), str) else 0 for r in recs[:200]]
            avg = sum(sample) / (len(sample) or 1)
            if avg > best:
                best, tk = avg, k
    if tk is None:
        raise ValueError("no text column found")
    dk = _find_key(keys, DATE_KEYS)
    k1 = next((k for k in keys if RE1.search(str(k).lower())), None)
    k2 = next((k for k in keys if RE2.search(str(k).lower())), None)
    return [
        {
            "text": "" if r.get(tk) is None else str(r.get(tk)),
            "date": _to_date(r.get(dk)) if dk else None,
            "p1": _norm_label(r.get(k1)) if k1 else None,
            "p2": _norm_label(r.get(k2)) if k2 else None,
        }
        for r in recs
    ]


def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return data.decode("utf-8", errors="replace")


def parse_file(name: str, data: bytes) -> list[dict]:
    """Return rows as {text, date, p1, p2}. Raises ValueError with a readable message."""
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    text = _decode(data)
    if ext == "csv":
        first = text.split("\n", 1)[0]
        delim = max([",", "\t", ";", "|"], key=lambda c: first.count(c))
        if first.count(delim) == 0:
            delim = ","
        try:
            df = pd.read_csv(io.StringIO(text), sep=delim, dtype=str, keep_default_na=False, on_bad_lines="skip")
        except Exception as e:  # pandas raises several parser errors
            raise ValueError(f"could not read the CSV ({e.__class__.__name__})") from e
        if df.empty:
            raise ValueError("the CSV needs a header row and at least one data row")
        return _from_records(df.to_dict("records"))
    if ext == "json":
        try:
            j = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError("not valid JSON") from e
        arr = None
        if isinstance(j, list):
            arr = j
        elif isinstance(j, dict):
            for k in ("data", "tweets", "comments", "items", "results", "posts", "rows"):
                if isinstance(j.get(k), list):
                    arr = j[k]
                    break
            if arr is None:
                arr = next((v for v in j.values() if isinstance(v, list)), None)
        if arr is None:
            raise ValueError("no list of posts found")
        return _from_records([x if isinstance(x, dict) else {"text": x if isinstance(x, str) else ""} for x in arr])
    if ext == "txt":
        return [{"text": ln, "date": None, "p1": None, "p2": None} for ln in text.splitlines() if ln.strip()]
    raise ValueError("only .csv, .json, and .txt are accepted")


# --------------------------------------------------------------------------- targets
@dataclass
class Persona:
    name: str
    aliases: list[str]
    note: str = ""


def parse_personas(mode: str, cand_text: str, terms_text: str) -> list[Persona]:
    out: list[Persona] = []
    if mode == "terms":
        for t in re.split(r"[,\n]", terms_text):
            t = t.strip()
            if t:
                out.append(Persona(t, [t]))
    else:
        for line in cand_text.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split("|")]
            name = parts[0]
            aliases = [a.strip() for a in (parts[1] if len(parts) > 1 else "").split(",") if a.strip()]
            out.append(Persona(name, [name, *aliases], parts[2] if len(parts) > 2 else ""))
    seen: set[str] = set()
    return [p for p in out if p.name and not (p.name.lower() in seen or seen.add(p.name.lower()))]


# --------------------------------------------------------------------------- analysis
def clean_text(raw) -> str:
    t = _URL.sub(" ", str(raw))
    t = _RT.sub("", t)
    return re.sub(r"\s+", " ", t).strip()


def is_non_text(raw, cleaned: str) -> bool:
    if not str(raw).strip() or _MEDIA.match(str(raw).strip()):
        return True
    return not _HAS_LETTER.search(re.sub(r"[@#]\w+", "", cleaned))


_VAL = {"pos": .7, "neu": 0.0, "neg": -.7}
Progress = Callable[[float, str], None]


def analyze(rows: list[dict], personas: list[Persona], mode: str = "cand", model1=None, model2=None,
            progress: Optional[Progress] = None, source: str = "") -> dict:
    """Clean, match, and score every row.

    model1 / model2 are optional predictors with `.name` and `.predict(texts) -> [(label, score), ...]`.
    Rows that carry their own prediction columns (p1 / p2) always keep those labels.
    """
    rx = [re.compile(r"(?<!\w)(" + "|".join(re.escape(a) for a in p.aliases) + r")(?!\w)", re.I) for p in personas]
    kept: list[dict] = []
    ignored = 0
    n = len(rows)
    for i, r in enumerate(rows):
        c = clean_text(r["text"])
        if is_non_text(r["text"], c):
            ignored += 1
        else:
            pe = [p.name for p, rg in zip(personas, rx) if rg.search(c)]
            if mode != "terms" or pe:
                kept.append({"c": c, "toks": tokenize(c), "pe": pe, "date": r.get("date"),
                             "p1": r.get("p1"), "p2": r.get("p2")})
        if progress and i % 200 == 199:
            progress(0.7 * (i + 1) / n, f"Processing text rows... {i + 1:,} of {n:,} · {ignored:,} non-text/media elements ignored")

    def run(k: int, model):
        out: list[Optional[tuple[str, float]]] = [None] * len(kept)
        need = [i for i, c in enumerate(kept) if not c[f"p{k}"]]
        if model is None:
            for i in need:
                s = score(kept[i]["c"], kept[i]["toks"], k)
                out[i] = (label_of(s), s)
        else:
            if progress:
                progress(0.7 if k == 1 else 0.85, f"Running {getattr(model, 'name', 'model')}...")
            for i, pred in zip(need, model.predict([kept[i]["c"] for i in need])):
                out[i] = pred
        for i, c in enumerate(kept):
            if c[f"p{k}"]:
                out[i] = (c[f"p{k}"], _VAL[c[f"p{k}"]])
        return out

    r1, r2 = run(1, model1), run(2, model2)
    recs = []
    for i, c in enumerate(kept):
        (l1, s1), (l2, s2) = r1[i], r2[i]
        s = (s1 + s2) / 2
        recs.append({"id": i + 1, "text": c["c"], "lang": detect_lang(c["toks"]), "l1": l1, "l2": l2,
                     "s": round(s, 3), "label": l1 if l1 == l2 else label_of(s), "pe": c["pe"], "date": c["date"]})
    df = pd.DataFrame(recs, columns=["id", "text", "lang", "l1", "l2", "s", "label", "pe", "date"])
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    had1 = any(c["p1"] for c in kept)
    had2 = any(c["p2"] for c in kept)
    names = (
        "RoBERTa-Tagalog" if had1 else getattr(model1, "name", None) or "Tagalog-weighted lexicon",
        "XLM-RoBERTa" if had2 else getattr(model2, "name", None) or "Multilingual lexicon",
    )
    if progress:
        progress(1.0, f"Done. {len(df):,} text rows analyzed · {ignored:,} non-text/media elements ignored")
    return {"df": df, "read": n, "ignored": ignored, "source": source, "mode": mode, "personas": personas,
            "models": names, "from_file": had1 and had2}


# --------------------------------------------------------------------------- aggregation
def dominant(counts: dict) -> tuple[str, float]:
    n = sum(counts.values())
    k = "pos"
    for x in KEYS:
        if counts[x] > counts[k]:
            k = x
    return k, (counts[k] / n * 100 if n else 0.0)


@dataclass
class PersonaAgg:
    name: str
    note: str
    slug: str
    n: int = 0
    dist: dict = field(default_factory=lambda: {k: 0 for k in KEYS})
    m1: dict = field(default_factory=lambda: {k: 0 for k in KEYS})
    m2: dict = field(default_factory=lambda: {k: 0 for k in KEYS})
    agree: int = 0
    dmin: Optional[pd.Timestamp] = None
    dmax: Optional[pd.Timestamp] = None
    kw_top: list = field(default_factory=list)
    pos_samples: list = field(default_factory=list)
    neg_samples: list = field(default_factory=list)


@dataclass
class Agg:
    df: pd.DataFrame
    read: int
    ignored: int
    analyzed: int
    matched: int
    dist: dict
    lang: dict
    kw: list
    personas: list
    empty: list
    dmin: Optional[pd.Timestamp]
    dmax: Optional[pd.Timestamp]
    models: tuple
    from_file: bool
    source: str


def aggregate(S: dict) -> Agg:
    df: pd.DataFrame = S["df"]
    personas: list[Persona] = S["personas"]
    alias_words = {t for p in personas for a in p.aliases for t in tokenize(a)}
    per: dict[str, PersonaAgg] = {}
    used: set[str] = set()
    for i, p in enumerate(personas):
        slug = re.sub(r"[^a-z0-9]+", "-", p.name.lower()).strip("-") or f"c{i + 1}"
        while slug in used:
            slug += f"-{i + 1}"
        used.add(slug)
        per[p.name] = PersonaAgg(p.name, p.note, slug)
    dist = {k: 0 for k in KEYS}
    lang = {"Tagalog": 0, "English": 0, "Taglish": 0, "Other": 0}
    gk: Counter = Counter()
    pk: dict[str, Counter] = {p.name: Counter() for p in personas}
    rows_by: dict[str, list[int]] = {p.name: [] for p in personas}
    matched = 0
    for idx, r in enumerate(df.to_dict("records")):
        dist[r["label"]] += 1
        lang[r["lang"]] += 1
        if r["pe"]:
            matched += 1
        uniq = {t for t in tokenize(r["text"]) if len(t) >= 4 and t not in STOP and not t.isdigit() and t not in alias_words}
        gk.update(uniq)
        for name in r["pe"]:
            p = per[name]
            p.n += 1
            p.dist[r["label"]] += 1
            p.m1[r["l1"]] += 1
            p.m2[r["l2"]] += 1
            p.agree += r["l1"] == r["l2"]
            d = r["date"]
            if d is not None and not pd.isna(d):
                p.dmin = d if p.dmin is None else min(p.dmin, d)
                p.dmax = d if p.dmax is None else max(p.dmax, d)
            pk[name].update(uniq)
            rows_by[name].append(idx)
    for name, p in per.items():
        p.kw_top = [w for w, _ in sorted(pk[name].items(), key=lambda x: (-x[1], x[0]))[:5]]
        sub = df.iloc[rows_by[name]]
        seen: set[str] = set()

        def pick(frame: pd.DataFrame) -> list[str]:
            out = []
            for t in frame["text"]:
                if t not in seen:
                    seen.add(t)
                    out.append(t)
                if len(out) == 2:
                    break
            return out

        p.pos_samples = pick(sub[sub["label"] == "pos"].sort_values("s", ascending=False))
        p.neg_samples = pick(sub[sub["label"] == "neg"].sort_values("s", ascending=True))
    dates = df["date"].dropna()
    return Agg(
        df=df, read=S["read"], ignored=S["ignored"], analyzed=len(df), matched=matched, dist=dist, lang=lang,
        kw=gk.most_common(36),
        personas=sorted([p for p in per.values() if p.n > 0], key=lambda p: -p.n),
        empty=[p.name for p in per.values() if p.n == 0],
        dmin=dates.min() if len(dates) else None, dmax=dates.max() if len(dates) else None,
        models=S["models"], from_file=S["from_file"], source=S["source"],
    )


def range_text(a, b) -> str:
    if a is None or b is None or pd.isna(a) or pd.isna(b):
        return "Not provided"
    f = lambda d: d.strftime("%b %d, %Y").replace(" 0", " ")  # noqa: E731
    return f"{f(a)} to {f(b)}"
