import json

import pytest

from tsa import engine, sample
from tsa.models import parse_label_map


def test_scorers_on_taglish_examples():
    c = "Solid ang plano ni Candidate A sa economy, sana ma-implement agad"
    t = engine.tokenize(c)
    assert engine.label_of(engine.score(c, t, 1)) == "pos"
    assert engine.label_of(engine.score(c, t, 2)) == "pos"
    n = "Same promises lang si Candidate A, wala namang concrete plan"
    assert engine.label_of(engine.score(n, engine.tokenize(n), 2)) == "neg"


def test_negation_only_in_scorer_two():
    c = "Hindi maganda ang handling niya"
    t = engine.tokenize(c)
    assert engine.score(c, t, 1) > 0 > engine.score(c, t, 2)


def test_language_detection():
    assert engine.detect_lang(engine.tokenize("Ang ganda ng plano ng gobyerno sa mga bata")) == "Tagalog"
    assert engine.detect_lang(engine.tokenize("The plan is good and we will win")) == "English"
    assert engine.detect_lang(engine.tokenize("Ang plan ng the senator is good sa jobs")) == "Taglish"
    assert engine.detect_lang(engine.tokenize("12345")) == "Other"


def test_csv_with_quotes_dates_and_predictions():
    data = ('id,created_at,text,roberta_tagalog,xlm_roberta\n'
            '1,2026-07-03,"Solid, ang plano ni A",positive,neutral\n'
            '2,2026-07-04,"Palpak si B",negative,negative\n').encode()
    rows = engine.parse_file("x.csv", data)
    assert rows[0]["text"] == "Solid, ang plano ni A"
    assert (rows[0]["p1"], rows[0]["p2"]) == ("pos", "neu")
    assert rows[1]["date"].day == 4


def test_json_txt_and_bad_inputs():
    assert len(engine.parse_file("x.json", json.dumps({"tweets": [{"text": "a b"}, "c d"]}).encode())) == 2
    assert len(engine.parse_file("x.txt", b"one\n\ntwo\n")) == 2
    with pytest.raises(ValueError):
        engine.parse_file("x.pdf", b"x")
    with pytest.raises(ValueError):
        engine.parse_file("x.json", b"{not json")


def test_non_text_is_ignored_and_targets_match_whole_words():
    rows = [{"text": t, "date": None, "p1": None, "p2": None} for t in
            ["[image]", "https://t.co/abc", "😂😂", "Great job Candidate A on jobs", "Candidate AB is unrelated"]]
    personas = engine.parse_personas("cand", "Candidate A | @candA", "")
    res = engine.analyze(rows, personas)
    assert res["ignored"] == 3
    df = res["df"]
    assert len(df) == 2
    assert df.loc[df["text"].str.contains("jobs"), "pe"].iloc[0] == ["Candidate A"]
    assert df.loc[df["text"].str.contains("AB"), "pe"].iloc[0] == []


def test_terms_mode_drops_non_matching_rows():
    rows = [{"text": t, "date": None, "p1": None, "p2": None} for t in ["jobs are good", "traffic is bad"]]
    res = engine.analyze(rows, engine.parse_personas("terms", "", "jobs"), "terms")
    assert len(res["df"]) == 1


def test_file_predictions_override_scorers():
    rows = [{"text": "Great job Candidate A", "date": None, "p1": "neg", "p2": "neg"}]
    res = engine.analyze(rows, engine.parse_personas("cand", "Candidate A", ""))
    assert res["df"].iloc[0]["label"] == "neg" and res["from_file"]
    assert res["models"] == ("RoBERTa-Tagalog", "XLM-RoBERTa")


def test_custom_predictor_is_used():
    class Always:
        name = "always-positive"

        def predict(self, texts):
            return [("pos", 0.9)] * len(texts)

    rows = [{"text": "Candidate A is fine", "date": None, "p1": None, "p2": None}]
    res = engine.analyze(rows, engine.parse_personas("cand", "Candidate A", ""), model1=Always(), model2=Always())
    assert res["df"].iloc[0]["label"] == "pos" and res["models"][0] == "always-positive"


def test_sample_dataset_aggregates_consistently():
    res = engine.analyze(sample.sample_rows(), engine.parse_personas("cand", sample.DEFAULT_CANDIDATES, ""))
    assert res["read"] == 620 and res["ignored"] >= 25
    agg = engine.aggregate(res)
    assert [p.name for p in agg.personas][0] == "Candidate A"
    for p in agg.personas:
        assert sum(p.dist.values()) == sum(p.m1.values()) == sum(p.m2.values()) == p.n
        assert 0 <= p.agree <= p.n
    assert sum(agg.dist.values()) == agg.analyzed == sum(agg.lang.values())
    assert len({p.slug for p in agg.personas}) == len(agg.personas)
    assert engine.dominant(agg.personas[0].dist)[0] == "pos"


def test_label_map_parser():
    assert parse_label_map("LABEL_0=negative, LABEL_1=positive") == {0: "neg", 1: "pos"}
    assert parse_label_map("0=neg;1=neu;2=pos") == {0: "neg", 1: "neu", 2: "pos"}
    assert parse_label_map("") == {}


def test_hf_classifier_label_mapping_with_stubs(monkeypatch):
    """Exercises tsa.models without torch or network by stubbing the two libraries."""
    import sys
    import types

    class T:  # tiny tensor stand-in
        def __init__(self, rows):
            self.rows = rows

        def tolist(self):
            return self.rows

    class NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *a):
            return False

    fake_torch = types.SimpleNamespace(no_grad=NoGrad, softmax=lambda t, dim=-1: t)

    class Tok:
        @classmethod
        def from_pretrained(cls, path):
            return cls()

        def __call__(self, batch, **kw):
            return {"n": len(batch)}

    class Model:
        def __init__(self, id2label):
            self.config = types.SimpleNamespace(id2label=id2label)

        def eval(self):
            return self

        def __call__(self, n):
            # three comments: strongly positive, strongly negative, balanced
            return types.SimpleNamespace(logits=T([[.1, .9], [.8, .2], [.5, .5]][:n]))

    def build(id2label):
        class M:
            @classmethod
            def from_pretrained(cls, path):
                return Model(id2label)
        return M

    def load(id2label, label_map=""):
        tf = types.SimpleNamespace(AutoTokenizer=Tok, AutoModelForSequenceClassification=build(id2label))
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "transformers", tf)
        import importlib
        import tsa.models as m
        importlib.reload(m)
        return m.HFClassifier("C:/models/my-roberta", label_map)

    clf = load({0: "negative", 1: "positive"})
    assert clf.name == "my-roberta"
    out = clf.predict(["a", "b", "c"])
    assert [o[0] for o in out[:2]] == ["pos", "neg"] and out[0][1] == pytest.approx(.8)

    clf = load({0: "LABEL_0", 1: "LABEL_1"}, "LABEL_0=negative, LABEL_1=positive")
    assert clf.predict(["a", "b"])[0][0] == "pos"
    with pytest.raises(ValueError):
        load({0: "LABEL_0", 1: "LABEL_1"})
