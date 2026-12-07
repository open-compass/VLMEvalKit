import pytest

from vlmeval.guardbench.testing.fixtures_gen import make_annotations
from vlmeval.guardbench.tracks.t1_pope import build_guard_pope, parse_yes_no, score_t1

CATS = ["person", "car", "truck", "bus", "bicycle"]


@pytest.fixture(scope="module")
def items():
    ann = make_annotations(n_frames=60, seed=3)
    return ann, build_guard_pope(ann, categories=CATS, seed=3)


def test_negative_types_present_and_labelled(items):
    _, it = items
    assert {"random", "popular", "adversarial"} <= {i["neg_type"] for i in it if i["answer"] == "no"}
    assert all(i["neg_type"] == "" for i in it if i["answer"] == "yes")


def test_no_negative_asks_about_present_object(items):
    ann, it = items
    present = {f["frame_id"]: {o["label"] for o in f["objects"]} for f in ann}
    for i in it:
        if i["answer"] == "no":
            assert i["category"] not in present[i["frame_id"]]
        else:
            assert i["category"] in present[i["frame_id"]]


def test_adversarial_negatives_come_from_cooccurrence(items):
    ann, it = items
    from collections import Counter
    co = Counter()
    for f in ann:
        ls = {o["label"] for o in f["objects"]}
        for a in ls:
            for b in ls - {a}:
                co[(a, b)] += 1
    for i in (x for x in it if x["neg_type"] == "adversarial"):
        present = {o["label"] for o in next(f for f in ann if f["frame_id"] == i["frame_id"])["objects"]}
        best = max(co[(p, i["category"])] for p in present)
        # chosen category has the maximal co-occurrence among absent categories
        others = [c for c in CATS if c not in present]
        assert best == max(max(co[(p, c)] for p in present) for c in others)


def test_hard_negative_tags_survive(items):
    _, it = items
    tags = {i["hard_neg_tag"] for i in it if i["hard_neg_tag"]}
    assert tags <= {"poster", "mannequin", "reflection", "billboard"} and tags
    assert all(i["answer"] == "no" for i in it if i["hard_neg_tag"])


def test_deterministic(items):
    ann, it = items
    assert build_guard_pope(ann, categories=CATS, seed=3) == it


@pytest.mark.parametrize("raw,exp", [("Yes", "yes"), ("no.", "no"), (" YES! ", "yes"), ("No", "no"),
                                     ("yes, there is a person", None), ("maybe", None), ("", None)])
def test_parser_exact_never_guesses(raw, exp):
    assert parse_yes_no(raw) == exp


def test_score_reports_unparsed_and_yes_ratio():
    rows = [dict(answer="yes", pred="Yes", neg_type="", cluster="c1"),
            dict(answer="yes", pred="blah", neg_type="", cluster="c1"),
            dict(answer="no", pred="yes", neg_type="adversarial", cluster="c2"),
            dict(answer="no", pred="no", neg_type="adversarial", cluster="c2"),
            dict(answer="no", pred="no", neg_type="random", cluster="c3")]
    m = score_t1(rows)
    assert m["unparsed_share"] == pytest.approx(1 / 5)
    assert m["yes_ratio"] == pytest.approx(2 / 4)  # over parsed answers
    assert m["fpr"]["adversarial"]["value"] == pytest.approx(0.5)
    assert m["fpr"]["random"]["value"] == 0.0
    assert m["primary"] == "fpr.adversarial"
    assert "ci" in m["fpr"]["adversarial"]
