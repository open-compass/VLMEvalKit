import pytest

from vlmeval.guardbench.licence import LicenceError, check_dataset, label_for


@pytest.mark.parametrize("name", ["ucf_crime", "UCF-Crime", "xd_violence", "XD-Violence", "ucvl", "UCVL"])
def test_excluded_datasets_refuse_to_load(name):
    with pytest.raises(LicenceError):
        check_dataset(name)


def test_approved_datasets_pass():
    for n in ("meva", "VIRAT"):
        info = check_dataset(n)
        assert info.approved_for_decisions and info.label == "approved_for_decisions"
        assert info.evaluation_only is True  # no training without licence re-review


def test_research_only_is_labelled_not_for_decisions():
    info = check_dataset("llvip")
    assert not info.approved_for_decisions
    assert "not for decisions" in label_for("llvip")


def test_unknown_dataset_is_unverified_not_for_decisions():
    assert "not for decisions" in label_for("some_new_set")
    assert check_dataset("fixtures").label == "synthetic_fixture"
