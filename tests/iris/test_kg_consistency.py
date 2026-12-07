import pytest
from vlmeval.iris.kg import load_nodes, kg_path
from vlmeval.iris.config import CFG, load_yaml
from vlmeval.iris import licence

nodes = load_nodes()
pytestmark = pytest.mark.skipif(nodes is None, reason=f"KG not found at {kg_path()} (set IRIS_KG to graph.json)")


def test_all_config_ids_exist_in_kg():
    t = load_yaml(CFG / "tracks.yaml")
    ids = []
    for k, v in t.items():
        if k == "datasets_used": ids += v; continue
        ids += [v["track"], v["benchmark"], *v.get("also", []), *v.get("amends", []), *v["metrics"]]
    import glob
    for f in glob.glob(str(CFG / "sut" / "*.yaml")): ids += load_yaml(f).get("kg_refs", [])
    missing = [i for i in ids if i not in nodes]
    assert not missing, missing


def test_licence_table_matches_kg():
    for n in nodes.values():
        if n["type"] != "Dataset": continue
        key = n["id"].removeprefix("ds_")
        if n["licence_status"] == "excluded":
            with pytest.raises(licence.LicenceError): licence.check_dataset(key)
        else:
            assert licence.check_dataset(key).approved_for_decisions == n["approved_for_decisions"], key


def test_thresholds_are_proposals_in_config_and_kg():
    th = load_yaml(CFG / "thresholds.yaml")
    assert all(x["status"] == "proposal" for v in th.values() for x in v)
    assert all(nodes[f"track_{t}"]["status"] == "proposal" for t in th)
