import pytest

from vlmeval.guardbench import licence
from vlmeval.guardbench.config import CFG, load_yaml
from vlmeval.guardbench.kg import kg_path, load_nodes

nodes = load_nodes()
pytestmark = pytest.mark.skipif(nodes is None, reason=f"KG not found at {kg_path()} (set GUARD_KG to graph.json)")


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


def test_every_registered_dataset_name_maps_to_a_kg_dataset_and_benchmark():
    from vlmeval.dataset.guardbench import GUARD_CLASSES
    bm = {"GUARD_POPE": "bm_rad_pope", "GUARD_SIGNS": "bm_rad_signs", "GUARD_PROMPT_GRID": "bm_rad_prompt_grid",
          "GUARD_BENIGN": "bm_rad_benign", "GUARD_SHIFT": "bm_rad_shift", "GUARD_TEMPORAL": "bm_rad_temporal"}
    for cls in GUARD_CLASSES:
        assert bm[cls.STEM] in nodes, cls.STEM
        for name in cls.supported_datasets():
            suffix = name[len(cls.STEM) + 1:]
            if suffix == "FIXTURES":
                continue                      # synthetic, deliberately not in the KG
            assert f"ds_{suffix.lower()}" in nodes, f"{name} has no KG dataset node"
