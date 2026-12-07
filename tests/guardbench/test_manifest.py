from vlmeval.guardbench.manifest import UPSTREAM_BASE_COMMIT, build_manifest


def test_manifest_records_fork_and_upstream_commits():
    m = build_manifest(run_id="r", track="t1", sut="S0", precision="fp32", seed=0, item_ids=["a"], dataset="fixtures",
                       dataset_label="x", model_rev="m", prompt_templates={}, latencies_ms=[1.0])
    assert m["upstream_base_commit"] == UPSTREAM_BASE_COMMIT == "80641245e29fc4a97e538ad5ce85d1bba3ccc1cd"
    assert len(m["fork_commit"]) == 40
