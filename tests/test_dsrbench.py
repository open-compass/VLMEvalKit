import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest


@pytest.fixture
def dsrbench(tmp_path, monkeypatch):
    # Load just the dataset, without the model registry or a video decoder.
    modules = {
        'decord': SimpleNamespace(),
        'huggingface_hub': SimpleNamespace(snapshot_download=Mock()),
        'vlmeval.smp': SimpleNamespace(LMUDataRoot=lambda: str(tmp_path), get_cache_path=Mock(), load=None),
        'vlmeval.dataset.video_base': SimpleNamespace(VideoBaseDataset=object),
    }
    path = Path(__file__).resolve().parents[1] / 'vlmeval/dataset/dsrbench.py'
    spec = importlib.util.spec_from_file_location('vlmeval.dataset.dsrbench', path)
    module = importlib.util.module_from_spec(spec)
    for name, dependency in modules.items():
        monkeypatch.setitem(sys.modules, name, dependency)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('partial_cache', [False, True], ids=['empty', 'incomplete'])
def test_download_dsrbench_populates_and_reuses_cache(dsrbench, tmp_path, partial_cache):
    repo_id = 'lmms-lab-si/EASI-Leaderboard-Data'
    snapshot = tmp_path / 'snapshot'
    raw_data = snapshot / 'raw_data'
    raw_data.mkdir(parents=True)
    with ZipFile(raw_data / 'dsr-bench.zip', 'w') as archive:
        archive.writestr('dsr-bench/clip.mp4', b'video')

    dsrbench.get_cache_path.return_value = str(tmp_path) if partial_cache else None
    dsrbench.snapshot_download.return_value = str(snapshot)
    dataset = dsrbench.DSRBench.__new__(dsrbench.DSRBench)
    root = dataset.download_dsrbench(repo_id)
    assert Path(root) == raw_data / 'dsr-bench'
    assert (Path(root) / 'clip.mp4').read_bytes() == b'video'
    assert (raw_data / '.dsrbench_extracted').is_file()

    dsrbench.get_cache_path.return_value = str(snapshot)
    assert dataset.download_dsrbench(repo_id) == root
    dsrbench.snapshot_download.assert_called_once_with(
        repo_id=repo_id, repo_type='dataset', allow_patterns=['raw_data/dsr-bench.zip']
    )
