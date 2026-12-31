import importlib.util
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

# Load the reporting helper without importing the model and dataset registries.
path = Path(__file__).parents[1] / 'vlmeval/dataset/utils/multiple_choice.py'
spec = importlib.util.spec_from_file_location('multiple_choice', path)
mcq = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {'vlmeval.smp': Mock(), 'vlmeval.smp.vlm': Mock(), 'vlmeval.utils': Mock()}):
    spec.loader.exec_module(mcq)


def test_mmsci_single_setting():
    df = pd.DataFrame({
        'subject': ['Biology', 'Biology'],
        'category': ['Life', 'Life'],
        'setting': ['SubFig2Cap', 'SubFig2Cap'],
        'hit': [0, 1],
    })
    report = mcq.report_acc_MMSci(df)
    assert list(report) == ['subject', 'Fig2Cap', 'SubFig2Cap', 'SubCap2Fig', 'Avg']
    assert report['subject'].tolist() == ['Biology', 'CATEGORY_Life', 'Overall']
    assert report[['Fig2Cap', 'SubCap2Fig']].isna().all().all()
    assert (report[['SubFig2Cap', 'Avg']] == 0.5).all().all()


def test_mmsci_average_weights_settings_equally():
    df = pd.DataFrame({
        'subject': ['Biology'] * 3,
        'category': ['Life'] * 3,
        'setting': ['Fig2Cap', 'SubCap2Fig', 'SubCap2Fig'],
        'hit': [0, 1, 1],
    })
    report = mcq.report_acc_MMSci(df)
    assert report['SubFig2Cap'].isna().all()
    assert (report['Avg'] == 0.5).all()
