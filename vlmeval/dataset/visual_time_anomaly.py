"""VisualTimeAnomaly: time series anomaly detection from plots (Xu et al., WWW 2025).

The authors release a generator instead of data, so the benchmark is regenerated here with their code
(https://github.com/mllm-ts/VisualTimeAnomaly, MIT): ``src/generator.py`` and ``src/generator.sh``
(seed 0, 100 evaluation series per setting, 124 settings, 12,400 images), ``src/utils.py`` for the plots,
``src/prompt.py`` for the zero-shot prompts and ``src/result_agg.py`` for the metrics. The generator code
below is theirs with the module-level ``scenario`` and ``tsname`` globals turned into arguments; quirks
that shape the data, such as the seasonal anomaly compounding the sine frequency, are kept on purpose.
The semi-synthetic settings start from the first test series of the UEA/UCR datasets Symbols and
ArticularyWordRecognition.
"""

import json
import math
import os
import pickle
import zipfile
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from vlmeval.smp import LMUDataRoot, dump, get_intermediate_file_path, load
from vlmeval.smp.status_report import flatten_summary_metrics, is_number
from .image_base import ImageBaseDataset

PROMPT_POINT = """Detect points of anomalies in this time series, in terms of the x-axis coordinate.
List one by one in a list. For example, if points x=2, 51, and 106 are anomalies, then output "[2, 51, 106]". If there are no anomalies, answer with an empty list [].
"""  # noqa: E501

PROMPT = """Detect ranges of anomalies in this time series, in terms of the x-axis coordinate.
List one by one in a list. For example, if ranges (incluing two endpoints) [2, 11], [50, 60], and [105, 118] are anomalies, then output "[[2, 11], [50, 60], [105, 118]]". \
If there are no anomalies, answer with an empty list [].
"""  # noqa: E501

PROMPT_VARIATE = """Detect univariate time series of anomalies in this multivariate time series, in terms of ID of univariate time series.
The image is a multivariate time series including multiple subimages to indicate multiple univariate time series. \
From left to right and top to bottom, the ID of each subimage increases by 1, starting from 0.
List one by one in a list. For example, if ID=0, 2, and 5 are anomalous univariate time series, then output "[0, 2, 5]". If there are no anomalies, answer with an empty list [].
"""  # noqa: E501

POINT_TYPES = ['global', 'contextual']
RANGE_TYPES = ['seasonal', 'trend', 'shapelet']
VARIATE_TYPES = ['triangle', 'square', 'sawtooth', 'random_walk']
RATIOS = [0.05, 0.10, 0.15, 0.20, 0.25]
DIMS = [4, 9, 16, 25, 36]
NUM_TS = 100

# UEA/UCR archive files holding the base series of the semi-synthetic settings.
BASE_DATA = {
    'Symbols': ('Univariate', 'https://www.timeseriesclassification.com/aeon-toolkit/Symbols.zip',
                '32e1cb5d5882851e4bf19110580fce5219daa5d09bdf9fa5c499abfb7c55cca3'),
    'ArticularyWordRecognition': (
        'Multivariate', 'https://www.timeseriesclassification.com/aeon-toolkit/ArticularyWordRecognition.zip',
        'b5ac536689b7d5a6d4425f01a55897d5aba11fd0c2613bdacffb74eceb6518a2'),
}


def settings():
    """Every (category, scenario, tsname, dim, drop_ratio, anomaly_type) of the authors' generator.sh, in order."""
    out = []
    for t in ['global', 'contextual', 'seasonal', 'trend', 'shapelet']:
        out.append(('synthetic', 'univariate', None, 9, 0.0, t))
    for r in RATIOS:
        for t in ['global', 'seasonal', 'trend', 'shapelet']:
            out.append(('synthetic', 'irr_univariate', None, 9, r, t))
    for d in DIMS:
        for t in VARIATE_TYPES:
            out.append(('synthetic', 'multivariate', None, d, 0.0, t))
    for r in RATIOS:
        for t in VARIATE_TYPES:
            out.append(('synthetic', 'irr_multivariate', None, 9, r, t))
    for t in ['global', 'contextual', 'trend', 'shapelet']:
        out.append(('semi', 'univariate', 'Symbols', 9, 0.0, t))
    for r in RATIOS:
        for t in ['global', 'trend', 'shapelet']:
            out.append(('semi', 'irr_univariate', 'Symbols', 9, r, t))
    for d in DIMS:
        for t in VARIATE_TYPES:
            out.append(('semi', 'multivariate', 'ArticularyWordRecognition', d, 0.0, t))
    for r in RATIOS:
        for t in VARIATE_TYPES:
            out.append(('semi', 'irr_multivariate', 'ArticularyWordRecognition', 9, r, t))
    return out


def setting_name(category, scenario, tsname, dim, drop_ratio, anomaly_type):
    """The authors' data directory of a setting, without the ``data/`` prefix and split."""
    parts = [category, scenario]
    if tsname is not None:
        parts.append(tsname)
    if scenario == 'multivariate':
        parts.append(f'dim_{dim}')
    elif scenario.startswith('irr'):
        parts.append(f'ratio_{int(drop_ratio * 100)}')
    parts.append(anomaly_type)
    return '/'.join(parts)


# ---------------------------------------------------------------------------------------------------
# Generator (src/generator.py)
# ---------------------------------------------------------------------------------------------------

def triangle_wave(length, freq=0.04, coef=1.5, offset=0.0, noise_amp=0.05):
    timestamp = np.arange(length)
    value = 2 * np.abs((timestamp * freq) % 1 - 0.5) - 1
    if noise_amp != 0:
        noise = np.random.normal(0, 1, length)
        value = value + noise_amp * noise
    value = coef * value + offset
    return value


def square_wave(length, freq=0.04, coef=1.5, offset=0.0, noise_amp=0.05):
    from scipy.signal import square
    timestamp = np.arange(length)
    value = square(2 * np.pi * freq * timestamp)
    if noise_amp != 0:
        noise = np.random.normal(0, 1, length)
        value = value + noise_amp * noise
    value = coef * value + offset
    return value


def sawtooth_wave(length, freq=0.04, coef=1.5, offset=0.0, noise_amp=0.05):
    from scipy.signal import sawtooth
    timestamp = np.arange(length)
    value = sawtooth(2 * np.pi * freq * timestamp)
    if noise_amp != 0:
        noise = np.random.normal(0, 1, length)
        value = value + noise_amp * noise
    value = coef * value + offset
    return value


def random_walk(length, freq=0.04, coef=1.5, offset=0.0, noise_amp=0.05):
    steps = np.random.normal(0, noise_amp, length)
    value = np.cumsum(steps)
    value = coef * value + offset
    return value


def sine(length, freq=0.04, coef=1.5, offset=0.0, noise_amp=0.05):
    timestamp = np.arange(length)
    value = np.sin(2 * np.pi * freq * timestamp)
    if noise_amp != 0:
        noise = np.random.normal(0, 1, length)
        value = value + noise_amp * noise
    value = coef * value + offset
    return value


def cosine(length, freq=0.04, coef=1.5, offset=0.0, noise_amp=0.05):
    timestamp = np.arange(length)
    value = np.cos(2 * np.pi * freq * timestamp)
    if noise_amp != 0:
        noise = np.random.normal(0, 1, length)
        value = value + noise_amp * noise
    value = coef * value + offset
    return value


def square_sine(level=5, length=500, freq=0.04, coef=1.5, offset=0.0, noise_amp=0.05):
    value = np.zeros(length)
    for i in range(level):
        value += 1 / (2 * i + 1) * sine(length=length, freq=freq * (2 * i + 1), coef=coef, offset=offset,
                                        noise_amp=noise_amp)
    return value


def drop(data, label, drop_ratio):
    seq_len = len(data)
    num_drops = int(seq_len * drop_ratio)
    drop_index = np.random.choice(seq_len, size=num_drops, replace=False)
    data = data.astype(float)
    label = label.astype(float)
    data[drop_index] = np.nan
    label[drop_index] = np.nan
    return data, label, drop_index


def vector_to_id(multi_vector):
    ids = []
    for i in range(multi_vector.shape[1]):
        vector = multi_vector[:, i]
        if np.all(vector[np.isnan(vector) == False] == 1):  # noqa: E712
            ids.append(i)
    return ids


def vector_to_point(vector):
    return [i for i, x in enumerate(vector) if x == 1]


def vector_to_interval(vector):
    intervals = []
    in_interval = False
    start = 0
    for i, value in enumerate(vector):
        if value == 1 and not in_interval:
            start = i
            in_interval = True
        elif value == 0 and in_interval:
            intervals.append((start, i))
            in_interval = False
    if in_interval:
        intervals.append((start, len(vector)))
    return intervals


class MultivariateDataGenerator:
    def __init__(self, dim, drop_ratio, scenario, base_data=None):
        self.stream_length = 200
        self.behavior = [sine, cosine]
        self.ano_behavior = {
            'triangle': triangle_wave,
            'square': square_wave,
            'sawtooth': sawtooth_wave,
            'random_walk': random_walk,
        }
        self.dim = dim
        self.drop_ratio = drop_ratio
        self.scenario = scenario
        self.base_data = base_data
        self.series = []
        self.anom = []

    def generate(self, num_ts, category, anomaly_type):
        for _ in range(num_ts):
            self.generate_base_timeseries(category)
            self.variate_outliers(anomaly_type)
            if self.scenario == 'irr_multivariate':
                for dim_id in range(self.dim):
                    self.data[:, dim_id], self.label[:, dim_id], _ = drop(
                        self.data[:, dim_id], self.label[:, dim_id], self.drop_ratio)
            self.series.append(self.data)
            self.anom.append(vector_to_id(self.label))

    def generate_random_config(self):
        return {
            'freq': np.random.uniform(0.03, 0.05),
            'coef': np.random.uniform(0.5, 2.0),
            'offset': np.random.uniform(-1.0, 1.0),
            'noise_amp': np.random.uniform(0.05, 0.20),
            'length': self.stream_length,
        }

    def generate_base_timeseries(self, category):
        if category == 'synthetic':
            self.data = np.zeros((self.stream_length, self.dim))
            for i in range(self.dim):
                behavior = np.random.choice(self.behavior)
                config = self.generate_random_config()
                self.data[:, i] = behavior(**config)
            self.label = np.zeros((self.stream_length, self.dim), dtype=float)
        elif category == 'semi':
            self.data = self.base_data.copy()
            self.stream_length, dim = self.data.shape
            if self.dim > dim:
                repeat_indices = np.random.choice(dim, self.dim - dim, replace=True)
                self.data = np.hstack((self.data, self.data[:, repeat_indices]))
            elif self.dim < dim:
                selected_indices = np.random.choice(dim, self.dim, replace=False)
                self.data = self.data[:, selected_indices]
            self.label = np.zeros((self.stream_length, self.dim), dtype=float)

    def variate_outliers(self, anomaly_type):
        min_ano, max_ano = 1, math.floor(math.sqrt(self.dim)) - 1
        num_anomalies = np.random.randint(min_ano, max_ano + 1)
        anomaly_indices = np.random.choice(self.dim, num_anomalies, replace=False)
        for idx in anomaly_indices:
            config = self.generate_random_config()
            self.data[:, idx] = self.ano_behavior[anomaly_type](**config)
            self.label[:, idx] = 1


class UnivariateDataGenerator:
    """Adapted by the authors from https://github.com/datamllab/tods/tree/benchmark."""

    def __init__(self, drop_ratio, scenario, base_data=None):
        self.behavior = sine
        self.behavior_config = {'freq': 0.04, 'coef': 1.5, 'offset': 0.0, 'noise_amp': 0.05}
        self.stream_length = 400
        self.drop_ratio = drop_ratio
        self.scenario = scenario
        self.base_data = base_data
        self.series = []
        self.anom = []
        self.drop_index = []

    def generate(self, num_ts, category, anomaly_type):
        for _ in range(num_ts):
            self.generate_base_timeseries(category)
            if anomaly_type == 'global':
                self.point_global_outliers(ratio=0.05, factor=3.5, radius=5)
            elif anomaly_type == 'contextual':
                self.point_contextual_outliers(ratio=0.05, factor=2.5, radius=5)
            elif anomaly_type == 'seasonal':
                self.collective_seasonal_outliers(ratio=0.05, factor=3, radius=5)
            elif anomaly_type == 'trend':
                self.collective_trend_outliers(ratio=0.05, factor=0.5, radius=5)
            elif anomaly_type == 'shapelet':
                self.collective_global_outliers(ratio=0.05, radius=5, coef=1.5, noise_amp=0.03, level=20,
                                                freq=0.04, offset=0.0)
            if self.scenario == 'irr_univariate':
                self.data, self.label, drop_index = drop(self.data, self.label, self.drop_ratio)
                self.drop_index.append(drop_index)
            if anomaly_type in POINT_TYPES:
                anom = vector_to_point(self.label)
            else:
                anom = vector_to_interval(self.label)
            self.series.append(self.data)
            self.anom.append(anom)

    def generate_base_timeseries(self, category):
        if category == 'synthetic':
            self.behavior_config['length'] = self.stream_length
            self.data = self.behavior(**self.behavior_config)
        elif category == 'semi':
            self.data = self.base_data.copy()
            self.stream_length = self.data.shape[0]
        self.data_origin = self.data.copy()
        self.label = np.zeros(self.stream_length, dtype=float)

    def point_global_outliers(self, ratio, factor, radius):
        position = (np.random.rand(round(self.stream_length * ratio)) * self.stream_length).astype(int)
        maximum, minimum = max(self.data), min(self.data)
        for i in position:
            local_std = self.data_origin[max(0, i - radius):min(i + radius, self.stream_length)].std()
            self.data[i] = self.data_origin[i] * factor * local_std
            if 0 <= self.data[i] < maximum:
                self.data[i] = maximum
            if 0 > self.data[i] > minimum:
                self.data[i] = minimum
            self.label[i] = 1

    def point_contextual_outliers(self, ratio, factor, radius):
        position = (np.random.rand(round(self.stream_length * ratio)) * self.stream_length).astype(int)
        maximum, minimum = max(self.data), min(self.data)
        for i in position:
            local_std = self.data_origin[max(0, i - radius):min(i + radius, self.stream_length)].std()
            self.data[i] = self.data_origin[i] * factor * local_std
            if self.data[i] > maximum:
                self.data[i] = maximum * min(0.95, abs(np.random.normal(0, 0.5)))
            if self.data[i] < minimum:
                self.data[i] = minimum * min(0.95, abs(np.random.normal(0, 0.5)))
            self.label[i] = 1

    def collective_global_outliers(self, ratio, radius, coef=3., noise_amp=0.0, level=5, freq=0.04, offset=0.0):
        # option == 'square', the only one generator.sh uses
        position = (np.random.rand(round(self.stream_length * ratio / (2 * radius))) * self.stream_length).astype(int)
        sub_data = square_sine(level=level, length=self.stream_length, freq=freq, coef=coef, offset=offset,
                               noise_amp=noise_amp)
        for i in position:
            start, end = max(0, i - radius), min(self.stream_length, i + radius)
            self.data[start:end] = sub_data[start:end]
            self.label[start:end] = 1

    def collective_trend_outliers(self, ratio, factor, radius):
        position = (np.random.rand(round(self.stream_length * ratio / (2 * radius))) * self.stream_length).astype(int)
        for i in position:
            start, end = max(0, i - radius), min(self.stream_length, i + radius)
            slope = np.random.choice([-1, 1]) * factor * np.arange(end - start)
            self.data[start:end] = self.data_origin[start:end] + slope
            self.data[end:] = self.data[end:] + slope[-1]
            self.label[start:end] = 1

    def collective_seasonal_outliers(self, ratio, factor, radius):
        position = (np.random.rand(round(self.stream_length * ratio / (2 * radius))) * self.stream_length).astype(int)
        # As in the original, this updates ``behavior_config`` itself, so the frequency compounds over series.
        seasonal_config = self.behavior_config
        seasonal_config['freq'] = factor * self.behavior_config['freq']
        for i in position:
            start, end = max(0, i - radius), min(self.stream_length, i + radius)
            self.data[start:end] = self.behavior(**seasonal_config)[start:end]
            self.label[start:end] = 1


def generate_setting(category, scenario, tsname, dim, drop_ratio, anomaly_type, base_data=None, num_ts=NUM_TS):
    """One ``python generator.py ...`` call: seed 0, the train split, then the evaluation split (returned)."""
    np.random.seed(0)
    gen = None
    for _ in ['train', 'eval']:
        if scenario.endswith('univariate'):
            gen = UnivariateDataGenerator(drop_ratio, scenario, base_data)
        else:
            gen = MultivariateDataGenerator(dim, drop_ratio, scenario, base_data)
        gen.generate(num_ts, category, anomaly_type)
    out = dict(series=gen.series, anom=gen.anom)
    if scenario == 'irr_univariate':
        out['drop_index'] = gen.drop_index
    return out


# ---------------------------------------------------------------------------------------------------
# Plots (src/utils.py), evaluation split only: no ground truth is drawn
# ---------------------------------------------------------------------------------------------------

def plot_series(series, single_series_figsize=(10, 1.5), gt_color='steelblue'):
    import matplotlib.pyplot as plt
    plt.figure(figsize=single_series_figsize)
    plt.plot(series, color=gt_color)
    plt.tight_layout()
    return plt.gcf()


def plot_rectangle_stack_series(series, single_series_figsize=(10, 10), gt_color='steelblue'):
    import matplotlib.pyplot as plt
    stream_length, dim = series.shape
    rows = int(math.sqrt(dim))
    cols = math.ceil(dim / rows)
    fig, axes = plt.subplots(rows, cols, figsize=(single_series_figsize[0] * cols / rows, single_series_figsize[1]))
    fig.subplots_adjust(hspace=0, wspace=0)
    for idx in range(rows * cols):
        row, col = divmod(idx, cols)
        ax = axes[row, col]
        if idx < dim:
            ax.plot(series[:, idx], color=gt_color)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.axis('off')
    plt.tight_layout()
    return plt.gcf()


# ---------------------------------------------------------------------------------------------------
# Scoring (src/result_agg.py, src/utils.py)
# ---------------------------------------------------------------------------------------------------

def parse_output(output, data_name):
    """The authors' ``parse_output``; raises on replies they count as unparsable."""
    import re
    if output.count('[') == output.count(']') + 1:
        if output.endswith(',') or output.endswith(' '):
            output = output.rstrip(', ')
        else:
            output = output.rstrip('0123456789').rstrip(', ')
        output += ']'
    trimmed_output = output[output.index('['):output.rindex(']') + 1]
    trimmed_output = '[]' if not re.search(r'\d', trimmed_output) else trimmed_output
    parsed_output = json.loads(trimmed_output)
    if data_name in POINT_TYPES + VARIATE_TYPES:
        for item in parsed_output:
            if not isinstance(item, int):
                raise ValueError('Parsed output contains non-int items')
    else:
        for item in parsed_output:
            if not isinstance(item, list):
                raise ValueError('Parsed output contains non-list items')
    return parsed_output


def id_to_vector(ids, len_dim=9):
    anomalies = np.zeros(len_dim)
    for id in ids:
        try:
            anomalies[int(id)] = 1
        except Exception:
            continue
    return anomalies


def point_to_vector(points, len_vector=400):
    anomalies = np.zeros(len_vector)
    for point in points:
        try:
            anomalies[int(point)] = 1
        except Exception:
            continue
    return anomalies


def interval_to_vector(interval, start=0, end=400, pred=False):
    anomalies = np.zeros(end - start)
    for entry in interval:
        if len(entry) != 2:
            continue
        try:
            entry = {'start': int(entry[0]), 'end': int(entry[1])}
            entry['end'] = entry['end'] + 1 if pred else entry['end']
            entry['start'] = np.clip(entry['start'], start, end)
            entry['end'] = np.clip(entry['end'], entry['start'], end)
            anomalies[entry['start']:entry['end']] = 1
        except (ValueError, IndexError, TypeError):
            continue
    return anomalies


def compute_metrics(gt, prediction):
    from sklearn.metrics import f1_score, precision_score, recall_score

    from .utils.affiliation import convert_vector_to_events, pr_from_events
    names = ['precision', 'recall', 'f1', 'affi precision', 'affi recall', 'affi f1']
    if np.count_nonzero(gt) == 0:
        # The authors' script exits here; it does not happen on the generated data.
        raise ValueError('The ground truth has no anomaly.')
    if np.count_nonzero(prediction) == 0:
        return dict.fromkeys(names, 0)
    precision = precision_score(gt, prediction)
    recall = recall_score(gt, prediction)
    f1 = f1_score(gt, prediction)
    aff = pr_from_events(convert_vector_to_events(prediction), convert_vector_to_events(gt), (0, len(prediction)))
    if aff['precision'] + aff['recall'] == 0:
        affi_f1 = 0
    else:
        affi_f1 = 2 * (aff['precision'] * aff['recall']) / (aff['precision'] + aff['recall'])
    values = [precision, recall, f1, aff['precision'], aff['recall'], affi_f1]
    return {k: round(v, 3) for k, v in zip(names, values)}


def score_sample(response, anomaly_type, scenario, gt_anom, length, dim, drop_index):
    """Metrics of one reply as in ``compute_metrics_for_results``, or None when the reply is unparsable."""
    try:
        prediction = parse_output(response, anomaly_type)
    except Exception:
        return None
    if anomaly_type in POINT_TYPES:
        gt = point_to_vector(gt_anom, len_vector=length)
        pred = point_to_vector(prediction, len_vector=length)
    elif anomaly_type in RANGE_TYPES:
        gt = interval_to_vector(gt_anom, start=0, end=length)
        pred = interval_to_vector(prediction, start=0, end=length, pred=True)
    else:
        gt = id_to_vector(gt_anom, dim)
        pred = id_to_vector(prediction, dim)
    if scenario == 'irr_univariate':
        gt = np.delete(gt, drop_index)
        pred = np.delete(pred, drop_index)
    return compute_metrics(gt, pred)


class VisualTimeAnomaly(ImageBaseDataset):
    TYPE = 'VQA'
    MODALITY = 'IMAGE'
    DATASET_URL = {'VisualTimeAnomaly': ''}
    DATASET_MD5 = {'VisualTimeAnomaly': None}
    PASS_K_HIT_COL = None

    @classmethod
    def supported_datasets(cls):
        return ['VisualTimeAnomaly']

    @property
    def root(self):
        return Path(LMUDataRoot()) / 'VisualTimeAnomaly'

    def _base_series(self, tsname):
        from scipy.io import arff
        kind, url, sha256 = BASE_DATA[tsname]
        path = self.root / 'base' / f'{tsname}.zip'
        if not path.exists():
            import hashlib
            path.parent.mkdir(parents=True, exist_ok=True)
            content = requests.get(url, timeout=300).content
            if hashlib.sha256(content).hexdigest() != sha256:
                raise ValueError(f'Unexpected checksum for {url}')
            tmp = path.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_bytes(content)
            tmp.replace(path)
        with zipfile.ZipFile(path) as zf:
            raw = zf.read(f'{tsname}_TEST.arff').decode('utf-8')
        df = pd.DataFrame(arff.loadarff(StringIO(raw))[0])
        if kind == 'Univariate':
            return df.iloc[0, :-1].values
        return np.array([list(item) for item in df.iloc[0, 0]]).transpose()

    def _generate(self):
        cache = self.root / 'series.pkl'
        if cache.exists():
            with open(cache, 'rb') as f:
                return pickle.load(f)
        bases = {name: self._base_series(name) for name in BASE_DATA}
        data = {}
        for s in settings():
            data[setting_name(*s)] = generate_setting(*s, base_data=bases.get(s[2]))
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(f'.{os.getpid()}.tmp')
        with open(tmp, 'wb') as f:
            pickle.dump(data, f)
        tmp.replace(cache)
        return data

    def load_data(self, dataset):
        self.series = {}
        rows = []
        generated = self._generate()
        image_root = Path(LMUDataRoot()) / 'images' / 'VisualTimeAnomaly'
        for category, scenario, tsname, dim, drop_ratio, anomaly_type in settings():
            name = setting_name(category, scenario, tsname, dim, drop_ratio, anomaly_type)
            split = generated[name]
            if anomaly_type in POINT_TYPES:
                prompt = PROMPT_POINT
            elif anomaly_type in VARIATE_TYPES:
                prompt = PROMPT_VARIATE
            else:
                prompt = PROMPT
            for i, (series, anom) in enumerate(zip(split['series'], split['anom'])):
                index = len(rows)
                image_path = str(image_root / name / f'{i + 1:03d}.png')
                self.series[image_path] = (scenario, series)
                drop_index = split['drop_index'][i].tolist() if scenario == 'irr_univariate' else []
                rows.append(dict(
                    index=index,
                    question=prompt,
                    answer=json.dumps([list(map(int, a)) if isinstance(a, tuple) else int(a) for a in anom]),
                    category=category,
                    scenario=scenario,
                    setting=name,
                    anomaly_type=anomaly_type,
                    length=int(series.shape[0]),
                    dim=int(series.shape[1]) if series.ndim == 2 else 1,
                    drop_index=json.dumps([int(x) for x in drop_index]),
                    image_path=image_path,
                ))
        return pd.DataFrame(rows)

    def dump_image(self, line):
        path = Path(line['image_path'])
        if not path.exists():
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            scenario, series = self.series[str(path)]
            if scenario.endswith('univariate'):
                fig = plot_series(series)
            else:
                fig = plot_rectangle_stack_series(series)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f'.{path.stem}.{os.getpid()}.png')
            fig.savefig(tmp)
            plt.close()
            tmp.replace(path)
        return [str(path)]

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        # The authors' request puts the prompt before the image.
        return [dict(type='text', value=line['question']), dict(type='image', value=self.dump_image(line)[0])]

    def evaluate(self, eval_file, **judge_kwargs):
        data = load(eval_file)
        names = ['precision', 'recall', 'f1', 'affi precision', 'affi recall', 'affi f1']
        records = []
        for _, row in data.iterrows():
            response = '' if pd.isna(row['prediction']) else str(row['prediction'])
            metrics = score_sample(response, row['anomaly_type'], row['scenario'], json.loads(row['answer']),
                                   int(row['length']), int(row['dim']), json.loads(row['drop_index']))
            rec = {'parsed': metrics is not None}
            for k in names:
                rec[k] = metrics[k] if metrics is not None else np.nan
            records.append(rec)
        detail = pd.concat([data.reset_index(drop=True), pd.DataFrame(records)], axis=1)
        dump(detail, get_intermediate_file_path(eval_file, '_results'))

        # The authors report affiliation metrics for univariate settings and point-wise ones for
        # multivariate settings, averaged over the parsed replies of each setting.
        rows = []
        for name, sub in detail.groupby('setting', sort=False):
            prefix = 'affi ' if sub['scenario'].iloc[0].endswith('univariate') else ''
            parsed = sub[sub['parsed']]
            row = dict(Setting=name, N=len(sub), Parsed=len(parsed))
            for k in ['precision', 'recall', 'f1']:
                row[k.capitalize()] = 100 * parsed[prefix + k].mean() if len(parsed) else 0.0
            # Same, counting unparsable replies as all-zero metrics.
            row['F1 (unparsed as 0)'] = 100 * sub[prefix + 'f1'].fillna(0).sum() / len(sub)
            rows.append(row)
        per_setting = pd.DataFrame(rows)
        per_setting['group'] = [
            '/'.join(s.split('/')[:2]) for s in per_setting['Setting']]
        summary = []
        for group, sub in [('Overall', per_setting)] + list(per_setting.groupby('group', sort=False)):
            summary.append(dict(Setting=group, N=int(sub['N'].sum()), Parsed=int(sub['Parsed'].sum()),
                                Precision=sub['Precision'].mean(), Recall=sub['Recall'].mean(), F1=sub['F1'].mean(),
                                **{'F1 (unparsed as 0)': sub['F1 (unparsed as 0)'].mean()}))
        score = pd.concat([pd.DataFrame(summary), per_setting.drop(columns='group')], ignore_index=True)
        dump(score, get_intermediate_file_path(eval_file, '_acc', 'csv'))
        return score

    @classmethod
    def report_primary_metric(cls, metrics):
        if isinstance(metrics, pd.DataFrame):
            metrics = flatten_summary_metrics(metrics)
        key = 'Setting=Overall|F1'
        if isinstance(metrics, dict) and is_number(metrics.get(key)):
            return {key: float(metrics[key])}
        return super().report_primary_metric(metrics)
