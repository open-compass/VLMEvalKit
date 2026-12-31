"""Prompts for models that read the video file must not decode or save sampled frames."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import decord
import numpy as np
import pandas as pd

from vlmeval.dataset.stibench import STIBench
from vlmeval.dataset.video_holmes import Video_Holmes
from vlmeval.dataset.videott import VideoTT
from vlmeval.dataset.worldsense import WorldSense

# dataset class -> (path of the video under the data root, `video` field, dataset arguments)
DATASETS = {
    VideoTT: ('video/v.mp4', 'v', {}),
    Video_Holmes: ('video/v.mp4', 'v', {}),
    WorldSense: ('videos/v.mp4', 'v', {}),
    STIBench: ('video/v.mp4', 'video/v.mp4', {'dataset': 'STI-Bench'}),
}
N_FRAMES = 4


class CountingReader(decord.VideoReader):
    decoded = 0

    def __getitem__(self, idx):
        CountingReader.decoded += 1
        return super().__getitem__(idx)


class VideoLLMPromptTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for path in {path for path, _, _ in DATASETS.values()}:
            (self.root / path).parent.mkdir(exist_ok=True)
            writer = cv2.VideoWriter(str(self.root / path), cv2.VideoWriter_fourcc(*'mp4v'), 10, (64, 48))
            for i in range(40):
                writer.write(np.full((48, 64, 3), i, np.uint8))
            writer.release()
        for target, value in (
            ('decord.VideoReader', CountingReader),
            ('vlmeval.dataset.video_base.LMUDataRoot', lambda: str(self.root / 'lmu')),
        ):
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        CountingReader.decoded = 0

    def build_prompt(self, cls, video_llm, nframe=N_FRAMES):
        path, video, kwargs = DATASETS[cls]
        data_file = self.root / 'data.tsv'
        pd.DataFrame([dict(
            index=0, video=video, question='Q?', question_prompt='Answer.', candidates="['A. x', 'B. y']",
            options="['x', 'y']", time_start=0, time_end=4, subtitle_path='none.srt',
        )]).to_csv(data_file, sep='\t', index=False)
        ret = dict(root=str(self.root), data_file=str(data_file))
        with mock.patch.object(cls, 'prepare_dataset', return_value=ret):
            dataset = cls(nframe=nframe, **kwargs)
        return dataset.build_prompt(0, video_llm=video_llm), str(self.root / path)

    def saved_frames(self):
        return list(self.root.rglob('*.jpg'))

    def test_video_input_does_not_decode_frames(self):
        for cls in DATASETS:
            with self.subTest(dataset=cls.__name__):
                CountingReader.decoded = 0
                message, path = self.build_prompt(cls, video_llm=True)
                self.assertEqual([m['value'] for m in message if m['type'] == 'video'], [path])
                self.assertEqual(CountingReader.decoded, 0)
                self.assertEqual(self.saved_frames(), [])

    def test_frame_input_still_saves_frames(self):
        for cls in DATASETS:
            with self.subTest(dataset=cls.__name__):
                message, _ = self.build_prompt(cls, video_llm=False)
                images = [m['value'] for m in message if m['type'] == 'image']
                self.assertEqual(len(images), N_FRAMES)
                self.assertTrue(all(Path(p).exists() for p in images))

    def test_video_input_works_without_frame_sampling_settings(self):
        for cls in (VideoTT, Video_Holmes):
            with self.subTest(dataset=cls.__name__):
                message, path = self.build_prompt(cls, video_llm=True, nframe=0)
                self.assertIn(dict(type='video', value=path), message)


if __name__ == '__main__':
    unittest.main()
