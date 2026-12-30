import io
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest
from PIL import Image, features


@pytest.fixture(scope='module')
def bedrock_api():
    # Load the real image encoder and provider without initializing the model registries.
    root = Path(__file__).resolve().parents[1] / 'vlmeval'
    with patch.dict(sys.modules):
        for name, path in [('vlmeval', root), ('vlmeval.api', root / 'api')]:
            package = ModuleType(name)
            package.__path__ = [str(path)]
            sys.modules[name] = package
        from vlmeval.api import bedrock

        with patch.object(bedrock, 'boto3'):
            yield bedrock.BedrockAPI(model_id='test')


@pytest.mark.parametrize('suffix', ['gif', 'webp', 'bmp', 'png', 'jpg', 'JPEG'])
def test_bedrock_format_matches_encoded_image(bedrock_api, tmp_path, suffix):
    if suffix == 'webp' and not features.check('webp'):
        pytest.skip('Pillow was built without WebP support')
    path = tmp_path / f'image.{suffix}'
    Image.new('RGB', (120, 120), 'red').save(path)

    block, = bedrock_api._build_content_blocks([{'type': 'image', 'value': str(path)}])
    image = block['image']
    with Image.open(io.BytesIO(image['source']['bytes'])) as encoded:
        assert image['format'] == encoded.format.lower()
