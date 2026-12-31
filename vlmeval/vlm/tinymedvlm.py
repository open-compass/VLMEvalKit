from .base import BaseModel


class TinyMedVLMChat(BaseModel):
    """Single-image VQA with the released Stage 3B projector and Qwen adapters."""

    INSTALL_REQ = True
    INTERLEAVE = False

    def __init__(self, model_path='sabber/tinyMedVlm'):
        super().__init__()
        try:
            from tinymedvlm import TinyMedVLM
        except ImportError as exc:
            raise ImportError(
                'Install tinyMedVlm following https://github.com/msahamed/tinyMedVlm '
                'and authenticate with access to google/medsiglip-448.'
            ) from exc
        self.model = TinyMedVLM(repo=model_path, revision='df8585570e6e65fd53316e5c8071e33b71d49ac3')

    def generate_inner(self, message, dataset=None):
        images = [item['value'] for item in message if item['type'] == 'image']
        if len(images) != 1 or any(item['type'] not in ('text', 'image') for item in message):
            raise ValueError('tinyMedVlm requires exactly one image and a text prompt.')
        prompt = '\n'.join(item['value'] for item in message if item['type'] == 'text')
        return self.model.answer(images[0], prompt)
