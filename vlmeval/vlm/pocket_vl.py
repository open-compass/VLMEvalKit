import importlib.util
import os.path as osp
import sys
from pathlib import Path

from .base import BaseModel


class PocketVL(BaseModel):
    """VLMEvalKit wrapper for MNN-Pocket-0.3B-VL (SigLIP2-NaFlex + MNN-Pocket-0.3B LoRA).

    Automatically downloads the lightweight 198 MB adapter package (`model.safetensors` +
    inference modules) from Hugging Face Hub or loads from a local directory.
    """

    INSTALL_REQ = False
    INTERLEAVE = False

    def __init__(
        self,
        model_path="Hippo0x0/MNN-Pocket-0.3B-VL",
        max_num_patches=1024,
        max_new_tokens=256,
        temperature=0.0,
        device="auto",
        **kwargs,
    ):
        super().__init__()
        if osp.isdir(model_path):
            model_dir = Path(model_path).resolve()
        else:
            from huggingface_hub import snapshot_download

            local_dir = snapshot_download(
                repo_id=model_path,
                allow_patterns=[
                    "model.safetensors",
                    "chat_vlm.py",
                    "vlm_model.py",
                    "anyres_tiling.py",
                    "config.json",
                ],
            )
            model_dir = Path(local_dir).resolve()

        model_dir_str = str(model_dir)
        if model_dir_str not in sys.path:
            sys.path.insert(0, model_dir_str)

        spec = importlib.util.spec_from_file_location(
            "pocket_vl_chat_vlm", str(model_dir / "chat_vlm.py")
        )
        chat_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(chat_mod)

        self._generate_reply = chat_mod.generate_reply
        self.device = chat_mod.pick_device(device)
        ckpt_path = model_dir / "model.safetensors"
        if not ckpt_path.is_file():
            ckpt_path = model_dir / "model_merged.safetensors"
        self.vlm, self.tokenizer, self.img_proc = chat_mod.load_pocket_vlm(
            ckpt_path,
            self.device,
            vision_config_dir="google/siglip2-base-patch16-naflex",
        )
        self.max_num_patches = int(max_num_patches)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.kwargs = kwargs

    def generate_inner(self, message, dataset=None):
        prompt_parts = []
        image_path = None
        for item in message:
            if item["type"] == "image":
                if image_path is None:
                    image_path = Path(item["value"])
            elif item["type"] == "text":
                prompt_parts.append(str(item["value"]))

        prompt = "\n".join(p.strip() for p in prompt_parts if p.strip())
        if not prompt:
            prompt = "Describe this image."

        if dataset in ("POPE", "HallusionBench") and "yes or no" not in prompt.lower():
            prompt = f"{prompt}\nAnswer the question using a single word: Yes or No."

        answer, _, _ = self._generate_reply(
            self.vlm,
            self.tokenizer,
            self.img_proc,
            prompt,
            image_path,
            self.device,
            max_num_patches=self.max_num_patches,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        return answer.strip()
