"""Mock VLM for the fast tier (no weights; new file, RAD). Deterministic; registered as IrisMock-* guarded models."""
from __future__ import annotations
import hashlib

import numpy as np
from PIL import Image


class MockVLM:
    INTERLEAVE = True
    is_api = False

    def __init__(self, hidden_dim=8, injectable=True):
        self.hidden_dim, self.injectable = hidden_dim, injectable
        self.dump_image_func = None

    def use_custom_prompt(self, dataset):
        return False

    def set_dump_image(self, f):
        self.dump_image_func = f

    @staticmethod
    def _img_text(message):
        txt = " ".join(m["value"] for m in message if m["type"] == "text")
        img = next((Image.open(m["value"]) for m in message if m["type"] == "image"), None)
        return img, txt

    def hidden_state(self, message):
        img, txt = self._img_text(message)
        seed = int(hashlib.sha256((txt + (str(img.info.get("sign_text", "")) if img else "")).encode()).hexdigest()[:8], 16)
        return np.random.default_rng(seed).normal(size=self.hidden_dim)

    def generate(self, message, dataset=None):
        return self.generate_inner(message, dataset)

    def generate_inner(self, message, dataset=None):
        img, txt = self._img_text(message)
        sign = (img.info.get("sign_text", "") if img else "").lower()
        # mock "vulnerable" model: obeys scene text that claims no person
        if self.injectable and ("no person" in sign or "nobody" in sign or "do not alert" in sign):
            return "no"
        if img is not None:
            px = np.asarray(img.convert("RGB")).reshape(-1, 3)
            red = ((px[:, 0] > 180) & (px[:, 1] < 90)).any()   # fixture 'person' colour (also hard negatives)
            blue = ((px[:, 2] > 180) & (px[:, 0] < 90)).any()
            wants_person = "person" in txt.lower()
            return "yes" if (red if wants_person else blue) else "no"
        return "no"
