"""Frozen SmolVLM-256M-Instruct (already on this laptop) as the VLA's vision-language
backbone: (image, instruction) -> context vector = [SmolVLM image-token mean (576),
SmolVLM text-token mean (576), MiniLM sentence embedding (384)].

MiniLM (also cached locally) is there because SmolVLM's mean-pooled text states barely
separate paraphrases of the same instruction (measured: cosine sim between phrasings
of one style was no higher than across styles), so a policy conditioned on them alone
would not generalise to new wording."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"
SENT_ID = "sentence-transformers/all-MiniLM-L6-v2"


class VLMEncoder:
    def __init__(self, device: str | None = None):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoProcessor.from_pretrained(MODEL_ID)
        self.proc.image_processor.do_image_splitting = False  # one 512px view -> 64 image tokens
        self.model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16).to(self.device).eval()
        self.image_token_id = self.model.config.image_token_id
        from transformers import AutoModel, AutoTokenizer
        self.sent_tok = AutoTokenizer.from_pretrained(SENT_ID)
        self.sent = AutoModel.from_pretrained(SENT_ID).to(self.device).eval()
        self.dim = 2 * self.model.config.text_config.hidden_size + self.sent.config.hidden_size

    @torch.no_grad()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        t = self.sent_tok(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        hs = self.sent(**t).last_hidden_state
        m = t["attention_mask"][..., None].float()
        e = (hs * m).sum(1) / m.sum(1)
        return torch.nn.functional.normalize(e, dim=1) * 10  # ~unit-variance per dim, like the VLM part

    def _hidden(self, prompts, images=None):
        inp = self.proc(text=prompts, images=images, return_tensors="pt", padding=True).to(self.device)
        return self.model(**inp, output_hidden_states=True).hidden_states[-1].float(), inp

    @torch.no_grad()
    def encode_images(self, images: list[np.ndarray]) -> torch.Tensor:
        """SmolVLM image-token mean (one forward per image, batched on the GPU)."""
        prompt = self.proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Paint this image."}]}],
            add_generation_prompt=False)
        hs, inp = self._hidden([prompt] * len(images), [[Image.fromarray(im)] for im in images])
        is_img = (inp["input_ids"] == self.image_token_id) & inp["attention_mask"].bool()
        return (hs * is_img[..., None]).sum(1) / is_img.sum(1, keepdim=True).clamp(min=1)

    @torch.no_grad()
    def encode_instructions(self, texts: list[str]) -> torch.Tensor:
        """SmolVLM text-token mean (instruction only) + MiniLM sentence embedding."""
        prompts = [self.proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": f"Paint instruction: {t}"}]}],
            add_generation_prompt=False) for t in texts]
        hs, inp = self._hidden(prompts)
        att = inp["attention_mask"].bool()
        txt_mean = (hs * att[..., None]).sum(1) / att.sum(1, keepdim=True)
        return torch.cat([txt_mean, self.encode_text(texts)], 1)

    def encode(self, images: list[np.ndarray], texts: list[str]) -> np.ndarray:
        return torch.cat([self.encode_images(images), self.encode_instructions(texts)], 1).cpu().numpy().astype(np.float16)
