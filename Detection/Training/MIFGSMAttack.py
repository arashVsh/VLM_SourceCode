from dataclasses import dataclass
from typing import Any, List, Optional
import torch
import torch.nn.functional as F
from Utils import amp_context


@dataclass
class MIFGSMConfig:
    eps: float = 0.03
    alpha: float = 0.0075
    steps: int = 10
    mu: float = 1.0
    targeted: bool = False
    clip_value: float = 1.0
    prompt_template: str = "a photo of a {}"


class MIFGSMAttack:
    """
    MI-FGSM attack for CLIP-style models.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        class_names: List[str],
        device: torch.device,
        cfg: Optional[MIFGSMConfig] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.class_names = class_names
        self.device = device
        self.cfg = cfg or MIFGSMConfig()

        self.model.eval()

        for p in self.model.parameters():
            p.requires_grad = False

        self.text_features = self._build_text_features().to(device)

    @torch.no_grad()
    def _build_text_features(self):
        prompts = [
            self.cfg.prompt_template.format(c.replace("_", " "))
            for c in self.class_names
        ]

        tokens = self.tokenizer(prompts).to(self.device)

        txt = self.model.encode_text(tokens)
        txt = F.normalize(txt, dim=-1)

        return txt

    def _clip_logits(self, img_feat):
        text_feat = self.text_features.to(img_feat.dtype)

        logits = img_feat @ text_feat.T

        if hasattr(self.model, "logit_scale"):
            logits = logits * self.model.logit_scale.exp()

        return logits

    def generate(self, images, labels):

        cfg = self.cfg

        x_orig = images.to(self.device)
        y = labels.to(self.device)

        x_adv = x_orig.clone().detach()

        momentum = torch.zeros_like(x_adv)

        for _ in range(cfg.steps):

            x_adv.requires_grad_(True)

            # CLIP forward (AMP)
            with amp_context(self.device):
                img_feat = self.model.encode_image(x_adv)

            img_feat = F.normalize(img_feat, dim=-1)
            logits = self._clip_logits(img_feat)

            loss = F.cross_entropy(logits, y)

            if cfg.targeted:
                loss = -loss

            grad = torch.autograd.grad(loss, x_adv)[0]

            # L1 normalization
            grad_norm = grad / (grad.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-8)

            # momentum update
            momentum = cfg.mu * momentum + grad_norm

            with torch.no_grad():

                x_adv = x_adv + cfg.alpha * momentum.sign()

                delta = torch.clamp(x_adv - x_orig, -cfg.eps, cfg.eps)

                x_adv = x_orig + delta

                x_adv.clamp_(-cfg.clip_value, cfg.clip_value)

            x_adv = x_adv.detach()

        return x_adv
