import torch
import torch.nn.functional as F
from Utils import amp_context


class CWAttack:

    def __init__(
        self,
        model,
        tokenizer,
        class_names,
        device,
        steps=200,
        c=5.0,
        lr=0.005,
        kappa=10,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.class_names = class_names
        self.device = device
        self.steps = steps
        self.c = c
        self.lr = lr
        self.kappa = kappa

        self.model.eval()

        self.text_features = self._build_text_features()

    def _build_text_features(self):
        prompts = [f"a photo of a {c.replace('_',' ')}" for c in self.class_names]
        tokens = self.tokenizer(prompts).to(self.device)

        with torch.no_grad():
            txt = self.model.encode_text(tokens)
            txt = F.normalize(txt, dim=-1)

        return txt

    def _clip_logits(self, image_features):
        logits = image_features @ self.text_features.T
        if hasattr(self.model, "logit_scale"):
            logits = logits * self.model.logit_scale.exp()
        return logits

    def generate(self, images, labels):

        x_orig = images.to(self.device)
        labels = labels.to(self.device)

        min_val = -3.0
        max_val = 3.0

        # map input into tanh-space
        x_scaled = (x_orig - min_val) / (max_val - min_val)
        x_scaled = x_scaled * 2 - 1
        x_scaled = torch.clamp(x_scaled, -0.999, 0.999)

        w = torch.atanh(x_scaled).detach()
        w = w.clone().requires_grad_(True)

        optimizer = torch.optim.Adam([w], lr=self.lr)

        for _ in range(self.steps):

            optimizer.zero_grad(set_to_none=True)

            x_tanh = torch.tanh(w)

            x_adv = (x_tanh + 1) / 2
            x_adv = x_adv * (max_val - min_val) + min_val

            with amp_context(self.device):

                img_feat = self.model.encode_image(x_adv)
                img_feat = F.normalize(img_feat, dim=-1)
                logits = self._clip_logits(img_feat)

            real = logits.gather(1, labels.unsqueeze(1)).squeeze()

            mask = torch.ones_like(logits).scatter_(1, labels.unsqueeze(1), 0)
            other = (logits * mask).max(dim=1).values

            f_loss = torch.clamp(real - other + self.kappa, min=0)

            l2 = torch.sum((x_adv - x_orig) ** 2, dim=(1, 2, 3))

            loss = l2.mean() + self.c * f_loss.mean()

            loss.backward()
            optimizer.step()

        x_adv = torch.tanh(w)
        x_adv = (x_adv + 1) / 2
        x_adv = x_adv * (max_val - min_val) + min_val

        return x_adv.detach()
