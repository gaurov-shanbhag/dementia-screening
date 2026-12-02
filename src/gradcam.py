"""Grad-CAM for the ResNet18 baseline (last conv block, layer4)."""
import numpy as np, torch, torch.nn.functional as F

class GradCAM:
    def __init__(self, model):
        self.m = model.eval(); self.acts = None; self.grads = None
        layer = model.layer4[-1]
        layer.register_forward_hook(lambda _m, _i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda _m, _gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x, target=None):
        """x: (1,3,H,W) normalized tensor. Returns (probs, cam in [0,1] of size HxW, target class)."""
        self.m.zero_grad(); logits = self.m(x); probs = torch.softmax(logits, 1)[0].detach().numpy()
        t = int(logits.argmax(1)) if target is None else target
        logits[0, t].backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0].detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return probs, cam, t
