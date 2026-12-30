"""A deterministic FP32 workload. No training, GPU, or dataset required."""
import torch
from torch import nn

SEED = 20261101

def make_model(force_zero_relu=False):
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16))
    model = model.cpu().float().eval()
    if force_zero_relu:
        with torch.no_grad():
            model[0].weight.zero_()
            model[0].bias.fill_(-1.0)
    return model

def input_cases(batch):
    generator = torch.Generator().manual_seed(SEED + batch)
    random = torch.randn(batch, 32, generator=generator)
    return {
        "random": random,
        "zeros": torch.zeros(batch, 32),
        "signed": torch.linspace(-2, 2, batch * 32).reshape(batch, 32),
        "negative": -random.abs(),
    }
