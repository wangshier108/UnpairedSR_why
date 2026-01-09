import logging

import torch

from utils.registry import MODEL_REGISTRY

from .base_model import BaseModel

logger = logging.getLogger("base")


@MODEL_REGISTRY.register()
class DegSRModel(BaseModel):
    """Lightweight SR wrapper for MLO pipeline.

    Builds only netSR from YAML and skips legacy SR losses/optimizers,
    so train_mlo_sr.py can own the losses and optimizers externally.
    """

    def __init__(self, opt):
        super().__init__(opt)

        self.data_names = ["lr", "hr"]
        self.network_names = ["netSR"]
        self.networks = {}

        nets_opt = opt.get("networks", {})
        if "netSR" not in nets_opt:
            raise KeyError("networks.netSR must be defined in config")

        # build SR backbone (e.g., EDSR) with optional pretrain
        self.netSR = self.build_network(nets_opt["netSR"])
        self.networks["netSR"] = self.netSR

    # Optional helpers for inference/testing
    def feed_data(self, data):
        self.lr = data.get("src")
        self.hr = data.get("tgt")

    def forward(self):
        if hasattr(self, "lr"):
            self.sr = self.netSR(self.lr)
            return self.sr
        raise RuntimeError("Call feed_data with lr before forward")

    def test(self, data):
        self.feed_data(data)
        self.netSR.eval()
        with torch.no_grad():
            self.sr = self.netSR(self.lr)
        self.netSR.train()
        return self.sr
