from collections import OrderedDict

import numpy as np
import torch

import lpips as lp

from .psnr import psnr
from .ssim import calculate_ssim as ssim
from .best_psnr import best_psnr


class IQA:

    referecnce_metrics = ["psnr", "ssim", "best_psnr", "best_ssim", "lpips"]
    nonreference_metrics = ["niqe", "piqe", "brisque"]
    supported_metrics = referecnce_metrics + nonreference_metrics

    def __init__(self, metrics, lpips_type="alex", cuda=True):
        # basic validation
        for metric in metrics:
            if metric not in self.supported_metrics:
                raise KeyError(
                    "{} is not Supported metric. (Support only {})".format(
                        metric, self.supported_metrics
                    )
                )

        self.cuda = cuda

        if "lpips" in metrics:
            self.lpips_fn = lp.LPIPS(net=lpips_type)
            if cuda:
                self.lpips_fn = self.lpips_fn.cuda()

        # Prefer pure-Python NR metrics via pyiqa; avoid MATLAB dependency by default
        self.pyiqa_metrics = {}
        needs_nr = any(m in ("niqe", "piqe", "brisque") for m in metrics)
        if needs_nr:
            try:
                import pyiqa

                for m in metrics:
                    if m in ("niqe", "piqe", "brisque"):
                        self.pyiqa_metrics[m] = pyiqa.create_metric(m).to(
                            "cuda" if cuda else "cpu"
                        )
                if self.pyiqa_metrics:
                    print("Using pyiqa for NR metrics: {}".format(list(self.pyiqa_metrics.keys())))
            except Exception:
                self.pyiqa_metrics = {}

        if needs_nr and not self.pyiqa_metrics:
            raise ImportError(
                "NIQE/PIQE/BRISQUE requested but neither pyiqa is available nor MATLAB is installed. "
                "Install pyiqa (pip install pyiqa) or drop NR metrics."
            )

    def __call__(self, res, ref=None, metrics=["niqe"]):
        """
        res, ref: [0, 255]
        """
        if hasattr(self, "eng"):
            import matlab

            self.matlab_res = matlab.uint8(res.tolist())
        else:
            # prepare tensor once for pyiqa if needed
            self._res_tensor = None
            if self.pyiqa_metrics:
                self._res_tensor = self._to_tensor(res)

        scores = OrderedDict()
        for metric in metrics:
            if metric in self.referecnce_metrics:
                if ref is None:
                    raise ValueError(
                        "Ground-truth refernce is needed for {}".format(metric)
                    )
                scores[metric] = getattr(self, "calculate_{}".format(metric))(res, ref)

            elif metric in self.nonreference_metrics:
                scores[metric] = getattr(self, "calculate_{}".format(metric))(res)

            else:
                raise KeyError(
                    "{} is not Supported metric. (Support only {})".format(
                        metric, self.supported_metrics
                    )
                )
        return scores

    def calculate_lpips(self, res, ref):
        if res.ndim < 3:
            return 0
        res = lp.im2tensor(res)
        ref = lp.im2tensor(ref)
        if self.cuda:
            res = res.cuda()
            ref = ref.cuda()
        score = self.lpips_fn(res, ref)
        return score.item()

    def calculate_niqe(self, res):
        if "niqe" in self.pyiqa_metrics:
            x = self._res_tensor if getattr(self, "_res_tensor", None) is not None else self._to_tensor(res)
            if self.cuda:
                x = x.cuda()
            return float(self.pyiqa_metrics["niqe"](x))
        return self.eng.niqe(self.matlab_res)

    def calculate_brisque(self, res):
        if "brisque" in self.pyiqa_metrics:
            x = self._res_tensor if getattr(self, "_res_tensor", None) is not None else self._to_tensor(res)
            if self.cuda:
                x = x.cuda()
            return float(self.pyiqa_metrics["brisque"](x))
        return self.eng.brisque(self.matlab_res)

    def calculate_piqe(self, res):
        if "piqe" in self.pyiqa_metrics:
            x = self._res_tensor if getattr(self, "_res_tensor", None) is not None else self._to_tensor(res)
            if self.cuda:
                x = x.cuda()
            return float(self.pyiqa_metrics["piqe"](x))
        return self.eng.piqe(self.matlab_res)
    
    def calculate_best_psnr(self, res, ref):
        best_psnr_, best_ssim_ = best_psnr(res, ref)
        self.best_ssim = best_ssim_
        return best_psnr_
    
    def calculate_best_ssim(self, res, ref):
        assert hasattr(self, "best_ssim")
        return self.best_ssim

    @staticmethod
    def calculate_psnr(res, ref):
        return psnr(res, ref)

    @staticmethod
    def calculate_ssim(res, ref):
        return ssim(res, ref)

    @staticmethod
    def _to_tensor(img_np):
        t = torch.from_numpy(img_np.astype(np.float32))
        if t.ndim == 2:
            t = t.unsqueeze(0)
        else:
            t = t.permute(2, 0, 1)
        t = t.unsqueeze(0) / 255.0
        return t
