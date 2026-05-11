import argparse
import logging
import os
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

import sys
sys.path.append('../../')

import utils as util
import utils.option as option
from data import create_dataloader, create_dataset
from models import create_model

from mlo_deg import DegradationGenerator, PatchDiscriminator, arch_parameters, weight_parameters

from betty.engine import Engine
from betty.configs import Config, EngineConfig
from betty.problems import ImplicitProblem


class DegProblem(ImplicitProblem):
    def __init__(
        self,
        *args,
        discriminator: nn.Module = None,
        optim_D: torch.optim.Optimizer = None,
        k_reg_w: float = 0.1,
        tv_w: float = 0.05,
        gan_w: float = 0.01,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.discriminator = discriminator
        self.optim_D = optim_D
        self.k_reg_w = float(k_reg_w)
        self.tv_w = float(tv_w)
        self.gan_w = float(gan_w)
        self.l1 = nn.L1Loss()
        self.adv_loss = nn.BCEWithLogitsLoss()
        try:
            self.device = next(self.module.parameters()).device
        except Exception:
            self.device = torch.device('cpu')

    def training_step(self, batch: Dict[str, Any]):
        hr = batch['tgt'].to(self.device)
        lr_real = batch['src'].to(self.device)

        lr_syn, kernel, sigma, mu, _ = self.module(hr)
        if lr_syn.shape[-2:] != lr_real.shape[-2:]:
            lr_syn = F.interpolate(lr_syn, size=lr_real.shape[-2:], mode='bicubic', align_corners=False)

        loss_l1 = self.l1(lr_syn, lr_real)

        kernel_grad_h = kernel[:, :, 1:, :] - kernel[:, :, :-1, :]
        kernel_grad_w = kernel[:, :, :, 1:] - kernel[:, :, :, :-1]
        loss_k = torch.norm(kernel, p=2) + self.k_reg_w * (
            torch.norm(kernel_grad_h, p=2) + torch.norm(kernel_grad_w, p=2)
        )

        noise = sigma + mu
        noise_grad_h = noise[:, :, 1:, :] - noise[:, :, :-1, :]
        noise_grad_w = noise[:, :, :, 1:] - noise[:, :, :, :-1]
        loss_tv = self.tv_w * (
            torch.mean(torch.abs(noise_grad_h)) + torch.mean(torch.abs(noise_grad_w))
        )

        if self.discriminator is not None and self.optim_D is not None:
            self.discriminator.train()
            self.optim_D.zero_grad()
            with torch.no_grad():
                lr_syn_detached = lr_syn.detach()
            pred_real = self.discriminator(lr_real)
            pred_fake = self.discriminator(lr_syn_detached)
            real_labels = torch.ones_like(pred_real)
            fake_labels = torch.zeros_like(pred_fake)
            loss_D = 0.5 * (
                self.adv_loss(pred_real, real_labels) + self.adv_loss(pred_fake, fake_labels)
            )
            loss_D.backward(retain_graph=False)
            self.optim_D.step()

            pred_fake_for_g = self.discriminator(lr_syn)
            loss_g_adv = self.adv_loss(pred_fake_for_g, real_labels)
        else:
            loss_g_adv = 0.0

        loss = loss_l1 + loss_k + loss_tv + self.gan_w * loss_g_adv
        return loss


class SRProblem(ImplicitProblem):
    def __init__(
        self,
        name,
        module,
        optimizer,
        train_data_loader,
        config,
        device,
        log_interval: int = 100,
    ):
        self.device = device
        super().__init__(
            name=name,
            module=module,
            optimizer=optimizer,
            train_data_loader=train_data_loader,
            config=config,
        )
        self.crit_l1 = nn.L1Loss()
        self.log_interval = log_interval
        self._step = 0
        self.logger = logging.getLogger('base')

    def set_degradation(self, deg_module: nn.Module):
        self.deg_module = deg_module

    def training_step(self, batch: Dict[str, torch.Tensor]):
        self._step += 1
        hr = batch['tgt'].to(self.device)
        with torch.no_grad():
            lr_syn, _, _, _, _ = self.deg_module(hr)
        sr = self.module(lr_syn)
        loss = self.crit_l1(sr, hr)
        if self._step % self.log_interval == 0:
            self.logger.info(f"[sr] step {self._step} l1={loss.item():.4f}")
        return loss


class ArchNoRefProblem(ImplicitProblem):
    def __init__(
        self,
        name,
        module,
        optimizer,
        train_data_loader,
        config,
        device,
        nr_metric_name: str = 'niqe',
        nr_w: float = 1.0,
        freq_w: float = 0.2,
        tv_w: float = 0.01,
        arch_crop_size: int = None,
        log_interval: int = 100,
    ):
        self.device = device
        self.nr_metric_name = str(nr_metric_name).lower()
        self.nr_w = float(nr_w)
        self.freq_w = float(freq_w)
        self.tv_w = float(tv_w)
        self.arch_crop_size = int(arch_crop_size) if arch_crop_size is not None else None
        super().__init__(
            name=name,
            module=module,
            optimizer=optimizer,
            train_data_loader=train_data_loader,
            config=config,
        )
        self.log_interval = log_interval
        self._step = 0
        self.logger = logging.getLogger('base')

        self.nr_metric = None
        try:
            import pyiqa
            self.nr_metric = pyiqa.create_metric(self.nr_metric_name).to(self.device)
            self.logger.info(f"[arch-nr] Using pyiqa metric: {self.nr_metric_name}")
        except Exception:
            self.nr_metric = None
            self.logger.info(
                f"[arch-nr] pyiqa metric '{self.nr_metric_name}' unavailable, using proxy loss only"
            )

    def set_degradation(self, deg_module: nn.Module):
        self.deg_module = deg_module

    @staticmethod
    def _tv_loss(x):
        dh = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
        dw = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean()
        return dh + dw

    @staticmethod
    def _fft_log_amp(x):
        gray = x.mean(dim=1, keepdim=True)
        spec = torch.fft.fft2(gray, norm='ortho')
        amp = torch.log1p(torch.abs(spec))
        return amp

    def _nr_loss(self, sr):
        if self.nr_metric is None:
            return torch.zeros((), device=sr.device)

        score = self.nr_metric(sr.clamp(0, 1))
        if torch.is_tensor(score) and score.ndim > 0:
            score = score.mean()

        if self.nr_metric_name in ('clipiqa',):
            return -score
        return score

    def training_step(self, batch: Dict[str, torch.Tensor]):
        self._step += 1

        hr = batch['tgt'].to(self.device)
        lr_real = batch['src'].to(self.device)

        if self.arch_crop_size is not None:
            _, _, h, w = hr.shape
            crop_size = self.arch_crop_size
            if h >= crop_size and w >= crop_size:
                top = torch.randint(0, h - crop_size + 1, (1,), device=hr.device).item()
                left = torch.randint(0, w - crop_size + 1, (1,), device=hr.device).item()
                hr = hr[:, :, top: top + crop_size, left: left + crop_size]

        lr_syn, _, _, _, _ = self.deg_module(hr)
        sr = self.module(lr_syn)

        if lr_real.shape[-2:] != lr_syn.shape[-2:]:
            lr_real = F.interpolate(lr_real, size=lr_syn.shape[-2:], mode='bicubic', align_corners=False)

        loss_nr = self._nr_loss(sr)
        amp_syn = self._fft_log_amp(lr_syn)
        amp_real = self._fft_log_amp(lr_real)
        loss_freq = F.l1_loss(amp_syn.mean(dim=0, keepdim=True), amp_real.mean(dim=0, keepdim=True))
        loss_tv = self._tv_loss(sr)

        loss = self.nr_w * loss_nr + self.freq_w * loss_freq + self.tv_w * loss_tv

        if self._step % self.log_interval == 0:
            self.logger.info(
                f"[arch-nr] step {self._step} nr={loss_nr.item():.4f} freq={loss_freq.item():.4f} tv={loss_tv.item():.4f} total={loss.item():.4f}"
            )
        return loss


class CheckpointEngine(Engine):
    def __init__(
        self,
        *args,
        ckpt_freq: int = 0,
        ckpt_dir: str = None,
        sr_net=None,
        deg=None,
        sr_opt=None,
        deg_w_opt=None,
        deg_a_opt=None,
        disc_opt=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.ckpt_freq = int(ckpt_freq)
        self.ckpt_dir = ckpt_dir
        self.sr_net = sr_net
        self.deg = deg
        self.sr_opt = sr_opt
        self.deg_w_opt = deg_w_opt
        self.deg_a_opt = deg_a_opt
        self.disc_opt = disc_opt

    def train_step(self):
        super().train_step()
        if self.ckpt_freq > 0 and self.global_step % self.ckpt_freq == 0 and self.ckpt_dir:
            os.makedirs(self.ckpt_dir, exist_ok=True)
            ckpt_path = os.path.join(self.ckpt_dir, f'ckpt_{self.global_step}.pt')
            torch.save(
                {
                    'global_step': self.global_step,
                    'sr_net': self.sr_net.state_dict() if self.sr_net is not None else None,
                    'deg_net': self.deg.state_dict() if self.deg is not None else None,
                    'sr_optimizer': self.sr_opt.state_dict() if self.sr_opt is not None else None,
                    'deg_w_optimizer': self.deg_w_opt.state_dict() if self.deg_w_opt is not None else None,
                    'deg_a_optimizer': self.deg_a_opt.state_dict() if self.deg_a_opt is not None else None,
                    'disc_optimizer': self.disc_opt.state_dict() if self.disc_opt is not None else None,
                },
                ckpt_path,
            )
            # model-only files for test/inference
            sr_only = os.path.join(self.ckpt_dir, f"sr_{self.global_step}.pt")
            deg_only = os.path.join(self.ckpt_dir, f"deg_{self.global_step}.pt")
            if self.sr_net is not None:
                # torch.save({'sr_net': self.sr_net.state_dict()}, sr_only)
                state_dict = self.sr_net.state_dict()
                for key, param in state_dict.items():
                    state_dict[key] = param.cpu()
                torch.save(state_dict, sr_only)
            if self.deg is not None:
                torch.save({'deg_net': self.deg.state_dict()}, deg_only)
            logging.getLogger('base').info(
                f"Saved checkpoint to {ckpt_path} (models: {sr_only}, {deg_only})"
            )

def parse_args():
    parser = argparse.ArgumentParser('MLO SR training (no-reference arch objective)')
    parser.add_argument('--opt', required=True, type=str, help='experiment YAML config')
    parser.add_argument('--root_path', default='../../../', type=str, help='project root path')
    parser.add_argument('--deg_ckpt', type=str, default=None, help='stage1 deg checkpoint path')
    return parser.parse_args()


def setup_loaders(opt, logger):
    train_loader_deg = None
    train_loader_sr = None
    arch_loader = None

    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            deg_opt = copy.deepcopy(dataset_opt)
            sr_opt = copy.deepcopy(dataset_opt)
            deg_opt['name'] = f"{dataset_opt.get('name', 'train')}_deg"
            sr_opt['name'] = f"{dataset_opt.get('name', 'train')}_sr"

            train_set_deg = create_dataset(deg_opt)
            train_set_sr = create_dataset(sr_opt)

            train_loader_deg = create_dataloader(train_set_deg, deg_opt, opt['dist'])
            train_loader_sr = create_dataloader(train_set_sr, sr_opt, opt['dist'])
            arch_loader = train_loader_sr

            logger.info(f"Train(deg) images: {len(train_set_deg)}, iters: {len(train_loader_deg)}")
            logger.info(f"Train(sr) images: {len(train_set_sr)}, iters: {len(train_loader_sr)}")
            logger.info('Arch loader uses train(sr) loader with cropped patches for no-reference objective.')

        elif phase == 'val':
            val_set = create_dataset(dataset_opt)
            _ = create_dataloader(val_set, dataset_opt, opt['dist'])
            logger.info(f"Val images (for monitoring only): {len(val_set)}")

    if arch_loader is None:
        raise RuntimeError('Train loader for arch was not created. Please define datasets.train in YAML.')

    return train_loader_deg, train_loader_sr, arch_loader


def main():
    args = parse_args()
    opt = option.parse(args.opt, args.root_path, is_train=True)
    opt = option.dict_to_nonedict(opt)

    util.mkdirs((p for k, p in opt['path'].items() if k != 'experiments_root'))
    util.setup_logger('base', opt['path']['log'], 'train_mlo_sr_nr', level=logging.INFO, screen=True, tofile=True)
    logger = logging.getLogger('base')
    logger.info(option.dict2str(opt))

    opt['dist'] = False

    train_loader_deg, train_loader_sr, arch_loader = setup_loaders(opt, logger)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    sr_model = create_model(opt)
    sr_net = sr_model.netSR
    if hasattr(sr_net, 'module'):
        sr_net = sr_net.module
    sr_net = sr_net.to(device)

    train_cfg = opt['train']
    total_iters = int(train_cfg.get('niter', 5000))
    optims = train_cfg.get('optimizers', {})

    sr_lr = float(optims.get('netSR', {}).get('lr', 1e-4))
    sr_optimizer = torch.optim.Adam(sr_net.parameters(), lr=sr_lr)

    scale = int(opt.get('scale', 4))
    deg = DegradationGenerator(in_ch=3, base_ch=64, scale=scale).to(device)
    if args.deg_ckpt:
        state = torch.load(args.deg_ckpt, map_location=device)
        state_dict = state.get('deg') or state.get('module_state') or state
        missing, unexpected = deg.load_state_dict(state_dict, strict=False)
        logger.info(f"Loaded deg from {args.deg_ckpt}, missing={len(missing)}, unexpected={len(unexpected)}")

    deg_w_lr = float(optims.get('deg_w', {}).get('lr', 1e-4))
    deg_a_lr = float(optims.get('deg_a', {}).get('lr', 1e-4))
    deg_d_lr = float(optims.get('deg_d', {}).get('lr', 5e-5))

    deg_w_optim = torch.optim.Adam(weight_parameters(deg), lr=deg_w_lr)
    deg_a_optim = torch.optim.Adam(arch_parameters(deg), lr=deg_a_lr)

    losses_cfg = train_cfg.get('losses', {})
    k_reg_w = float(losses_cfg.get('deg_kreg', {}).get('weight', 0.1))
    tv_w = float(losses_cfg.get('deg_tv', {}).get('weight', 0.05))
    gan_w = float(losses_cfg.get('deg_gan', {}).get('weight', 0.01))
    arch_crop_size = train_cfg.get('arch_crop_size', None)

    nr_cfg = losses_cfg.get('nr_iqa', {})
    nr_metric_name = str(nr_cfg.get('name', 'niqe'))
    nr_w = float(nr_cfg.get('weight', 1.0))
    freq_w = float(nr_cfg.get('freq_weight', 0.2))
    sr_tv_w = float(nr_cfg.get('tv_weight', 0.01))

    disc = PatchDiscriminator().to(device)
    optim_D = torch.optim.Adam(disc.parameters(), lr=deg_d_lr, betas=(0.5, 0.999))

    inner_cfg = Config(type='darts', unroll_steps=1)
    outer_cfg = Config(retain_graph=True)
    engine_cfg = EngineConfig(
        valid_step=int(train_cfg.get('val_freq', 1000)),
        train_iters=total_iters,
        roll_back=True,
    )

    log_interval = int(opt.get('logger', {}).get('print_freq', 100))

    deg_prob = DegProblem(
        name='deg',
        module=deg,
        optimizer=deg_w_optim,
        train_data_loader=train_loader_deg,
        config=inner_cfg,
        discriminator=disc,
        optim_D=optim_D,
        k_reg_w=k_reg_w,
        tv_w=tv_w,
        gan_w=gan_w,
    )

    sr_prob = SRProblem(
        name='sr',
        module=sr_net,
        optimizer=sr_optimizer,
        train_data_loader=train_loader_sr,
        config=inner_cfg,
        device=device,
        log_interval=log_interval,
    )
    sr_prob.set_degradation(deg)

    arch_prob = ArchNoRefProblem(
        name='arch',
        module=sr_net,
        optimizer=deg_a_optim,
        train_data_loader=arch_loader,
        config=outer_cfg,
        device=device,
        nr_metric_name=nr_metric_name,
        nr_w=nr_w,
        freq_w=freq_w,
        tv_w=sr_tv_w,
        arch_crop_size=arch_crop_size,
        log_interval=log_interval,
    )
    arch_prob.set_degradation(deg)

    problems = [deg_prob, sr_prob, arch_prob]
    l2u = {deg_prob: [sr_prob], deg_prob: [arch_prob]}
    u2l = {arch_prob: [deg_prob]}

    ckpt_freq = int(opt.get('logger', {}).get('save_checkpoint_freq', 0))
    ckpt_dir = opt['path']['models']

    engine = CheckpointEngine(
        config=engine_cfg,
        problems=problems,
        dependencies={'l2u': l2u, 'u2l': u2l},
        ckpt_freq=ckpt_freq,
        ckpt_dir=ckpt_dir,
        sr_net=sr_net,
        deg=deg,
        sr_opt=sr_optimizer,
        deg_w_opt=deg_w_optim,
        deg_a_opt=deg_a_optim,
        disc_opt=optim_D,
    )

    engine.run()

    torch.save({'sr_module': sr_net.state_dict()}, os.path.join(opt['path']['experiments_root'], 'sr_final.pt'))
    torch.save({'deg_module': deg.state_dict()}, os.path.join(opt['path']['experiments_root'], 'deg_final.pt'))
    logger.info('MLO no-reference training finished.')


if __name__ == '__main__':
    main()
