import argparse
import logging
import os
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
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
    """Inner problem of degradation generator."""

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
                lr_syn_detach = lr_syn.detach()
            pred_real = self.discriminator(lr_real)
            pred_fake = self.discriminator(lr_syn_detach)
            real_labels = torch.ones_like(pred_real)
            fake_labels = torch.zeros_like(pred_fake)
            loss_D = 0.5 * (
                self.adv_loss(pred_real, real_labels) + self.adv_loss(pred_fake, fake_labels)
            )
            loss_D.backward(retain_graph=False)
            self.optim_D.step()

            pred_fake_for_G = self.discriminator(lr_syn)
            loss_G_adv = self.adv_loss(pred_fake_for_G, real_labels)
        else:
            loss_G_adv = 0.0

        return loss_l1 + loss_k + loss_tv + self.gan_w * loss_G_adv


class SRProblem(ImplicitProblem):
    """Train SR network on synthetic LR from degradation model."""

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
        super().__init__(name=name, module=module, optimizer=optimizer, train_data_loader=train_data_loader, config=config)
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


class ArchHybridProblem(ImplicitProblem):
    """Hybrid arch objective:
    L_arch = lambda_sr * SR(synthetic-pair)
           + lambda_dist * distribution_alignment(real-LR)
           + lambda_cons * consistency_constraint
    """

    def __init__(
        self,
        name,
        module,
        optimizer,
        train_data_loader,
        config,
        device,
        lambda_sr: float = 1.0,
        lambda_dist: float = 0.2,
        lambda_cons: float = 0.5,
        arch_crop_size: int = None,
        consistency_freq: int = 1,
        use_checkpoint: bool = False,
        log_interval: int = 100,
    ):
        self.device = device
        self.lambda_sr = float(lambda_sr)
        self.lambda_dist = float(lambda_dist)
        self.lambda_cons = float(lambda_cons)
        self.arch_crop_size = int(arch_crop_size) if arch_crop_size is not None else None
        self.consistency_freq = max(1, int(consistency_freq))
        self.use_checkpoint = bool(use_checkpoint)
        super().__init__(name=name, module=module, optimizer=optimizer, train_data_loader=train_data_loader, config=config)
        self.crit_l1 = nn.L1Loss()
        self.log_interval = log_interval
        self._step = 0
        self.logger = logging.getLogger('base')
        self.real_lr_loader = None
        self.real_lr_iter = None

    def set_degradation(self, deg_module: nn.Module):
        self.deg_module = deg_module

    def set_real_lr_loader(self, real_lr_loader):
        self.real_lr_loader = real_lr_loader
        self.real_lr_iter = iter(real_lr_loader)

    @staticmethod
    def _fft_amplitude(x):
        gray = x.mean(dim=1, keepdim=True)
        spec = torch.fft.fft2(gray, norm='ortho')
        return torch.log1p(torch.abs(spec))

    def _distribution_alignment(self, fake_lr, real_lr):
        if fake_lr.shape[-2:] != real_lr.shape[-2:]:
            real_lr = F.interpolate(real_lr, size=fake_lr.shape[-2:], mode='bicubic', align_corners=False)

        mean_fake = fake_lr.mean(dim=(0, 2, 3))
        mean_real = real_lr.mean(dim=(0, 2, 3))

        std_fake = torch.sqrt(fake_lr.var(dim=(0, 2, 3), unbiased=False) + 1e-6)
        std_real = torch.sqrt(real_lr.var(dim=(0, 2, 3), unbiased=False) + 1e-6)

        amp_fake = self._fft_amplitude(fake_lr).mean(dim=0, keepdim=True)
        amp_real = self._fft_amplitude(real_lr).mean(dim=0, keepdim=True)

        loss_moments = F.l1_loss(mean_fake, mean_real) + F.l1_loss(std_fake, std_real)
        loss_spectrum = F.l1_loss(amp_fake, amp_real)
        return loss_moments + loss_spectrum

    def _next_real_lr_batch(self):
        if self.real_lr_iter is None:
            raise RuntimeError('real_lr_loader is not set for ArchHybridProblem')
        try:
            batch = next(self.real_lr_iter)
        except StopIteration:
            self.real_lr_iter = iter(self.real_lr_loader)
            batch = next(self.real_lr_iter)
        return batch

    def training_step(self, batch: Dict[str, torch.Tensor]):
        self._step += 1

        lr_syn_pair = batch['src'].to(self.device)
        hr = batch['tgt'].to(self.device)

        if self.arch_crop_size is not None:
            _, _, h_hr, w_hr = hr.shape
            _, _, h_lr, w_lr = lr_syn_pair.shape
            if h_lr > 0 and w_lr > 0:
                scale_h = max(1, int(round(h_hr / h_lr)))
                scale_w = max(1, int(round(w_hr / w_lr)))
                crop_lr_h = max(1, self.arch_crop_size // scale_h)
                crop_lr_w = max(1, self.arch_crop_size // scale_w)
                crop_lr_h = min(crop_lr_h, h_lr)
                crop_lr_w = min(crop_lr_w, w_lr)
                top_lr = torch.randint(0, h_lr - crop_lr_h + 1, (1,), device=lr_syn_pair.device).item()
                left_lr = torch.randint(0, w_lr - crop_lr_w + 1, (1,), device=lr_syn_pair.device).item()
                lr_syn_pair = lr_syn_pair[:, :, top_lr: top_lr + crop_lr_h, left_lr: left_lr + crop_lr_w]

                top_hr = min(top_lr * scale_h, max(0, h_hr - crop_lr_h * scale_h))
                left_hr = min(left_lr * scale_w, max(0, w_hr - crop_lr_w * scale_w))
                hr = hr[:, :, top_hr: top_hr + crop_lr_h * scale_h, left_hr: left_hr + crop_lr_w * scale_w]

        if self.use_checkpoint:
            sr_on_pair = checkpoint(self.module, lr_syn_pair, use_reentrant=False)
        else:
            sr_on_pair = self.module(lr_syn_pair)
        if sr_on_pair.shape[-2:] != hr.shape[-2:]:
            hr = F.interpolate(hr, size=sr_on_pair.shape[-2:], mode='bicubic', align_corners=False)
        loss_sr = self.crit_l1(sr_on_pair, hr)

        fake_lr_from_hr, _, _, _, _ = self.deg_module(hr)

        real_lr_batch = self._next_real_lr_batch()
        real_lr = real_lr_batch['src'].to(self.device)
        loss_dist = self._distribution_alignment(fake_lr_from_hr, real_lr)

        if self._step % self.consistency_freq == 0:
            if self.use_checkpoint:
                sr_from_fake = checkpoint(self.module, fake_lr_from_hr, use_reentrant=False)
            else:
                sr_from_fake = self.module(fake_lr_from_hr)
            hr_cons = hr
            if sr_from_fake.shape[-2:] != hr_cons.shape[-2:]:
                hr_cons = F.interpolate(hr_cons, size=sr_from_fake.shape[-2:], mode='bicubic', align_corners=False)
            loss_cons = self.crit_l1(sr_from_fake, hr_cons)
        else:
            loss_cons = torch.zeros((), device=hr.device)

        loss = self.lambda_sr * loss_sr + self.lambda_dist * loss_dist + self.lambda_cons * loss_cons

        if self._step % self.log_interval == 0:
            self.logger.info(
                f"[arch-hybrid] step {self._step} sr={loss_sr.item():.4f} "
                f"dist={loss_dist.item():.4f} cons={loss_cons.item():.4f} total={loss.item():.4f}"
            )
        return loss


class CheckpointEngine(Engine):
    """Engine with periodic checkpoint saving for SR/Deg and optimizers."""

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
        if self.ckpt_freq > 0 and self.global_step % self.ckpt_freq == 0:
            if self.ckpt_dir:
                os.makedirs(self.ckpt_dir, exist_ok=True)
                ckpt_path = os.path.join(self.ckpt_dir, f"ckpt_{self.global_step}.pt")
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
                sr_only = os.path.join(self.ckpt_dir, f"sr_{self.global_step}.pt")
                deg_only = os.path.join(self.ckpt_dir, f"deg_{self.global_step}.pt")
                if self.sr_net is not None:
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
    parser = argparse.ArgumentParser('Triple-level MLO training for SR (EDSR) hybrid-arch objective')
    parser.add_argument('--opt', required=True, type=str, help='experiment YAML config')
    parser.add_argument('--root_path', default='../../../', type=str, help='project root for logs/results')
    parser.add_argument('--gpu', type=str)
    parser.add_argument('--world-size', default=1, type=int)
    parser.add_argument('--dist-url', default='tcp://127.0.0.1:23456', type=str)
    parser.add_argument('--rank', default=0, type=int)
    parser.add_argument('--deg_ckpt', type=str, default=None, help='stage1 deg checkpoint path')
    return parser.parse_args()


def setup_loaders(opt, logger):
    train_set_deg = None
    train_set_sr = None
    train_loader_deg = None
    train_loader_sr = None
    val_set = None
    val_loader = None

    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            deg_opt = copy.deepcopy(dataset_opt)
            sr_opt = copy.deepcopy(dataset_opt)
            try:
                deg_opt['name'] = f"{dataset_opt.get('name', 'train')}_deg"
                sr_opt['name'] = f"{dataset_opt.get('name', 'train')}_sr"
            except Exception:
                pass

            train_set_deg = create_dataset(deg_opt)
            train_set_sr = create_dataset(sr_opt)

            train_loader_deg = create_dataloader(train_set_deg, deg_opt, opt['dist'])
            train_loader_sr = create_dataloader(train_set_sr, sr_opt, opt['dist'])

            if logger:
                logger.info(f"Train(deg) images: {len(train_set_deg)}, iters: {len(train_loader_deg)}")
                logger.info(f"Train(sr) images: {len(train_set_sr)}, iters: {len(train_loader_sr)}")

        elif phase == 'val':
            val_set = create_dataset(dataset_opt)
            val_loader = create_dataloader(val_set, dataset_opt, opt['dist'])
            if logger:
                logger.info(f"Val images: {len(val_set)}")

    return train_loader_deg, train_loader_sr, val_loader


def main():
    args = parse_args()
    opt = option.parse(args.opt, args.root_path, is_train=True)
    opt = option.dict_to_nonedict(opt)

    util.mkdirs((p for k, p in opt['path'].items() if k != 'experiments_root'))
    util.setup_logger('base', opt['path']['log'], 'train_mlo_sr_hybrid', level=logging.INFO, screen=True, tofile=True)
    logger = logging.getLogger('base')
    logger.info(option.dict2str(opt))

    opt['dist'] = False

    train_loader_deg, train_loader_sr, val_loader = setup_loaders(opt, logger)

    if train_loader_deg is None or train_loader_sr is None or val_loader is None:
        raise RuntimeError('train/val dataloaders are required for hybrid arch training.')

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
        sd = state.get('deg') or state.get('module_state') or state
        missing, unexpected = deg.load_state_dict(sd, strict=False)
        logger.info(f"Loaded deg from {args.deg_ckpt}, missing={len(missing)}, unexpected={len(unexpected)}")

    deg_w_lr = float(optims.get('deg_w', {}).get('lr', 1e-4))
    deg_a_lr = float(optims.get('deg_a', {}).get('lr', 1e-4))
    d_lr = float(optims.get('deg_d', {}).get('lr', 5e-5))
    deg_w_optim = torch.optim.Adam(weight_parameters(deg), lr=deg_w_lr)
    deg_a_optim = torch.optim.Adam(arch_parameters(deg), lr=deg_a_lr)

    losses_cfg = train_cfg.get('losses', {})
    k_reg_w = float(losses_cfg.get('deg_kreg', {}).get('weight', 0.1))
    tv_w = float(losses_cfg.get('deg_tv', {}).get('weight', 0.05))
    gan_w = float(losses_cfg.get('deg_gan', {}).get('weight', 0.01))

    hybrid_cfg = losses_cfg.get('arch_hybrid', {})
    lambda_sr = float(hybrid_cfg.get('lambda_sr', 1.0))
    lambda_dist = float(hybrid_cfg.get('lambda_dist', 0.2))
    lambda_cons = float(hybrid_cfg.get('lambda_cons', 0.5))
    arch_crop_size = int(train_cfg.get('arch_crop_size', 128))
    consistency_freq = int(train_cfg.get('arch_consistency_freq', 2))
    use_checkpoint = bool(train_cfg.get('arch_use_checkpoint', True))

    disc = PatchDiscriminator().to(device)
    optim_D = torch.optim.Adam(disc.parameters(), lr=d_lr, betas=(0.5, 0.999))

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

    arch_prob = ArchHybridProblem(
        name='arch',
        module=sr_net,
        optimizer=deg_a_optim,
        train_data_loader=val_loader,
        config=outer_cfg,
        device=device,
        lambda_sr=lambda_sr,
        lambda_dist=lambda_dist,
        lambda_cons=lambda_cons,
        arch_crop_size=arch_crop_size,
        consistency_freq=consistency_freq,
        use_checkpoint=use_checkpoint,
        log_interval=log_interval,
    )
    arch_prob.set_degradation(deg)
    arch_prob.set_real_lr_loader(train_loader_sr)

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

    logger.info('MLO hybrid training finished.')


if __name__ == '__main__':
    main()
