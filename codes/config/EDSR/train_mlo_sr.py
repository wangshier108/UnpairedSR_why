import argparse
import logging
import os
import time
from typing import Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# project utils & builders
import sys
sys.path.append('../../')
import utils as util
import utils.option as option
from data import create_dataloader, create_dataset
from models import create_model

# mlo deg
from mlo_deg import DegradationGenerator, PatchDiscriminator, arch_parameters, weight_parameters

# betty
from betty.engine import Engine
from betty.configs import Config, EngineConfig
from betty.problems import ImplicitProblem


class DegProblem(ImplicitProblem):
    """Stage-1: Train degradation generator with L1+regs (+optional PatchGAN)."""

    def __init__(self, *args, discriminator: nn.Module = None, optim_D: torch.optim.Optimizer = None,
                 gan_weight: float = 0.01, k_reg_w: float = 0.1, tv_w: float = 0.05,
                 log_interval: int = 100, **kwargs):
        device = kwargs.pop('device', None)
        super().__init__(*args, **kwargs)
        self.device = device if device is not None else torch.device('cpu')
        self.discriminator = discriminator
        self.optim_D = optim_D
        self.gan_weight = gan_weight
        self.k_reg_w = k_reg_w
        self.tv_w = tv_w
        self.l1 = nn.L1Loss()
        self.adv_loss = nn.BCEWithLogitsLoss()
        self.log_interval = log_interval
        self._step = 0
        self.logger = logging.getLogger('base')

    def training_step(self, batch: Dict[str, Any]):
        self._step += 1
        hr = batch['tgt'].to(self.device)
        lr_real = batch['src'].to(self.device)
        lr_syn, k, sigma, mu, qf = self.module(hr)

        if lr_syn.shape[-2:] != lr_real.shape[-2:]:
            lr_syn = nn.functional.interpolate(lr_syn, size=lr_real.shape[-2:], mode="bicubic", align_corners=False)

        loss_l1 = self.l1(lr_syn, lr_real)
        k_grad_h = k[:, :, 1:, :] - k[:, :, :-1, :]
        k_grad_w = k[:, :, :, 1:] - k[:, :, :, :-1]
        loss_k = torch.norm(k, p=2) + self.k_reg_w * (torch.norm(k_grad_h, p=2) + torch.norm(k_grad_w, p=2))
        n = sigma + mu
        n_grad_h = n[:, :, 1:, :] - n[:, :, :-1, :]
        n_grad_w = n[:, :, :, 1:] - n[:, :, :, :-1]
        loss_tv = self.tv_w * (torch.mean(torch.abs(n_grad_h)) + torch.mean(torch.abs(n_grad_w)))

        if self.discriminator is not None and self.optim_D is not None:
            self.discriminator.train()
            self.optim_D.zero_grad()
            with torch.no_grad():
                lr_syn_detach = lr_syn.detach()
            pred_real = self.discriminator(lr_real)
            pred_fake = self.discriminator(lr_syn_detach)
            real_labels = torch.ones_like(pred_real)
            fake_labels = torch.zeros_like(pred_fake)
            loss_D = 0.5 * (self.adv_loss(pred_real, real_labels) + self.adv_loss(pred_fake, fake_labels))
            loss_D.backward(retain_graph=False)
            self.optim_D.step()

            pred_fake_for_G = self.discriminator(lr_syn)
            loss_G_adv = self.adv_loss(pred_fake_for_G, real_labels)
        else:
            loss_G_adv = 0.0

        loss = loss_l1 + loss_k + loss_tv + self.gan_weight * (loss_G_adv if isinstance(loss_G_adv, torch.Tensor) else 0.0)

        try:
            gan_val = loss_G_adv.item() if hasattr(loss_G_adv, "item") else float(loss_G_adv)
        except Exception:
            gan_val = 0.0
        self._last_metrics = {
            "l1": float(loss_l1.item()),
            "k_reg": float(loss_k.item()),
            "tv": float(loss_tv.item()),
            "gan": gan_val,
            "total": float(loss.item()),
        }

        if self._step % self.log_interval == 0:
            m = self._last_metrics
            self.logger.info(
                f"[deg] step {self._step} l1={m['l1']:.4f} k={m['k_reg']:.4f} "
                f"tv={m['tv']:.4f} gan={m['gan']:.4f} total={m['total']:.4f}"
            )

        return loss


class SRProblem(ImplicitProblem):
    """Stage-2: Train SR backbone (EDSR) on (lr_syn, hr) pairs."""
    def __init__(self, name, module, optimizer, train_data_loader, config, device, scale: int = 4, log_interval: int = 100):
        self.device = device
        self.scale = int(scale)
        super().__init__(name=name, module=module, optimizer=optimizer, train_data_loader=train_data_loader, config=config)
        self.crit_l1 = nn.L1Loss()
        self.log_interval = log_interval
        self._step = 0
        self.logger = logging.getLogger('base')

    def training_step(self, batch: Dict[str, torch.Tensor]):
        self._step += 1
        hr = batch['tgt'].to(self.device)
        lr_syn, _, _, _, _ = self.deg(hr)  # deg is injected by engine.setattr
        sr = self.module(lr_syn)
        loss = self.crit_l1(sr, hr)
        if self._step % self.log_interval == 0:
            self.logger.info(f"[sr] step {self._step} l1={loss.item():.4f}")
        return loss


class ArchProblem(ImplicitProblem):
    """Stage-3: Update deg architecture params using SR validation loss."""
    def __init__(self, name, module, optimizer, train_data_loader, config, device, sr_module, scale: int = 4, log_interval: int = 100):
        self.device = device
        self.scale = int(scale)
        super().__init__(name=name, module=module, optimizer=optimizer, train_data_loader=train_data_loader, config=config)
        self.crit_l1 = nn.L1Loss()
        self.sr_module = sr_module
        self.log_interval = log_interval
        self._step = 0
        self.logger = logging.getLogger('base')

    def training_step(self, batch: Dict[str, torch.Tensor]):
        self._step += 1
        # use validation loader batches
        hr = batch['tgt'].to(self.device)
        lr_syn, _, _, _, _ = self.module(hr)
        # forward through SR without updating SR weights; optimizer for this problem is deg_a_optim only
        sr = self.sr_module(lr_syn)
        loss = self.crit_l1(sr, hr)
        if self._step % self.log_interval == 0:
            self.logger.info(f"[arch] step {self._step} val_l1={loss.item():.4f}")
        return loss


def parse_args():
    # Align with EDSR/train.py: keep CLI minimal, prefer YAML
    parser = argparse.ArgumentParser('Triple-level MLO training for SR (EDSR) using Betty')
    parser.add_argument('--opt', required=True, type=str, help='experiment YAML config')
    parser.add_argument('--root_path', default='../../../', type=str, help='project root for logs/results')
    parser.add_argument('--gpu', type=str)
    parser.add_argument('--world-size', default=1, type=int)
    parser.add_argument('--dist-url', default='tcp://127.0.0.1:23456', type=str)
    parser.add_argument('--rank', default=0, type=int)
    parser.add_argument('--deg_ckpt', type=str, default=None, help='stage1 deg checkpoint path')
    args = parser.parse_args()
    return args


def setup_loaders(opt, logger):
    # train loader feeds both deg and sr (unpaired HR/LR); val loader feeds arch (paired for eval)
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            train_set = create_dataset(dataset_opt)
            train_loader = create_dataloader(train_set, dataset_opt, opt['dist'])
            if logger:
                logger.info(f"Train images: {len(train_set)}, loader iters: {len(train_loader)}")
        elif phase == 'val':
            val_set = create_dataset(dataset_opt)
            val_loader = create_dataloader(val_set, dataset_opt, opt['dist'])
            if logger:
                logger.info(f"Val images: {len(val_set)}")
        else:
            continue
    return train_set, train_loader, val_set, val_loader


def main():
    args = parse_args()
    opt = option.parse(args.opt, args.root_path, is_train=True)
    opt = option.dict_to_nonedict(opt)

    # logging
    util.mkdir_and_rename(opt['path']['experiments_root'])
    util.mkdirs((p for k, p in opt['path'].items() if k != 'experiments_root'))
    util.setup_logger('base', opt['path']['log'], 'train_mlo_sr', level=logging.INFO, screen=True, tofile=True)
    logger = logging.getLogger('base')
    logger.info(option.dict2str(opt))

    # distributed flag
    opt['dist'] = False

    # loaders
    train_set, train_loader, val_set, val_loader = setup_loaders(opt, logger)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # SR backbone via project builder (EDSR)
    sr_model = create_model(opt)
    sr_net = sr_model.netSR  # may be DataParallel
    # unwrap DataParallel and move to device to avoid cross-device overhead
    if hasattr(sr_net, 'module'):
        sr_net = sr_net.module
    sr_net = sr_net.to(device)
    # read SR optimizer lr from YAML
    train_cfg = opt['train']
    total_iters = int(train_cfg.get('niter', 5000))
    optims = train_cfg.get('optimizers', {})
    sr_lr = float(optims.get('netSR', {}).get('lr', 1e-4))
    sr_optimizer = torch.optim.Adam(sr_net.parameters(), lr=sr_lr)

    # Degradation generator (respect scale)
    scale = int(opt.get('scale', 4))
    deg = DegradationGenerator(in_ch=3, base_ch=64, scale=scale).to(device)
    if args.deg_ckpt:
        state = torch.load(args.deg_ckpt, map_location=device)
        sd = state.get('deg') or state.get('module_state') or state
        missing, unexpected = deg.load_state_dict(sd, strict=False)
        logger.info(f"Loaded deg from {args.deg_ckpt}, missing={len(missing)}, unexpected={len(unexpected)}")
    # deg optimizers from YAML
    deg_w_lr = float(optims.get('deg_w', {}).get('lr', 1e-4))
    deg_a_lr = float(optims.get('deg_a', {}).get('lr', 1e-4))
    d_lr = float(optims.get('deg_d', {}).get('lr', 5e-5))
    deg_w_optim = torch.optim.Adam(weight_parameters(deg), lr=deg_w_lr)
    deg_a_optim = torch.optim.Adam(arch_parameters(deg), lr=deg_a_lr)

    # loss weights from YAML
    losses_cfg = train_cfg.get('losses', {})
    k_reg_w = float(losses_cfg.get('deg_kreg', {}).get('weight', 0.1))
    tv_w = float(losses_cfg.get('deg_tv', {}).get('weight', 0.05))
    gan_w = float(losses_cfg.get('deg_gan', {}).get('weight', 0.01))

    disc = PatchDiscriminator().to(device)
    optim_D = torch.optim.Adam(disc.parameters(), lr=d_lr, betas=(0.5, 0.999))

    # Betty configs
    inner_cfg = Config(type='darts', unroll_steps=1)
    outer_cfg = Config(retain_graph=True)
    engine_cfg = EngineConfig(valid_step=int(train_cfg.get('val_freq', 1000)), train_iters=total_iters, roll_back=True)

    log_interval = int(opt.get('logger', {}).get('print_freq', 100))

    # problems
    deg_prob = DegProblem(
        name='deg', module=deg, optimizer=deg_w_optim, train_data_loader=train_loader, config=inner_cfg,
        discriminator=disc, optim_D=optim_D, gan_weight=gan_w, k_reg_w=k_reg_w, tv_w=tv_w, log_interval=log_interval,
        device=device,
    )
    sr_prob = SRProblem(name='sr', module=sr_net, optimizer=sr_optimizer, train_data_loader=train_loader, config=inner_cfg, device=device, scale=scale, log_interval=log_interval)
    # inject deg into sr_prob for synthetic LR
    setattr(sr_prob, 'deg', deg)

    arch_prob = ArchProblem(name='arch', module=deg, optimizer=deg_a_optim, train_data_loader=val_loader, config=outer_cfg, device=device, sr_module=sr_net, scale=scale, log_interval=log_interval)

    problems = [deg_prob, sr_prob, arch_prob]
    l2u = {deg_prob: [sr_prob, arch_prob]}
    u2l = {arch_prob: [deg_prob]}

    engine = Engine(config=engine_cfg, problems=problems, dependencies={'l2u': l2u, 'u2l': u2l})
    engine.run()

    # save checkpoints
    torch.save({'sr_module': sr_net.state_dict()}, os.path.join(opt['path']['experiments_root'], 'sr_final.pt'))
    torch.save({'deg_module': deg.state_dict()}, os.path.join(opt['path']['experiments_root'], 'deg_final.pt'))

    logger.info('MLO training finished.')


if __name__ == '__main__':
    main()
