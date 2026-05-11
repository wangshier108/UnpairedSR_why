import argparse
import logging
import os
import time
from typing import Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import copy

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


# class DegProblem(ImplicitProblem):
#     """Stage-1: Train degradation generator with L1+regs (+optional PatchGAN)."""

#     def __init__(self, *args, discriminator: nn.Module = None, optim_D: torch.optim.Optimizer = None,
#                  gan_weight: float = 0.01, k_reg_w: float = 0.1, tv_w: float = 0.05,
#                  log_interval: int = 100, **kwargs):
#         device = kwargs.pop('device', None)
#         super().__init__(*args, **kwargs)
#         self.device = device if device is not None else torch.device('cpu')
#         self.discriminator = discriminator
#         self.optim_D = optim_D
#         self.gan_weight = gan_weight
#         self.k_reg_w = k_reg_w
#         self.tv_w = tv_w
#         self.l1 = nn.L1Loss()
#         self.adv_loss = nn.BCEWithLogitsLoss()
#         self.log_interval = log_interval
#         self._step = 0
#         self.logger = logging.getLogger('base')

#     def training_step(self, batch: Dict[str, Any]):
#         self._step += 1
#         hr = batch['tgt'].to(self.device)
#         lr_real = batch['src'].to(self.device)
#         lr_syn, k, sigma, mu, qf = self.module(hr)

#         if lr_syn.shape[-2:] != lr_real.shape[-2:]:
#             lr_syn = nn.functional.interpolate(lr_syn, size=lr_real.shape[-2:], mode="bicubic", align_corners=False)

#         loss_l1 = self.l1(lr_syn, lr_real)
#         k_grad_h = k[:, :, 1:, :] - k[:, :, :-1, :]
#         k_grad_w = k[:, :, :, 1:] - k[:, :, :, :-1]
#         loss_k = torch.norm(k, p=2) + self.k_reg_w * (torch.norm(k_grad_h, p=2) + torch.norm(k_grad_w, p=2))
#         n = sigma + mu
#         n_grad_h = n[:, :, 1:, :] - n[:, :, :-1, :]
#         n_grad_w = n[:, :, :, 1:] - n[:, :, :, :-1]
#         loss_tv = self.tv_w * (torch.mean(torch.abs(n_grad_h)) + torch.mean(torch.abs(n_grad_w)))

#         if self.discriminator is not None and self.optim_D is not None:
#             self.discriminator.train()
#             self.optim_D.zero_grad()
#             with torch.no_grad():
#                 lr_syn_detach = lr_syn.detach()
#             pred_real = self.discriminator(lr_real)
#             pred_fake = self.discriminator(lr_syn_detach)
#             real_labels = torch.ones_like(pred_real)
#             fake_labels = torch.zeros_like(pred_fake)
#             loss_D = 0.5 * (self.adv_loss(pred_real, real_labels) + self.adv_loss(pred_fake, fake_labels))
#             loss_D.backward(retain_graph=False)
#             self.optim_D.step()

#             pred_fake_for_G = self.discriminator(lr_syn)
#             loss_G_adv = self.adv_loss(pred_fake_for_G, real_labels)
#         else:
#             loss_G_adv = 0.0

#         loss = loss_l1 + loss_k + loss_tv + self.gan_weight * (loss_G_adv if isinstance(loss_G_adv, torch.Tensor) else 0.0)

#         try:
#             gan_val = loss_G_adv.item() if hasattr(loss_G_adv, "item") else float(loss_G_adv)
#         except Exception:
#             gan_val = 0.0
#         self._last_metrics = {
#             "l1": float(loss_l1.item()),
#             "k_reg": float(loss_k.item()),
#             "tv": float(loss_tv.item()),
#             "gan": gan_val,
#             "total": float(loss.item()),
#         }

#         if self._step % self.log_interval == 0:
#             m = self._last_metrics
#             self.logger.info(
#                 f"[deg] step {self._step} l1={m['l1']:.4f} k={m['k_reg']:.4f} "
#                 f"tv={m['tv']:.4f} gan={m['gan']:.4f} total={m['total']:.4f}"
#             )

#         return loss

class DegProblem(ImplicitProblem):
    """退化生成器 G 的 inner problem（可选 PatchGAN 判别器，可按需扩展）"""

    def __init__(self, *args, discriminator: nn.Module = None, optim_D: torch.optim.Optimizer = None,
                 k_reg_w: float = 0.1, tv_w: float = 0.05, gan_w: float = 0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.discriminator = discriminator
        self.optim_D = optim_D
        self.k_reg_w = float(k_reg_w)
        self.tv_w = float(tv_w)
        self.gan_w = float(gan_w)
        self.l1 = nn.L1Loss()
        self.adv_loss = nn.BCEWithLogitsLoss()
        # ensure device is available for moving batches
        try:
            self.device = next(self.module.parameters()).device
        except Exception:
            self.device = torch.device('cpu')

    def training_step(self, batch: Dict[str, Any]):
        hr = batch["tgt"].to(self.device)
        lr_real = batch["src"].to(self.device)
        lr_syn, k, sigma, mu, qf = self.module(hr)
        # Ensure lr_syn matches lr_real spatial size for loss/discriminator
        if lr_syn.shape[-2:] != lr_real.shape[-2:]:
            lr_syn = nn.functional.interpolate(
                lr_syn, size=lr_real.shape[-2:], mode="bicubic", align_corners=False
            )
        loss_l1 = self.l1(lr_syn, lr_real)
        # kernel 正则（近似稀疏+光滑）
        k_grad_h = k[:, :, 1:, :] - k[:, :, :-1, :]
        k_grad_w = k[:, :, :, 1:] - k[:, :, :, :-1]
        loss_k = torch.norm(k, p=2) + self.k_reg_w * (torch.norm(k_grad_h, p=2) + torch.norm(k_grad_w, p=2))
        # 噪声 TV 正则
        n = sigma + mu
        n_grad_h = n[:, :, 1:, :] - n[:, :, :-1, :]
        n_grad_w = n[:, :, :, 1:] - n[:, :, :, :-1]
        loss_tv = self.tv_w * (torch.mean(torch.abs(n_grad_h)) + torch.mean(torch.abs(n_grad_w)))

        # PatchGAN: 更新判别器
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
            # 仅用于更新判别器，无需保留计算图，避免内存增长导致速度变慢
            loss_D.backward(retain_graph=False)
            self.optim_D.step()

            # 对 G 的对抗损失
            pred_fake_for_G = self.discriminator(lr_syn)
            loss_G_adv = self.adv_loss(pred_fake_for_G, real_labels)
        else:
            loss_G_adv = 0.0

        loss = loss_l1 + loss_k + loss_tv + self.gan_w * loss_G_adv
        # 记录最近的损失用于进度打印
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
    def set_degradation(self, deg_module: nn.Module):
        # Used to generate lr_syn from hr for additional fake branch supervision
        self.deg_module = deg_module

    def training_step(self, batch: Dict[str, torch.Tensor]):
        self._step += 1
        hr = batch['tgt'].to(self.device)
        with torch.no_grad():
            lr_syn, _, _, _, _ = self.deg_module(hr)  # deg_module is set by set_degradation
            # print(f"why lr_syn.shape:{lr_syn.shape}, hr.shape:{hr.shape}")
        sr = self.module(lr_syn)
        loss = self.crit_l1(sr, hr)
        if self._step % self.log_interval == 0:
            self.logger.info(f"[sr] step {self._step} l1={loss.item():.4f}")
        return loss


class CheckpointEngine(Engine):
    """Engine with periodic checkpoint saving for SR/Deg and optimizers."""

    def __init__(self, *args, ckpt_freq: int = 0, ckpt_dir: str = None,
                 sr_net=None, deg=None, sr_opt=None, deg_w_opt=None, deg_a_opt=None, disc_opt=None, **kwargs):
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
                # unified ckpt for resume
                ckpt_path = os.path.join(self.ckpt_dir, f"ckpt_{self.global_step}.pt")
                torch.save({
                    'global_step': self.global_step,
                    'sr_net': self.sr_net.state_dict() if self.sr_net is not None else None,
                    'deg_net': self.deg.state_dict() if self.deg is not None else None,
                    'sr_optimizer': self.sr_opt.state_dict() if self.sr_opt is not None else None,
                    'deg_w_optimizer': self.deg_w_opt.state_dict() if self.deg_w_opt is not None else None,
                    'deg_a_optimizer': self.deg_a_opt.state_dict() if self.deg_a_opt is not None else None,
                    'disc_optimizer': self.disc_opt.state_dict() if self.disc_opt is not None else None,
                }, ckpt_path)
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

class ArchProblem(ImplicitProblem):
    """Validate and update SR using paired validation set; independent of Deg."""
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
        lr = batch['src'].to(self.device)
        hr = batch['tgt'].to(self.device)
        sr = self.module(lr)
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
    # Build separate datasets and loaders for deg and sr; val loader feeds arch (paired eval)
    train_set_deg = None
    train_set_sr = None
    train_loader_deg = None
    train_loader_sr = None
    val_set = None
    val_loader = None

    print("why:", opt['datasets'])
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            # Create two independent dataset instances to avoid shared internal state/iterators
            deg_opt = copy.deepcopy(dataset_opt)
            sr_opt = copy.deepcopy(dataset_opt)
            # Give distinct names for clarity in logs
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
                logger.info(
                    f"Train(deg) images: {len(train_set_deg)}, iters: {len(train_loader_deg)}"
                )
                logger.info(
                    f"Train(sr) images: {len(train_set_sr)}, iters: {len(train_loader_sr)}"
                )
        elif phase == 'val':
            val_set = create_dataset(dataset_opt)
            val_loader = create_dataloader(val_set, dataset_opt, opt['dist'])
            if logger:
                logger.info(f"Val images: {len(val_set)}")
        else:
            continue
    return train_set_deg, train_set_sr, train_loader_deg, train_loader_sr, val_set, val_loader


def main():
    args = parse_args()
    opt = option.parse(args.opt, args.root_path, is_train=True)
    opt = option.dict_to_nonedict(opt)

    # logging
    # util.mkdir_and_rename(opt['path']['experiments_root'])
    util.mkdirs((p for k, p in opt['path'].items() if k != 'experiments_root'))
    util.setup_logger('base', opt['path']['log'], 'train_mlo_sr', level=logging.INFO, screen=True, tofile=True)
    logger = logging.getLogger('base')
    logger.info(option.dict2str(opt))

    # distributed flag
    opt['dist'] = False

    # loaders
    train_set_deg, train_set_sr, train_loader_deg, train_loader_sr, val_set, val_loader = setup_loaders(opt, logger)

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
    # deg optimizers from YAML (separate weight vs architecture params)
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

    # optional resume
    resume_path = train_cfg.get('resume_state', None)
    start_step = 0
    print("why resume_path:", resume_path)
    # print("why os.path.isfile(resume_path):", os.path.isfile(resume_path))
    if resume_path:
        state = torch.load(resume_path, map_location=device)
        if state.get('sr_net'):
            sr_net.load_state_dict(state['sr_net'])
        if state.get('deg_net'):
            deg.load_state_dict(state['deg_net'])
        if state.get('sr_optimizer') and state['sr_optimizer']:
            sr_optimizer.load_state_dict(state['sr_optimizer'])
        if state.get('deg_w_optimizer') and state['deg_w_optimizer']:
            deg_w_optim.load_state_dict(state['deg_w_optimizer'])
        if state.get('deg_a_optimizer') and state['deg_a_optimizer']:
            deg_a_optim.load_state_dict(state['deg_a_optimizer'])
        if state.get('disc_optimizer') and state['disc_optimizer']:
            optim_D.load_state_dict(state['disc_optimizer'])
        start_step = int(state.get('global_step', 0))
        logger.info(f"Resumed from {resume_path} at global_step={start_step}")

    # Betty configs
    inner_cfg = Config(type='darts', unroll_steps=1)
    outer_cfg = Config(retain_graph=True)
    engine_cfg = EngineConfig(valid_step=int(train_cfg.get('val_freq', 1000)), train_iters=total_iters, roll_back=True)

    log_interval = int(opt.get('logger', {}).get('print_freq', 100))

    deg_prob = DegProblem(
        name='deg', module=deg, optimizer=deg_w_optim, train_data_loader=train_loader_deg, config=inner_cfg,
        discriminator=disc, optim_D=optim_D, k_reg_w=k_reg_w, tv_w=tv_w, gan_w=gan_w,
    )
    sr_prob = SRProblem(name='sr', module=sr_net, optimizer=sr_optimizer, train_data_loader=train_loader_sr, config=inner_cfg, device=device, scale=scale, log_interval=log_interval)

    sr_prob.set_degradation(deg)

    arch_prob = ArchProblem(name='arch', module=sr_net, optimizer=deg_a_optim, train_data_loader=val_loader, config=outer_cfg, device=device, scale=scale, log_interval=log_interval)

    # problems = [netG, netD, unet, arch]
    # l2u = {netG: [unet], netG: [arch]}
    # u2l = {arch: [netG]}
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

    if start_step > 0:
        # Align per-problem local step counters to resume point for consistent logging
        for p in (deg_prob, sr_prob, arch_prob):
            try:
                p._step = start_step
            except Exception:
                pass
        try:
            engine.global_step = start_step
            logger.info(f"Resume set engine.global_step={start_step}")
        except Exception:
            logger.info("Resume: failed to set engine.global_step, continuing from 0")

    engine.run()

    # save checkpoints
    torch.save({'sr_module': sr_net.state_dict()}, os.path.join(opt['path']['experiments_root'], 'sr_final.pt'))
    torch.save({'deg_module': deg.state_dict()}, os.path.join(opt['path']['experiments_root'], 'deg_final.pt'))

    logger.info('MLO training finished.')


if __name__ == '__main__':
    main()
