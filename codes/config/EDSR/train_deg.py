import argparse
import logging
import os
import time
from typing import Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import sys
sys.path.append('../../')
import utils as util
import utils.option as option
from data import create_dataloader, create_dataset

from mlo_deg import DegradationGenerator, PatchDiscriminator, weight_parameters, arch_parameters


def parse_args():
    # Align with EDSR/train.py: favor YAML-driven config
    parser = argparse.ArgumentParser(description='Stage-1: train degradation generator only')
    parser.add_argument('--opt', required=True, type=str, help='experiment YAML file')
    parser.add_argument('--root_path', default='../../../', type=str, help='project root for results/logs')
    # distributed args kept for consistency (unused here)
    parser.add_argument('--gpu', type=str)
    parser.add_argument('--world-size', default=1, type=int)
    parser.add_argument('--dist-url', default='tcp://127.0.0.1:23456', type=str)
    parser.add_argument('--rank', default=0, type=int)
    # resume ckpt path optional
    parser.add_argument('--resume', type=str, default=None)
    return parser.parse_args()


def setup_loaders(opt, logger):
    train_set = val_set = train_loader = val_loader = None
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            train_set = create_dataset(dataset_opt)
            train_loader = create_dataloader(train_set, dataset_opt, opt['dist'])
            if logger:
                logger.info(f"Train images: {len(train_set)}, iters/epoch: {len(train_loader)}")
        elif phase == 'val':
            val_set = create_dataset(dataset_opt)
            val_loader = create_dataloader(val_set, dataset_opt, opt['dist'])
            if logger:
                logger.info(f"Val images: {len(val_set)}")
    return train_set, train_loader, val_set, val_loader


def evaluate_l1(model: torch.nn.Module, loader: DataLoader, device: torch.device, criterion) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            hr = batch['tgt'].to(device)
            lr_real = batch['src'].to(device)
            lr_syn, _, _, _, _ = model(hr)
            if lr_syn.shape[-2:] != lr_real.shape[-2:]:
                lr_syn = nn.functional.interpolate(lr_syn, size=lr_real.shape[-2:], mode='bicubic', align_corners=False)
            loss = criterion(lr_syn, lr_real)
            bsz = hr.size(0)
            total += loss.item() * bsz
            count += bsz
    model.train()
    return total / max(1, count)


def main():
    args = parse_args()

    opt = option.parse(args.opt, args.root_path, is_train=True)
    opt = option.dict_to_nonedict(opt)
    opt['dist'] = False

    util.mkdir_and_rename(opt['path']['experiments_root'])
    util.mkdirs((p for k, p in opt['path'].items() if k != 'experiments_root'))
    util.setup_logger('base', opt['path']['log'], 'train_deg', level=logging.INFO, screen=True, tofile=True)
    logger = logging.getLogger('base')
    logger.info(option.dict2str(opt))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # data
    _, train_loader, _, val_loader = setup_loaders(opt, logger)

    # model & optim
    deg = DegradationGenerator(in_ch=3, base_ch=64).to(device)
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        sd = state.get('deg') or state.get('module_state') or state
        deg.load_state_dict(sd, strict=False)
        logger.info(f"Loaded deg weights from {args.resume}")
    # read training iters & frequencies from YAML
    train_cfg = opt['train']
    total_iters = int(train_cfg.get('niter', 20000))
    val_interval = int(train_cfg.get('val_freq', 1000))
    log_interval = int(opt['logger'].get('print_freq', 100))
    save_interval = int(opt['logger'].get('save_checkpoint_freq', 2000))

    # build optimizers from YAML
    optims = train_cfg.get('optimizers', {})
    deg_w_lr = float(optims.get('deg_w', {}).get('lr', 1e-4))
    deg_a_lr = float(optims.get('deg_a', {}).get('lr', 1e-4))
    d_lr = float(optims.get('deg_d', {}).get('lr', 5e-5))

    deg_w_optim = torch.optim.Adam(weight_parameters(deg), lr=deg_w_lr)
    deg_a_optim = torch.optim.Adam(arch_parameters(deg), lr=deg_a_lr)

    # loss weights
    losses_cfg = train_cfg.get('losses', {})
    k_reg_w = float(losses_cfg.get('deg_kreg', {}).get('weight', 0.1))
    tv_w = float(losses_cfg.get('deg_tv', {}).get('weight', 0.05))
    gan_w = float(losses_cfg.get('deg_gan', {}).get('weight', 0.01))

    disc = PatchDiscriminator().to(device)
    optim_D = torch.optim.Adam(disc.parameters(), lr=d_lr, betas=(0.5, 0.999))

    criterion = nn.L1Loss()
    bce = nn.BCEWithLogitsLoss()

    best_val = float('inf')
    global_step = 0

    pbar = tqdm(total=total_iters, dynamic_ncols=True)
    while global_step < total_iters:
        for batch in train_loader:
            global_step += 1
            hr = batch['tgt'].to(device)
            lr_real = batch['src'].to(device)
            lr_syn, k, sigma, mu, qf = deg(hr)

            if lr_syn.shape[-2:] != lr_real.shape[-2:]:
                lr_syn = nn.functional.interpolate(lr_syn, size=lr_real.shape[-2:], mode='bicubic', align_corners=False)

            loss_l1 = criterion(lr_syn, lr_real)
            k_grad_h = k[:, :, 1:, :] - k[:, :, :-1, :]
            k_grad_w = k[:, :, :, 1:] - k[:, :, :, :-1]
            loss_k = torch.norm(k, p=2) + k_reg_w * (torch.norm(k_grad_h, p=2) + torch.norm(k_grad_w, p=2))
            n = sigma + mu
            n_grad_h = n[:, :, 1:, :] - n[:, :, :-1, :]
            n_grad_w = n[:, :, :, 1:] - n[:, :, :, :-1]
            loss_tv = tv_w * (torch.mean(torch.abs(n_grad_h)) + torch.mean(torch.abs(n_grad_w)))

            disc.train()
            optim_D.zero_grad()
            with torch.no_grad():
                lr_syn_detach = lr_syn.detach()
            pred_real = disc(lr_real)
            pred_fake = disc(lr_syn_detach)
            real_labels = torch.ones_like(pred_real)
            fake_labels = torch.zeros_like(pred_fake)
            loss_D = 0.5 * (bce(pred_real, real_labels) + bce(pred_fake, fake_labels))
            loss_D.backward(retain_graph=False)
            optim_D.step()

            pred_fake_for_G = disc(lr_syn)
            loss_G_adv = bce(pred_fake_for_G, real_labels)

            loss = loss_l1 + loss_k + loss_tv + gan_w * loss_G_adv

            deg_w_optim.zero_grad()
            deg_a_optim.zero_grad()
            loss.backward()
            deg_w_optim.step()
            deg_a_optim.step()

            if global_step % log_interval == 0:
                gan_val = float(loss_G_adv.item()) if isinstance(loss_G_adv, torch.Tensor) else float(loss_G_adv)
                logger.info(
                    f"step {global_step}/{total_iters} | l1 {loss_l1.item():.5f} k_reg {loss_k.item():.5f} tv {loss_tv.item():.5f} gan {gan_val:.5f} total {loss.item():.5f}"
                )

            if val_loader and global_step % val_interval == 0:
                val_l1 = evaluate_l1(deg, val_loader, device, criterion)
                logger.info(f"val_l1 {val_l1:.6f} @ step {global_step}")
                if val_l1 < best_val:
                    best_val = val_l1
                    save_path = os.path.join(opt['path']['experiments_root'], 'deg_best.pt')
                    torch.save({'deg': deg.state_dict(), 'val_l1': best_val, 'step': global_step}, save_path)
                    logger.info(f"Saved best deg to {save_path}")

            if global_step % save_interval == 0:
                save_path = os.path.join(opt['path']['experiments_root'], f'deg_{global_step}.pt')
                torch.save({'deg': deg.state_dict(), 'step': global_step}, save_path)
                logger.info(f"Checkpoint saved to {save_path}")

            pbar.update(1)
            if global_step >= total_iters:
                break
    pbar.close()

    final_path = os.path.join(opt['path']['experiments_root'], 'deg_final.pt')
    torch.save({'deg': deg.state_dict(), 'step': global_step}, final_path)
    logger.info(f"Training finished. Final weights saved to {final_path}")


if __name__ == '__main__':
    main()
