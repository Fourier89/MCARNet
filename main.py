import torch, os, sys, torchvision, argparse
import torchvision.transforms as tfs
from models import *
import time, math
import numpy as np
from torch.backends import cudnn
from torch import optim
import torch, warnings
from torch import nn
import torch.nn.functional as F
from tensorboardX import SummaryWriter
from tqdm import tqdm
import torchvision.utils as vutils
warnings.filterwarnings('ignore')

# --- DDP Imports ---
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader

from data_loader import *
from utils import *
from utils.option import log_dir, model_name, opt

# 使用可配置的随机种子（默认 42，支持多种子实验）
seed = getattr(opt, 'seed', 42)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
cudnn.deterministic = True
cudnn.benchmark = False

#DDP Initialization
local_rank = int(os.environ.get("LOCAL_RANK", -1))
if opt.use_ddp and local_rank != -1:
    dist.init_process_group(backend='nccl')
    torch.cuda.set_device(local_rank)
    world_size = dist.get_world_size()
    opt.device = torch.device('cuda', local_rank)
else:
    opt.device = 'cuda' if torch.cuda.is_available() else 'cpu'

is_main_process = (local_rank in [-1, 0])

#Reduce Mean Helper for DDP Logging
def reduce_mean(tensor, nprocs):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= nprocs
    return rt

if is_main_process:
    setup_console_logger(log_dir, model_name)
    print('log_dir :', log_dir)
    print('model_name:', model_name)

import csv
from datetime import datetime, timedelta

LOG_CSV = os.path.join(log_dir, 'csv', 'model_saves.csv')

def log_model_save_csv(step, max_psnr, max_ssim, best_lpips=None, log_file=LOG_CSV):
    if not is_main_process: return
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    exists = os.path.exists(log_file)
    with open(log_file, 'a', newline='') as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(['timestamp', 'step', 'max_psnr', 'max_ssim', 'best_lpips'])
        writer.writerow([
            datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            int(step),
            float(max_psnr),
            float(max_ssim),
            '' if best_lpips is None else float(best_lpips)
        ])



T=opt.steps	

def train(net, loader_train, loader_test, optim, criterion, scaler, scheduler=None):
    losses=[]
    start_step=0
    max_ssim=0
    max_psnr=0
    min_lpips = float('inf') if opt.lpips_eval else None 
    ssims=[]
    psnrs=[]
    lpips_list = [] if opt.lpips_eval else None
    
    # Helper to get base model in DDP/DP wrapper
    base_net = net.module if hasattr(net, 'module') else net
    
    if opt.resume and os.path.exists(opt.model_dir):
        if is_main_process: print(f'Resume from {opt.model_dir}')
        ckp = torch.load(opt.model_dir, map_location=opt.device, weights_only=False)
        base_net.load_state_dict(ckp['model'])
        start_step = ckp['step']
        max_ssim = ckp['max_ssim']
        max_psnr = ckp['max_psnr']
        psnrs = ckp['psnrs']
        ssims = ckp['ssims']
        if opt.lpips_eval:
            min_lpips = ckp['min_lpips']
            lpips_list = ckp['lpips_list']
        if scheduler is not None and 'scheduler_state_dict' in ckp:
            scheduler.load_state_dict(ckp['scheduler_state_dict'])
            if is_main_process: print(f'The scheduler state has been restored, current last_epoch: {scheduler.last_epoch}')
        if is_main_process: print(f'start_step:{start_step} start training ---')
        epoch = start_step // len(loader_train)
    elif getattr(opt, 'pretrained_baseline', None):
        if not os.path.exists(opt.pretrained_baseline):
            raise FileNotFoundError(f'Pretrained baseline weight not found: {opt.pretrained_baseline}')
        if is_main_process:
            print(f'Initializing {opt.net} from pretrained PGL-Net baseline: {opt.pretrained_baseline}')
        base_ckp = torch.load(opt.pretrained_baseline, map_location=opt.device, weights_only=False)
        initialize_mcar_from_pglnet(base_net, base_ckp)
        if is_main_process:
            print('Zero-init residual transfer complete (detail_scale=0, local_scale=0, std_scale=0). Starting fine-tuning ***')
        epoch = 0
    else:
        if is_main_process: print('Train from scratch *** ')
        epoch = 0
        
    if opt.use_ddp and hasattr(loader_train, 'sampler') and isinstance(loader_train.sampler, DistributedSampler):
        loader_train.sampler.set_epoch(epoch)
        if is_main_process: 
            print(f'[*] DistributedSampler initially seeded with epoch: {epoch}')
            
    writer = SummaryWriter(log_dir=log_dir, comment=model_name) if is_main_process else None
    train_iter = iter(loader_train)
    batches_per_epoch = len(loader_train)
    total_epochs = math.ceil(opt.steps / batches_per_epoch)
    epoch_loss_total = 0.0
    epoch_loss_count = 0
    training_started = time.monotonic()

    steps = range(start_step + 1, opt.steps + 1)
    progress = steps
    if is_main_process:
        progress = tqdm(
            steps, initial=start_step, total=opt.steps, unit="step",
            desc=f"Training Epoch {epoch + 1}/{total_epochs}",
            dynamic_ncols=True, disable=None,
        )

    for step in progress:
        net.train()
        lr = opt.lr
        if not opt.no_lr_sche:
            if scheduler is not None:
                scheduler.step()
                lr = scheduler.get_last_lr()[0]
            else:
                lr = lr_schedule_cosdecay(step, T, opt.lr, eta_min=opt.eta_min)
                for param_group in optim.param_groups:
                    param_group["lr"] = lr  
        try:
            x, y = next(train_iter)
        except StopIteration:
            epoch += 1
            if is_main_process:
                epoch_loss_total = 0.0
                epoch_loss_count = 0
                progress.set_description(f"Training Epoch {epoch + 1}/{total_epochs}", refresh=False)
            if opt.use_ddp and hasattr(loader_train, 'sampler') and isinstance(loader_train.sampler, DistributedSampler):
                loader_train.sampler.set_epoch(epoch)
            train_iter = iter(loader_train)
            x, y = next(train_iter)

        x = x.to(opt.device, non_blocking=True)  
        y = y.to(opt.device, non_blocking=True)  

        optim.zero_grad()
        if opt.amp:
            with torch.cuda.amp.autocast():
                out = net(x)
                loss_config = criterion[-1]
                l1_loss_val = criterion[0](out, y).mean()
                loss = l1_loss_val

                if loss_config['use_fft']:
                    fft_loss_val = criterion[1](out, y)
                    loss += loss_config['fft_weight'] * fft_loss_val
            
            if torch.isnan(loss).any() or torch.isinf(loss).any():
                if is_main_process: print(f"Warning: NaN/Inf detected in loss at step {step}, skipping gradient update")
                continue
            
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            out = net(x)
            loss_config = criterion[-1]
            l1_loss_val = criterion[0](out, y).mean()
            loss = l1_loss_val
            
            if loss_config['use_fft']:
                    fft_loss_val = criterion[1](out, y)
                    loss += loss_config['fft_weight'] * fft_loss_val

            loss.backward()
            optim.step()

        if opt.use_ddp and local_rank != -1:
            loss_for_log = reduce_mean(loss.detach(), world_size)
        else:
            loss_for_log = loss.detach()

        if is_main_process:
            loss_value = loss_for_log.item()
            losses.append(loss_value)
            epoch_loss_total += loss_value
            epoch_loss_count += 1
            epoch_avg_loss = epoch_loss_total / epoch_loss_count
            progress.set_postfix(
                loss=f"{loss_value:.4f}", avg_loss=f"{epoch_avg_loss:.4f}", lr=f"{lr:.2e}",
                refresh=False,
            )
            writer.add_scalar('data/loss', loss_value, step)

        if step % opt.eval_step == 0 and step > 0:
            if is_main_process:
                with torch.no_grad():
                    validation = test(base_net, loader_test, max_psnr, max_ssim, step)
                val_ssim, val_psnr = validation[:2]
                val_lpips = validation[2] if opt.lpips_eval else None
                elapsed = time.monotonic() - training_started
                remaining = elapsed * (opt.steps - step) / (step - start_step)
                summary = [
                    f"Epoch [{epoch + 1}/{total_epochs}]",
                    f"Step [{step}/{opt.steps}]",
                    f"Loss: {epoch_avg_loss:.6f}",
                    f"PSNR: {val_psnr:.4f} dB (best: {max(max_psnr, val_psnr):.4f})",
                ]
                if not opt.val_only_psnr:
                    summary.append(f"SSIM: {val_ssim:.4f}")
                    if val_lpips is not None:
                        summary.append(f"LPIPS: {val_lpips:.4f}")
                summary.extend([
                    f"LR: {lr:.2e}",
                    f"Elapsed: {timedelta(seconds=int(elapsed))}",
                    f"ETA: {timedelta(seconds=int(remaining))}",
                ])
                progress.write(" | ".join(summary))

                psnr_normalizer.update(val_psnr)
                if opt.val_only_psnr:
                    psnr_norm = psnr_normalizer.norm(float(val_psnr))
                    score = psnr_norm  
                else:
                    score = compute_score_normalized(
                        val_psnr, val_ssim, val_lpips if opt.lpips_eval else None,
                        use_lpips=bool(opt.lpips_eval), psnr_normer=psnr_normalizer
                    )

                candidate = {
                    'step': step,
                    'max_psnr': max_psnr,
                    'max_ssim': max_ssim,
                    'min_lpips': min_lpips if opt.lpips_eval else None,
                    'psnr': val_psnr,
                    'ssim': val_ssim,
                    'psnrs': psnrs,
                    'ssims': ssims,
                    'lpips_list': lpips_list if opt.lpips_eval else None,
                    'lpips': val_lpips if (opt.lpips_eval and not opt.val_only_psnr) else None, 
                    'losses': losses,
                    'model': base_net.state_dict(),
                    'score': score,
                    'save_dir': opt.model_dir,
                    'val_only_psnr': opt.val_only_psnr  
                }
                
                entered = update_frontier(candidate, bool(opt.lpips_eval), frontier_root=opt.frontier_root, model_name=opt.frontier_model_name)
                if entered:
                    if opt.val_only_psnr:
                        print(f"Frontier updated with step {step}: PSNR={val_psnr:.4f}, SSIM=NA, LPIPS=NA, score={score:.6f}")
                    else:
                        print(f"Frontier updated with step {step}: PSNR={val_psnr:.4f}, SSIM={val_ssim:.4f}, LPIPS={val_lpips if opt.lpips_eval else 'NA'}, score={score:.6f}")
                
                writer.add_scalar('data/ssim',val_ssim,step)
                writer.add_scalar('data/psnr',val_psnr,step)
                if opt.lpips_eval: writer.add_scalar('data/lpips', val_lpips, step)
                
                scalar_dict = {'ssim': val_ssim, 'psnr': val_psnr}
                if opt.lpips_eval: scalar_dict['lpips'] = val_lpips
                writer.add_scalars('group', scalar_dict, step)

                ssims.append(val_ssim)
                psnrs.append(val_psnr)
                if opt.lpips_eval:
                    lpips_list.append(val_lpips)
                    if opt.val_only_psnr:
                        if val_psnr > max_psnr:
                            max_psnr = max(max_psnr, val_psnr)
                            min_lpips = val_lpips
                            _save_checkpoint(step, max_psnr, max_ssim, min_lpips, ssims, psnrs, lpips_list, losses, base_net, scheduler)
                    else:
                        if val_ssim > max_ssim and val_psnr > max_psnr:
                            max_ssim = max(max_ssim, val_ssim)
                            max_psnr = max(max_psnr, val_psnr)
                            min_lpips = val_lpips
                            _save_checkpoint(step, max_psnr, max_ssim, min_lpips, ssims, psnrs, lpips_list, losses, base_net, scheduler)
                else:
                    if opt.val_only_psnr:
                        if val_psnr > max_psnr:
                            max_psnr = max(max_psnr, val_psnr)
                            _save_checkpoint(step, max_psnr, max_ssim, min_lpips, ssims, psnrs, None, losses, base_net, scheduler)
                    else:
                        if val_ssim > max_ssim and val_psnr > max_psnr:
                            max_ssim = max(max_ssim, val_ssim)
                            max_psnr = max(max_psnr, val_psnr)
                            _save_checkpoint(step, max_psnr, max_ssim, min_lpips, ssims, psnrs, None, losses, base_net, scheduler)

            # Ensure all processes wait for Rank 0 to finish evaluation and saving
            if opt.use_ddp and local_rank != -1:
                dist.barrier()

    if is_main_process:
        np.save(f'./numpy_files/{model_name}_{opt.steps}_losses.npy', losses)
        if not opt.val_only_psnr:
            np.save(f'./numpy_files/{model_name}_{opt.steps}_ssims.npy', ssims)
        np.save(f'./numpy_files/{model_name}_{opt.steps}_psnrs.npy', psnrs)
        if opt.lpips_eval:
            np.save(f'./numpy_files/{model_name}_{opt.steps}_lpips.npy', lpips_list)
        writer.close()

def _save_checkpoint(step, max_psnr, max_ssim, min_lpips, ssims, psnrs, lpips_list, losses, base_net, scheduler):
    checkpoint = {
        'step': step,
        'max_psnr': max_psnr,
        'max_ssim': max_ssim,
        'min_lpips': min_lpips,
        'ssims': ssims,
        'psnrs': psnrs,
        'lpips_list': lpips_list,
        'losses': losses,
        'model': base_net.state_dict(),
    }
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    torch.save(checkpoint, opt.model_dir)
    log_model_save_csv(step, max_psnr, max_ssim, best_lpips=min_lpips)
    print(f'\n model saved at step :{step}| max_psnr:{max_psnr:.4f}')

def test(net, loader_test, max_psnr, max_ssim, step):
    net.eval()
    ssims = [] if not opt.val_only_psnr else None
    psnrs = []
    lpips_values = [] if (opt.lpips_eval and not opt.val_only_psnr) else None 
    
    def process_single_image(inputs, net, opt):
        b, c, h, w = inputs.shape
        if opt.tile is None or (h <= opt.tile and w <= opt.tile):
            with torch.no_grad():
                pad_h = (8 - h % 8) % 8
                pad_w = (8 - w % 8) % 8
                if pad_h > 0 or pad_w > 0:
                    inputs = torch.nn.functional.pad(inputs, (0, pad_w, 0, pad_h), 'reflect')
                pred = net(inputs)
                if pad_h > 0 or pad_w > 0:
                    pred = pred[..., :h, :w]
                return pred
        else:
            tile = opt.tile
            tile_overlap = opt.tile_overlap if hasattr(opt, 'tile_overlap') else 32
            stride = tile - tile_overlap

            h_idx_list = list(range(0, h - tile, stride)) + [h - tile]
            w_idx_list = list(range(0, w - tile, stride)) + [w - tile]
            
            output = torch.zeros((b, c, h, w), device=inputs.device)
            count_map = torch.zeros((b, c, h, w), device=inputs.device)
            
            with torch.no_grad():
                for h_idx in h_idx_list:
                    for w_idx in w_idx_list:
                        h_start = max(0, h_idx)
                        w_start = max(0, w_idx)
                        h_end = min(h, h_idx + tile)
                        w_end = min(w, w_idx + tile)
                        in_patch = inputs[..., h_start:h_end, w_start:w_end]
                        out_patch = net(in_patch)
                        output[..., h_start:h_end, w_start:w_end] += out_patch
                        count_map[..., h_start:h_end, w_start:w_end] += 1.0
            return output / count_map
    
    validation_progress = tqdm(loader_test, desc="Validating", unit="image", leave=False, disable=None)
    psnr_sum = 0.0
    for batch in validation_progress:
        inputs = batch[0].to(opt.device)
        targets = batch[1].to(opt.device)
        pred = process_single_image(inputs, net, opt)
        
        psnr1 = psnr(pred, targets)
        psnrs.append(psnr1)
        psnr_sum += psnr1
        validation_progress.set_postfix(avg_psnr=f"{psnr_sum / len(psnrs):.4f}", refresh=False)
        if not opt.val_only_psnr:
            ssim1 = ssim(pred, targets).item()
            ssims.append(ssim1)
            if opt.lpips_eval:
                lpips_val = calculate_lpips(pred, targets, net_type=opt.lpips_net, device=opt.device)
                lpips_values.append(lpips_val)
    
    avg_psnr = np.mean(psnrs)
    if opt.val_only_psnr:
        return (0, avg_psnr, 0) if opt.lpips_eval else (0, avg_psnr)
    elif opt.lpips_eval:
        return np.mean(ssims), avg_psnr, np.mean(lpips_values)
    else:
        return np.mean(ssims), avg_psnr

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    loader_train = get_dataloader(opt.trainset, is_train=True, opt=opt, localrank=local_rank)
    loader_test = get_dataloader(opt.testset, is_train=False, opt=opt, localrank=local_rank)
    
    # DDP Dataloader Overrides
    if opt.use_ddp and local_rank != -1:
        
        per_gpu_bs = max(1, opt.bs // world_size) 
        
        per_gpu_workers = max(4, loader_train.num_workers // world_size)
        
        train_dataset = loader_train.dataset
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        
        loader_train = DataLoader(
            train_dataset, 
            batch_size=per_gpu_bs, 
            sampler=train_sampler, 
            num_workers=per_gpu_workers,  
            drop_last=True,
            pin_memory=loader_train.pin_memory,                  
            prefetch_factor=loader_train.prefetch_factor,        
            persistent_workers=loader_train.persistent_workers,  
            worker_init_fn=loader_train.worker_init_fn,          
            generator=loader_train.generator                   
        )
        
        if is_main_process:
            print(f"[*] DDP Enabled: GPUs (world_size) = {world_size}")
            print(f"[*] DDP Enabled: Per-GPU Batch Size = {per_gpu_bs}")
            print(f"[*] DDP Enabled: Per-GPU Num Workers = {per_gpu_workers}")

    net = build_model(opt.net)
    net = net.to(opt.device)
    
    if is_main_process:
        total_params = count_parameters(net)
        print(f"\nTotal model parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    
    if opt.amp:
        scaler = torch.cuda.amp.GradScaler()
        if is_main_process: print('Mixed precision training enabled')
    else:
        scaler = None
        if is_main_process: print('Mixed precision training disabled')
    
    # DDP Model Wrapping
    if opt.use_ddp and local_rank != -1:
        if is_main_process: print(f"Enabling DDP on process rank {local_rank}...")
        net = nn.SyncBatchNorm.convert_sync_batchnorm(net)
        net = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local_rank], output_device=local_rank)
    elif opt.device == 'cuda' and torch.cuda.device_count() > 1:
        if is_main_process: print(f"Detected {torch.cuda.device_count()} GPUs, enabling DataParallel acceleration...")
        net = torch.nn.DataParallel(net)
    elif is_main_process:
        print("Detected single GPU, skipping parallel wrappers...")
        
    criterion = []
    loss_config = {
        'use_l1': True,
        'use_fft': opt.loss_type == 'l1_fft',
        'fft_weight': opt.fft_loss_weight if hasattr(opt, 'fft_loss_weight') else 0.1,
    }
    criterion.append(nn.L1Loss(reduction='none').to(opt.device))
    criterion.append(FFTLoss(loss_weight=1.0, reduction='mean').to(opt.device))
    criterion.append(loss_config)

    model_params = filter(lambda x: x.requires_grad, net.parameters())
    all_params = list(model_params)
    
    if opt.optimizer == 'adam':
        optimizer = optim.Adam(params=all_params, lr=opt.lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=opt.weight_decay)
    elif opt.optimizer == 'adamw':
        optimizer = optim.AdamW(params=all_params, lr=opt.lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=opt.weight_decay)
    
    scheduler = None
    if not opt.no_lr_sche:
        if opt.scheduler_type == 'cosrestart':
            periods = list(map(int, opt.restart_periods.split(',')))
            restart_weights = list(map(float, opt.restart_weights.split(',')))
            scheduler = CosineAnnealingRestartLR(
                optimizer, 
                periods=periods, 
                restart_weights=restart_weights, 
                eta_min=opt.eta_min
            )
            if is_main_process: print(f'Using CosineAnnealingRestartLR scheduler, periods={periods}, restart_weights={restart_weights}, eta_min={opt.eta_min}')
        else:
            if is_main_process: print('Using cosine annealing learning rate scheduler')
    
    optimizer.zero_grad()
    train(net, loader_train, loader_test, optimizer, criterion, scaler, scheduler)
    
    if is_main_process:
        final_frontier_deploy(use_lpips=bool(opt.lpips_eval), top_k=5, frontier_root=opt.frontier_root, model_name=opt.frontier_model_name)
        close_console_logger()