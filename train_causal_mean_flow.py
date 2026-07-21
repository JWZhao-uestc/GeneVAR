import argparse
import copy
from copy import deepcopy
import logging
import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ['HF_HUB_OFFLINE'] = '1'
from pathlib import Path
from collections import OrderedDict
import json
from utils import arg_util, misc
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from tqdm.auto import tqdm
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
import warnings
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
import time
import dist

import cv2
from mean_flow.flowmatching.sit import SimpleTransformerAdaLN
from mean_flow.loss_inven import SILoss

import torch._dynamo
torch._dynamo.config.suppress_errors = True

import math

import sys
sys.path.append('./tokenizer/tokenizer_image_finetune')

logger = get_logger(__name__)


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        name = name.replace("module.", "")
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
    )
    logger = logging.getLogger(__name__)
    return logger

def normalize_01_into_pm1(x):  # normalize x from [0, 1] to [-1, 1] by (x*2) - 1
    return x.add(x).add_(-1)

def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag

#################################################################################
#                                  Training Loop                                #
#################################################################################

def build_everything(args: arg_util.Args, accelerator):

    print(f'[build PT data] ...\n')

    from torchvision import transforms
    import pandas as pd
    import functools 
    from utils_f import custom_collate_fn
    transform_train = transforms.Compose([
        transforms.ConvertImageDtype(torch.float), # zjw added
        normalize_01_into_pm1
    ])
    
    path_csv = './WSI_data_encoding/temp.csv'  #config['path_csv']
    train_df = pd.read_csv(path_csv)
    
    max_patch_per_wsi = 200

    from preprocess_read_npy_with_inven import Whole_Slide_Bag_FP
    
    dataset_train = Whole_Slide_Bag_FP(
                                csv_file=train_df,
                                max_patches_total=max_patch_per_wsi,
                                pretrained=False,
                                custom_transforms=transform_train,
                                custom_downsample=1,
                                target_patch_size=-1,
                                quick=True, ##########
                            )
        
    local_batch_size = int(args.glb_batch_size // accelerator.num_processes)
    ld_train = DataLoader(
        dataset_train,
        batch_size=local_batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn = functools.partial(custom_collate_fn, dataset=dataset_train), # zjw added
        drop_last=True
    )
    steps_per_epoch = len(ld_train) // accelerator.gradient_accumulation_steps
    max_train_steps = args.epochs * steps_per_epoch // accelerator.num_processes
    
    eval_df = pd.read_csv(path_csv)
    dataset_val = Whole_Slide_Bag_FP(
                            csv_file=eval_df,
                            max_patches_total=max_patch_per_wsi,
                            pretrained=False,
                            custom_transforms=transform_train,
                            custom_downsample=1,
                            target_patch_size=-1,
                            quick=True, ##########
                            )   
    ld_val = DataLoader(
        dataset_val,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn = functools.partial(custom_collate_fn, dataset=dataset_val), # zjw added
        drop_last=False
    )
    
    types = str((len(dataset_train), len(dataset_val)))
    del dataset_train, dataset_val
    
    print(f'[dataloader multi processing] ...', end='', flush=True)
    stt = time.time()
    iters_train = len(ld_train)
    
    print(f'     [dataloader multi processing](*) finished! ({time.time()-stt:.2f}s)', flush=True, clean=True)
    print(f'[dataloader] gbs={args.glb_batch_size}, lbs={args.batch_size}, iters_train={iters_train}, types(tr, va)={types}')
    num_classes = 1000
    
    # build models
    warnings.filterwarnings('ignore', category=UserWarning)
    from torch.nn.parallel import DistributedDataParallel as DDP
    from models import VAR, VQVAE, build_vae_genevar
    from trainer import VARTrainer
    from utils.amp_sc import AmpOptimizer
    from utils.lr_control import filter_params, filter_params_only_diffuser
    # exit() var_local
    vae_local,_ = build_vae_genevar(
        V=args.codebook_size, Cvae=args.codebook_embed_dim, ch=160, share_quant_resi=4,        # hard-coded VQVAE hyperparameters
        device=accelerator.device, patch_nums=args.patch_nums,
        num_classes=num_classes, depth=args.depth, shared_aln=args.saln, attn_l2_norm=args.anorm,
        flash_if_available=args.fuse, fused_if_available=args.fuse,
        init_adaln=args.aln, init_adaln_gamma=args.alng, init_head=args.hd, init_std=args.ini, args=args,
    )
    
    vae_ckpt = args.vae_ckpt # '/sensei-fs/users/xiangl/output/exp45/2024-09-15-15-33-50/000-VQ-16/checkpoints/best_ckpt.pt'
    
    dist.barrier()
    checkpoint = torch.load(vae_ckpt, map_location="cpu")
    if "ema" in checkpoint:  # ema
        model_weight = checkpoint["ema"]
    elif "model" in checkpoint:  # ddp
        model_weight = checkpoint["model"]
    elif "state_dict" in checkpoint:
        model_weight = checkpoint["state_dict"]
    else:
        raise Exception("please check model weight")
    del checkpoint
    
    new_model = {}
    for k,v in model_weight.items():
        k_new = k.replace('quantize', 'quantizes')
        new_model[k_new] = v
    vae_local.load_state_dict(new_model, strict=True)
    
    #vae_local.load_state_dict(model_weight, strict=True)
    vae_local: VQVAE = args.compile_model(vae_local, args.vfast)
    
    # # mean flow zjw added
    diffloss_w = 768 #1024 #1536
    diffloss_d = 6 #12
    cross = True
    block_kwargs = {
        "fused_attn": False,
        "qk_norm": False,
    }
    flownet = SimpleTransformerAdaLN(
        in_channels=args.codebook_embed_dim, ################
        model_channels=diffloss_w,
        out_channels=args.codebook_embed_dim,  # for vlb loss
        z_channels=diffloss_w, 
        num_res_blocks=diffloss_d,
        rna_channels=200,
        cross=cross,
        block_kwargs=block_kwargs
    )
    
    loss_fn = SILoss(
                    path_type="linear",
                    weighting="adaptive", #"uniform",
                    # New parameters
                    time_sampler="logit_normal",  # Time sampling strategy: "uniform" or "logit_normal"
                    time_mu=-2.0, #-0.4,                 # Mean parameter for logit_normal distribution
                    time_sigma= 2.0, #1.0,               # Std parameter for logit_normal distribution
                    ratio_r_not_equal_t=0.75,     # Ratio of samples where r≠t
                    adaptive_p=0.75, #1.0,               # Power param for adaptive weighting
                    label_dropout_prob=0.1,       # Drop out label
                    # CFG related params
                    cfg_omega=1.0,                # CFG omega param, default 1.0 means no CFG
                    cfg_kappa=0.0,                # CFG kappa param for mixing class-cond and uncond u
                    cfg_min_t=0.0,                # Minium CFG trigger time 
                    cfg_max_t=0.8,                # Maximum CFG trigger time
                    # Bootstrap params
                    bootstrap_ratio=0.25,   
                    device = accelerator.device
                ) #.to(dist.get_device())

    return vae_local, flownet, loss_fn, ld_train, ld_val, max_train_steps



def main(args):    
    # Set accelerator
    logging_dir = Path(args.save_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.save_dir, logging_dir=logging_dir
        )

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        project_config=accelerator_project_config,
    )

    if accelerator.is_main_process:
        os.makedirs(args.save_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        save_dir = args.save_dir
        os.makedirs(save_dir, exist_ok=True)
        args_dict = vars(args)
        # Save to a JSON file
        # json_dir = os.path.join(save_dir, "args.json")
        # with open(json_dir, 'w') as f:
        #     json.dump(args_dict, f, indent=4)
        checkpoint_dir = f"{save_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(save_dir)
        logger.info(f"Experiment directory created at {save_dir}")
        
        # Log all args for reference
        logger.info("Training arguments:")
        
            
    device = accelerator.device
    if torch.backends.mps.is_available():
        accelerator.native_amp = False    
    if args.seed is not None:
        set_seed(args.seed + accelerator.process_index)
    
    # Create model:
    vae_local, model, loss_fn, ld_train, ld_val, max_train_steps = build_everything(args, accelerator)
    vae_local.to(device)
    vae_local.eval()
    
    model = model.to(device)
    ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
    requires_grad(ema, False)

    args.max_train_steps = max_train_steps
    
    if accelerator.is_main_process:
        logger.info(f"Model Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup optimizer
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )    
    
    # Prepare models for training:
    update_ema(ema, model, decay=0)  # Ensure EMA is initialized with synced weights
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode
    
    # resume:
    global_step = 0
    if args.resume_step > 0:
        
        resume_path = args.val_flow_ckpt
        print(resume_path)
        ckpt = torch.load(
            resume_path,
            map_location='cpu',
            )
        
        model.load_state_dict(ckpt['model'])
        ema.load_state_dict(ckpt['ema'])
        optimizer.load_state_dict(ckpt['opt'])
        global_step = ckpt['steps']

    model, optimizer, ld_train = accelerator.prepare(
        model, optimizer, ld_train
    )
        
    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )
    
    for epoch in range(args.epochs):
        model.train()
        for iter_data in ld_train:
           
            img = iter_data['image']
            inp_B3HW = img.to(device, non_blocking=True)
            # color anomaly image
            img_co_anom = iter_data['image_co_anom']
            inp_B3HW_co_anom = img_co_anom.to(device, non_blocking=True)
            
            img_con = iter_data['image_con']
            inp_B3HW_con = img_con.to(device, non_blocking=True)
            
            img_sharp = iter_data['image_sharp']
            inp_B3HW_sharp = img_sharp.to(device, non_blocking=True)
            
            with torch.no_grad():
                gt_idx_Bl_list = vae_local.img_to_idxBl(inp_B3HW)
                x_BLCv_wo_first_l, x_BLCv_with_first_l_list = vae_local.idxBl_to_var_input_for_un(gt_idx_Bl_list)
            
                gt_idx_Bl_list_co_anom = vae_local.img_to_idxBl(inp_B3HW_co_anom)
                _, x_BLCv_with_first_l_list_co_anom  = vae_local.idxBl_to_var_input_for_un(gt_idx_Bl_list_co_anom)
            
                gt_idx_Bl_list_con = vae_local.img_to_idxBl(inp_B3HW_con)
                _, x_BLCv_with_first_l_list_con = vae_local.idxBl_to_var_input_for_un(gt_idx_Bl_list_con)
            
                gt_idx_Bl_list_sharp = vae_local.img_to_idxBl(inp_B3HW_sharp)
                _, x_BLCv_with_first_l_list_sharp = vae_local.idxBl_to_var_input_for_un(gt_idx_Bl_list_sharp)
            
            
            
            rna = iter_data['rna_data'].unsqueeze(1)
            rna = rna.to(device, non_blocking=True)
            # Forward
            
            loss_mean = 0
            loss_v_mean = 0
            loss_inven_mean = 0
            steps = 2
            re_list = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16]
            low_start = sum([re**2 for re in re_list[:len(re_list)-steps]])-1
            high_start = low_start+1
            
            torch.autograd.set_detect_anomaly(True)
            
            with accelerator.accumulate(model):
                for i in range(steps):
                    x = x_BLCv_with_first_l_list[:,high_start:high_start+re_list[len(re_list)-steps+i]**2,:]
                    x_low = x_BLCv_wo_first_l[:,low_start:low_start+re_list[len(re_list)-steps+i]**2,:]
                    
                    x_co_anom = x_BLCv_with_first_l_list_co_anom[:,high_start:high_start+re_list[len(re_list)-steps+i]**2,:]
                    x_con = x_BLCv_with_first_l_list_con[:,high_start:high_start+re_list[len(re_list)-steps+i]**2,:]
                    x_sharp = x_BLCv_with_first_l_list_sharp[:,high_start:high_start+re_list[len(re_list)-steps+i]**2,:]
                    
                    ratio = re_list[-(steps-i)]**2/re_list[-1]**2 #####
                    low_start = low_start+re_list[len(re_list)-steps+i]**2
                    high_start = high_start+re_list[len(re_list)-steps+i]**2
                    
                    loss, loss_v, loss_inven = loss_fn(model, ema, x, x_low, x_co_anom, x_con, x_sharp, rna)
                    loss_mean = loss_mean + ratio*loss.mean()
                    loss_v_mean = loss_v_mean + ratio*loss_v.mean()
                    loss_inven_mean = loss_inven_mean + ratio*loss_inven.mean()
                    
                ## optimization
                accelerator.backward(loss_mean)
                if accelerator.sync_gradients:
                    params_to_clip = model.parameters()
                    grad_norm = accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if accelerator.sync_gradients:
                    update_ema(ema, model)
            
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1        
            checkpointing_steps = max_train_steps // args.save_total        
            if global_step % checkpointing_steps == 0 and global_step > 0 or global_step >= args.max_train_steps:
                if accelerator.is_main_process:
                    checkpoint = {
                        "model": model.module.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": optimizer.state_dict(),
                        "args": args,
                        "steps": global_step,
                    }
                    checkpoint_path = f"{checkpoint_dir}/{global_step:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")

            logs = {
                "loss": accelerator.gather(loss_mean).mean().detach().item(), 
                "loss_v": accelerator.gather(loss_v_mean).mean().detach().item(),
                "loss_inven": accelerator.gather(loss_inven_mean).mean().detach().item(),
                "grad_norm": accelerator.gather(grad_norm).mean().detach().item()
            }
            progress_bar.set_postfix(**logs)
            
            # Log to file periodically
            if accelerator.is_main_process and global_step % 100 == 0:
                #logger.info(f"Step {global_step}: loss = {logs['loss']:.4f}, grad_norm = {logs['grad_norm']:.4f}")
                logger.info(f"Step {global_step}: loss_v = {logs['loss_v']:.4f}, loss_inven = {logs['loss_inven']:.4f}, \
                                                  loss = {logs['loss']:.4f}, grad_norm = {logs['grad_norm']:.4f}")
                

            if global_step >= args.max_train_steps:
                break
        
        # Log epoch completion
        if accelerator.is_main_process:
            logger.info(f"Completed epoch {epoch+1}/{args.epochs}")
            
        if global_step >= args.max_train_steps:
            break
    
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        logger.info("Training completed!")
    accelerator.end_training()
    

if __name__ == "__main__":
    args: arg_util.Args = arg_util.init_dist_and_get_args()

    main(args)