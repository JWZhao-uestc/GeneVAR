# Modified from:
#   fast-DiT: https://github.com/chuanyangjin/fast-DiT/blob/main/train.py
#   nanoGPT: https://github.com/karpathy/nanoGPT/blob/master/model.py
import torch
import os
os.environ["CUDA_VISIBLE_DEVICES"]='1,3'
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import ImageFolder
from torchvision import transforms
from torchvision.utils import make_grid
from huggingface_hub import upload_folder

import warnings
warnings.filterwarnings('ignore')

from PIL import Image
from tqdm import tqdm
import ruamel.yaml as yaml


import time
import argparse
from glob import glob
from copy import deepcopy
import sys
import math
import numpy as np
import functools
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
sys.path.append(project_root)
from utils.logger import create_logger
from utils.distributed import init_distributed_mode
from utils.ema import update_ema, requires_grad
from dataset.augmentation import random_crop_arr, center_crop_arr
from dataset.build import build_dataset
from tokenizer.tokenizer_image.xqgan_model import VQ_models
from tokenizer.tokenizer_image.vq_loss import VQLoss

from timm.scheduler import create_scheduler_v2 as create_scheduler
from utils_f import custom_collate_fn ###
# from evaluator import Evaluator
# import tensorflow.compat.v1 as tf

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

import warnings
warnings.filterwarnings('ignore')

import wandb
#################################################################################
#                                  Training Loop                                #
#################################################################################

def get_random_ratio(randomness_anneal_start, randomness_anneal_end, end_ratio, cur_step):
    if cur_step < randomness_anneal_start:
        return 1.0
    elif cur_step > randomness_anneal_end:
        return end_ratio
    else:
        return 1.0 - (cur_step - randomness_anneal_start) / (randomness_anneal_end - randomness_anneal_start) * end_ratio

def count_tensor_values(tensor):
    # 将张量展平为一维
    flattened = tensor.flatten()
    # 获取唯一值和出现次数
    unique_values, counts = torch.unique(flattened, return_counts=True)
    # 转换为字典 {值: 次数}
    value_counts = dict(zip(unique_values.tolist(), counts.tolist()))
    return value_counts, unique_values.tolist(), counts.tolist()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default='/mnt/localssd/ImageNet2012/train')
    parser.add_argument("--data-face-path", type=str, default=None, help="face datasets to improve vq model")
    parser.add_argument("--cloud-save-path", type=str, default='output/debug', help='please specify a cloud disk path, if not, local path')
    parser.add_argument("--no-local-save", action='store_true', help='no save checkpoints to local path for limited disk volume')
    parser.add_argument("--vq-model", type=str, choices=list(VQ_models.keys()), default="VQ-16")
    parser.add_argument("--vq-ckpt", type=str, default=None, help="ckpt path for resume training")
    parser.add_argument("--finetune", action='store_true', help="finetune a pre-trained vq model")
    parser.add_argument("--ema", action='store_true', help="whether using ema training")
    parser.add_argument("--codebook-size", type=int, default=16384, help="codebook size for vector quantization")
    parser.add_argument("--codebook-embed-dim", type=int, default=8, help="codebook dimension for vector quantization")
    parser.add_argument("--codebook-l2-norm", action='store_true', default=True, help="l2 norm codebook")
    parser.add_argument("--codebook-weight", type=float, default=1.0, help="codebook loss weight for vector quantization")
    parser.add_argument("--entropy-loss-ratio", type=float, default=0.0, help="entropy loss ratio in codebook loss")
    parser.add_argument("--commit-loss-beta", type=float, default=0.25, help="commit loss beta in codebook loss")
    parser.add_argument("--reconstruction-weight", type=float, default=1.0, help="reconstruction loss weight of image pixel")
    parser.add_argument("--reconstruction-loss", type=str, default='l2', help="reconstruction loss type of image pixel")
    parser.add_argument("--perceptual-weight", type=float, default=1.0, help="perceptual loss weight of LPIPS")
    parser.add_argument("--disc-weight", type=float, default=0.5, help="discriminator loss weight for gan training")
    parser.add_argument("--disc-epoch-start", type=int, default=0, help="iteration to start discriminator training and loss")
    parser.add_argument("--disc-start", type=int, default=0, help="iteration to start discriminator training and loss")  # autoset
    parser.add_argument("--disc-type", type=str, choices=['patchgan', 'stylegan'], default='patchgan', help="discriminator type")
    parser.add_argument("--disc-loss", type=str, choices=['hinge', 'vanilla', 'non-saturating'], default='hinge', help="discriminator loss")
    parser.add_argument("--gen-loss", type=str, choices=['hinge', 'non-saturating'], default='hinge', help="generator loss for gan training")
    parser.add_argument("--compile", action='store_true', default=False)
    parser.add_argument("--dropout-p", type=float, default=0.0, help="dropout_p")
    parser.add_argument("--results-dir", type=str, default="results_tokenizer_image")
    parser.add_argument("--dataset", type=str, default='imagenet')
    parser.add_argument("--image-size", type=int, choices=[256, 512], default=256)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--disc_lr", type=float, default=1e-4)
    parser.add_argument("--max_grad_norm", type=float, default=0.0)
    parser.add_argument("--lr_scheduler", type=str, default='none')
    parser.add_argument("--weight-decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--disc-weight-decay", type=float, default=0.0, help="Weight decay to use.")
    parser.add_argument("--beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--beta2", type=float, default=0.95, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--max-grad-norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--global-batch-size", type=int, default=128)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--vis-every", type=int, default=5000)
    parser.add_argument("--ckpt-every", type=int, default=10000)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--mixed-precision", type=str, default='bf16', choices=["none", "fp16", "bf16"])
    parser.add_argument("--save_best",action='store_true', default=False)
    parser.add_argument("--val_data_path", type=str, default="/mnt/localssd/ImageNet2012/val")
    parser.add_argument("--sample_folder_dir", type=str, default='samples')
    parser.add_argument("--reconstruction_folder_dir", type=str, default='reconstruction')
    parser.add_argument("--v-patch-nums", type=int, default=[1, 2, 3, 4, 5, 6, 8, 10, 13, 16], nargs='+',
                        help="number of patch numbers of each scale")
    parser.add_argument("--enc_type", type=str, default="cnn")
    parser.add_argument("--dec_type", type=str, default="cnn")
    parser.add_argument("--semantic_guide", type=str, default="none")
    parser.add_argument("--detail_guide", type=str, default="none")
    parser.add_argument("--num_latent_tokens", type=int, default=256)
    parser.add_argument("--encoder_model", type=str, default='vit_small_patch14_dinov2.lvd142m',
                        help='encoder model name')
    parser.add_argument("--decoder_model", type=str, default='vit_small_patch14_dinov2.lvd142m',
                        help='encoder model name')
    parser.add_argument("--disc_adaptive_weight", type=bool, default=False)
    parser.add_argument("--abs_pos_embed", type=bool, default=False)
    parser.add_argument("--product_quant", type=int, default=1)
    parser.add_argument("--share_quant_resi", type=int, default=4)
    parser.add_argument("--codebook_drop", type=float, default=0.0)
    parser.add_argument("--half_sem", type=bool, default=False)
    parser.add_argument("--start_drop", type=int, default=1)
    parser.add_argument("--lecam_loss_weight", type=float, default=None)
    parser.add_argument("--sem_loss_weight", type=float, default=0.1)
    parser.add_argument("--detail_loss_weight", type=float, default=0.1)
    parser.add_argument("--enc_tuning_method", type=str, default='full')
    parser.add_argument("--dec_tuning_method", type=str, default='full')
    parser.add_argument("--clip_norm", type=bool, default=False)
    parser.add_argument("--sem_loss_scale", type=float, default=1.0)
    parser.add_argument("--detail_loss_scale", type=float, default=1.0)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--norm_type", type=str, default='bn')
    parser.add_argument("--aug_prob", type=float, default=1.0)
    parser.add_argument("--aug_fade_steps", type=int, default=0)
    parser.add_argument("--disc_reinit", type=int, default=0)
    parser.add_argument("--debug_disc", type=bool, default=False)
    parser.add_argument("--guide_type_1", type=str, default='class', choices=["patch", "class"])
    parser.add_argument("--guide_type_2", type=str, default='class', choices=["patch", "class"])
    parser.add_argument("--lfq", action='store_true', default=False, help="if use LFQ")

    parser.add_argument("--end-ratio", type=float, default=0.5)
    parser.add_argument("--anneal-start", type=int, default=200)
    parser.add_argument("--anneal-end", type=int, default=200)
    
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--beta", type=float, default=0.0)
    parser.add_argument("--delta", type=int, default=100)
    parser.add_argument("--tcga_projects", type=str)
    

    args = parser.parse_args()
    if args.config is not None:
        with open(args.config, 'r', encoding='utf-8') as f:
            file_yaml = yaml.YAML()
            config_args = file_yaml.load(f)
            parser.set_defaults(**config_args)

        # re-parse command-line args to overwrite with any command-line inputs
    args = parser.parse_args()
    return args

def main(args):
    """
    Trains a new model.
    """
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # Setup DDP:
    #print(os.environ)
    init_distributed_mode(args)
    print('dist.get_world_size()', dist.get_world_size())
    assert args.global_batch_size % dist.get_world_size() == 0, f"Batch size must be divisible by world size."
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)

    # Setup an experiment folder:
    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_string_name = args.vq_model.replace("/", "-")
        experiment_dir = f"{args.results_dir}/{experiment_index:03d}-{model_string_name}"  # Create an experiment folder
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")

        cloud_results_dir = f"{args.cloud_save_path}"
        cloud_checkpoint_dir = f"{cloud_results_dir}"
        os.makedirs(cloud_checkpoint_dir, exist_ok=True)
        logger.info(f"Experiment directory created in cloud at {cloud_checkpoint_dir}")

        experiment_config = vars(args)
        with open(os.path.join(cloud_checkpoint_dir, 'config.yaml'), 'w', encoding='utf-8') as f:
            # Use the round_trip_dump method to preserve the order and style
            file_yaml = yaml.YAML()
            file_yaml.dump(experiment_config, f)
    
    else:
        logger = create_logger(None)

    # training args
    logger.info(f"{args}")

    # training env
    logger.info(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")

    # create and load model
    vq_model = VQ_models[args.vq_model](
        codebook_size=args.codebook_size,
        codebook_embed_dim=args.codebook_embed_dim,
        commit_loss_beta=args.commit_loss_beta,
        entropy_loss_ratio=args.entropy_loss_ratio,
        dropout_p=args.dropout_p,
        v_patch_nums=args.v_patch_nums,
        enc_type=args.enc_type,
        encoder_model=args.encoder_model,
        dec_type=args.dec_type,
        decoder_model=args.decoder_model,
        semantic_guide=args.semantic_guide,
        detail_guide=args.detail_guide,
        num_latent_tokens=args.num_latent_tokens,
        abs_pos_embed=args.abs_pos_embed,
        share_quant_resi=args.share_quant_resi,
        product_quant=args.product_quant,
        codebook_drop=args.codebook_drop,
        half_sem=args.half_sem,
        start_drop=args.start_drop,
        sem_loss_weight=args.sem_loss_weight,
        detail_loss_weight=args.detail_loss_weight,
        clip_norm=args.clip_norm,
        sem_loss_scale=args.sem_loss_scale,
        detail_loss_scale=args.detail_loss_scale,
        guide_type_1=args.guide_type_1,
        guide_type_2=args.guide_type_2,
        lfq=args.lfq
    )
    logger.info(f"VQ Model Parameters: {sum(p.numel() for p in vq_model.parameters()):,}")
    # if args.ema:
    #     ema = deepcopy(vq_model).to(device)  # Create an EMA of the model for use after training
    #     requires_grad(ema, False)
    #     logger.info(f"VQ Model EMA Parameters: {sum(p.numel() for p in ema.parameters()):,}")
    vq_model = vq_model.to(device)
    print('#######')

    vq_model.eval()  # important! This disables randomized embedding dropout
    
    pretrain = './output/exp-msvr10p2-4096/best_ckpt.pt' #'../pretrains/IMed361M.pt'
    checkpoint = torch.load(pretrain, map_location="cpu")
    vq_model.load_state_dict(checkpoint["model"], strict=True)
    ####
    transform = transforms.Compose([
        transforms.ConvertImageDtype(torch.float), # zjw added
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
    ])
    import pandas as pd
    path_csv = '../../WSI_data_encoding/output_add_2.csv'  #config['path_csv']
    train_df = pd.read_csv(path_csv)
    
    tcga_projects = [args.tcga_projects]#['TCGA-KIRP']
    
    # if tcga_projects:
    #     train_df = train_df[train_df['tcga_project'].isin(tcga_projects)] 
    
    max_patch_per_wsi = 10
    
    #from read_data_using_moe import Whole_Slide_Bag_FP
    from preprocess_read_npy_with_multi_workers_inven import Whole_Slide_Bag_FP
    
    dataset = Whole_Slide_Bag_FP(
                                csv_file=train_df,
                                max_patches_total=max_patch_per_wsi,
                                pretrained=False,
                                custom_transforms=transform,
                                custom_downsample=1,
                                target_patch_size=-1,
                                quick=True ##########
                                )
    sampler = DistributedSampler(
        dataset,
        num_replicas=dist.get_world_size(),
        rank=rank,
        shuffle=True,
        seed=args.global_seed
    )
    collate_fn = functools.partial(custom_collate_fn, dataset=dataset)
    loader = DataLoader(
                    dataset, 
                    batch_size = int(args.global_batch_size // dist.get_world_size()),
                    shuffle=False, 
                    sampler=sampler, 
                    collate_fn=collate_fn,
                    num_workers=args.num_workers,
                    pin_memory=True,
                    drop_last=True
                )
    logger.info(f"Dataset contains {len(dataset):,} images ({args.data_path})")
    
    import cv2
    #from glob import glob
    import random
    from tqdm import tqdm
    save_dir = './gen_tokens'+'/'+tcga_projects[0]
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    frequency_counts_1 = np.zeros((4096))
    frequency_counts_2 = np.zeros((4096))
    
    #for idx in tqdm(sampled_index):
    for ite_idx, x in enumerate(loader):      
        img = x['image']
        img_co_anom = x['image_co_anom']
        y = x['labels']
        
        imgs = img.to(device, non_blocking=True)
        imgs_co_anom = img_co_anom.to(device, non_blocking=True)
        
        with torch.no_grad():
            
            tmp = imgs #imgs_co_anom
            # region
            sample = vq_model.img_to_reconstructed_img(tmp)[0] ####
            recons_imgs = torch.clamp(127.5 * sample + 128.0, 0, 255).to(torch.uint8).contiguous() 
            real_imgs = torch.clamp(127.5 * tmp[0] + 128.0, 0, 255).to(torch.uint8).contiguous()
            
            recons_imgs = recons_imgs.permute(1,2,0).cpu().detach().numpy()
            real_imgs = real_imgs.permute(1,2,0).cpu().detach().numpy()
       
            image_all = np.concatenate((real_imgs, recons_imgs), axis=1)
            cv2.imwrite('a_co_anom.png', image_all)
            exit()
            # endregion
            
            # gt_idx_Bl_list = vq_model.img_to_idxBl(imgs)
            # # print('gt_idx_Bl_list[0]', len(gt_idx_Bl_list), len(gt_idx_Bl_list[1]), gt_idx_Bl_list[0][-1].shape)
            # gt_BL_list = [torch.cat(gt_idx_Bl, dim=1) for gt_idx_Bl in gt_idx_Bl_list]
            # #print('gt_BL_list', len(gt_BL_list), gt_BL_list[0].shape) #2, [b, 286]
            
            # gt_BL_list_0 = torch.cat(dist.nn.all_gather(gt_BL_list[0]), 0)
            # gt_BL_list_1 = torch.cat(dist.nn.all_gather(gt_BL_list[1]), 0)
            
            # re_1, idx_value, counts = count_tensor_values(gt_BL_list_0)
            # frequency_counts_1[idx_value] += np.array(counts)
            
            # re_2, idx_value_2, counts_2 = count_tensor_values(gt_BL_list_1)
            # frequency_counts_2[idx_value_2] += np.array(counts_2)
            
            # if ite_idx >= 2:
            #     break
            
    dist.barrier()
    save_text_1 = save_dir+'/1.txt'
    save_text_2 = save_dir+'/2.txt'
    
    np.savetxt(save_text_1,frequency_counts_1,fmt="%d")
    np.savetxt(save_text_2,frequency_counts_2,fmt="%d")
    
    array = np.loadtxt(save_text_1)
    array_2 = np.loadtxt(save_text_2)
    
    print(frequency_counts_1, array)
    print(frequency_counts_2, array_2)
    
    logger.info("Done!")
    dist.destroy_process_group()



if __name__ == "__main__":
    args = parse_args()
    main(args)
