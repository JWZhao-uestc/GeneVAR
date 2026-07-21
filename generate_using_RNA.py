################## 1. Download checkpoints and build models
import os
os.environ["CUDA_VISIBLE_DEVICES"]='0,1'

os.environ["HF_HOME"] = "/home/user/.cache/huggingface"
os.environ["HF_HUB_OFFLINE"] = "1"
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
import os.path as osp
import torch, torchvision
import dist
import random
import numpy as np
import PIL.Image as PImage, PIL.ImageDraw as PImageDraw
from utils import arg_util, misc
setattr(torch.nn.Linear, 'reset_parameters', lambda self: None)     # disable default parameter init for faster speed
setattr(torch.nn.LayerNorm, 'reset_parameters', lambda self: None)  # disable default parameter init for faster speed
from models import build_vae_genevar
from utils.data import build_dataset
from torch.utils.data import DataLoader
from utils.data_sampler import EvalDistributedSampler
from PIL import Image
from tqdm import tqdm
import wandb
from evaluator import Evaluator
from mean_flow.flowmatching.sit import SimpleTransformerAdaLN
from mean_flow.meanflow_sampler import meanflow_sampler
import tensorflow.compat.v1 as tf
import json
import sys
import cv2
sys.path.append('./tokenizer/tokenizer_image_finetune')

def normalize_01_into_pm1(x):  # normalize x from [0, 1] to [-1, 1] by (x*2) - 1
    return x.add(x).add_(-1)


def main(args):
    MODEL_DEPTH = 16    # TODO: =====> please specify MODEL_DEPTH <=====
    assert MODEL_DEPTH in {16, 20, 24, 30}
    # if dist.get_rank() == 0:
    #     wandb_tracker = wandb.init(project='VAR_vis', name='debug')
    # /sensei-fs/users/xiangl/exp59-rere_var_d16_200epc/ar-ckpt-best.pth'
    ckpt = torch.load(args.infer_ckpt, map_location='cpu')
    var_ckpt = ckpt['trainer']['var_wo_ddp']
    vae_ckpt = ckpt['trainer']['vae_local']
    
    diffloss_w = 768
    diffloss_d = 6
    cross = True
    block_kwargs = {
        "fused_attn": False,
        "qk_norm": False,
    }
    
    flownet = SimpleTransformerAdaLN(
        in_channels=args.codebook_embed_dim*args.product_quant,
        model_channels=diffloss_w,
        out_channels=args.codebook_embed_dim*args.product_quant,
        z_channels=diffloss_w,
        num_res_blocks=diffloss_d,
        rna_channels=200,
        cross=cross,
        block_kwargs=block_kwargs
    ).to(dist.get_device())
    flow_weight = torch.load(args.val_flow_ckpt, map_location="cpu")['model']
    print("#######Mean_flow_path", args.val_flow_ckpt)
    flownet.load_state_dict(flow_weight, strict=True)
    flownet.eval()
    
    vae, var = build_vae_genevar(
        V=4096, Cvae=32, ch=160, share_quant_resi=4,  # hard-coded VQVAE hyperparameters
        device=args.device, patch_nums=args.patch_nums,
        num_classes=1000, depth=args.depth, shared_aln=args.saln, attn_l2_norm=args.anorm,
        flash_if_available=args.fuse, fused_if_available=args.fuse,
        init_adaln=args.aln, init_adaln_gamma=args.alng, init_head=args.hd, init_std=args.ini, args=args,
    )
    #
    # # load checkpoints
    vae.load_state_dict(vae_ckpt, strict=True)
    var.load_state_dict(var_ckpt, strict=False)
    vae.eval(), var.eval()
    for p in vae.parameters(): p.requires_grad_(False)
    for p in var.parameters(): p.requires_grad_(False)
    print(f'prepare finished.')

    # set args
    seed = 0  # @param {type:"number"}
    torch.manual_seed(seed)
    cfg = args.cfg  # @param {type:"slider", min:1, max:10, step:0.1}
    top_k = args.top_k
    more_smooth = False  # True for more smooth output
    joint_sample = args.joint_sample
    # seed
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # run faster
    tf32 = True
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.set_float32_matmul_precision('high' if tf32 else 'highest')

    # sample
    print(f'[build PT data] ...\n')
    
    from torchvision import transforms
    import pandas as pd
    import functools 
    from utils_f import custom_collate_fn
    transform_train = transforms.Compose([
        transforms.ConvertImageDtype(torch.float), # zjw added
        normalize_01_into_pm1
    ])
    
    path_csv = './WSI_data_encoding/temp.csv' #tcga_bulk_experiment.csv'  #config['path_csv']
    
    train_df = pd.read_csv(path_csv)
    
    if args.tcga_projects and 'TCGA-ALL' not in args.tcga_projects:
        train_df = train_df[train_df['tcga_project'].isin(args.tcga_projects)] 
    
    cases = train_df.shape[0]
    print('total cases', cases)
    max_patch_per_wsi = 200 
    
    from read_data_using_moe import RNADataset
    dataset_val = RNADataset(
                                csv_path=train_df,      
                                sample_per_rna=max_patch_per_wsi,
                                #quick=True
                            )    
    ld_val = DataLoader(
        dataset=dataset_val, num_workers=0, pin_memory=True,
        batch_size=args.bs, sampler=EvalDistributedSampler(dataset_val, num_replicas=dist.get_world_size(), rank=dist.get_rank()),
        shuffle=False, drop_last=False,
    )
    del dataset_val
    
    global_batch_size = args.bs
    total = 0
    ori_images = []
    samples = []
    wsi_names = []
    sum_tims = 0
    for step, iter_data in enumerate(tqdm(ld_val, disable=(dist.get_rank() != 0))):
        
        with torch.inference_mode():
            with torch.autocast('cuda', enabled=True, dtype=torch.float16,
                                cache_enabled=True):  # using bfloat16 can be faster
                
                rna_c = iter_data['rna_data']
                wsi_name = iter_data['wsi_name']
                
                rna_c = rna_c.to(dist.get_device(), non_blocking=True)
                
                B = rna_c.shape[0]
                class_labels = np.random.choice(1000, B).tolist()
                label = torch.tensor(class_labels, device=dist.get_device())
                assert B == label.shape[0]
               
                cm_steps = 2
                gen_B3HW = var.autoregressive_infer_cfg(flownet, meanflow_sampler, steps=cm_steps, B=label.shape[0], label_B=label, rna=rna_c, cfg=cfg, top_k=top_k, top_p=args.top_p, g_seed=total + dist.get_rank(),
                                        more_smooth=more_smooth, joint_sample=joint_sample)
            
                # zjw added
                sample = torch.clamp(255 * gen_B3HW, 0, 255).permute(0, 2, 3, 1).to(dtype=torch.uint8).contiguous()
                # zjw added
                sample = dist.allgather(sample)
                # wsi_name = dist.allgather(wsi_name)

            samples.append(sample.to("cpu", dtype=torch.uint8).numpy())
            wsi_names.append(wsi_name)
            total += sample.shape[0]
        
    dist.barrier()
    if dist.get_rank() == 0:
        # zjw added
        samples = np.concatenate(samples, axis=0)
        wsi_names = np.concatenate(wsi_names, axis=0)
        print(samples.shape)
        print(wsi_names.shape)
        assert samples.shape[0] == wsi_names.shape[0]
        #exit()
        if args.save_dir != 'none':
            save_dir = args.save_dir + '_' + args.tcga_projects[0]
            save_path = os.path.join(save_dir, args.infer_ckpt.split('/')[-1].split('.')[0])
            
            if 'bulk' in path_csv or 'haematopoietic' in path_csv:
                    type_g = path_csv.split('/')[-1].split('.')[0]
                    save_path = os.path.join(save_path, type_g)
            
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            total = 0
            for i_dx in tqdm(range(samples.shape[0])):
                if i_dx % max_patch_per_wsi == 0:
                    # wsi_folder = os.path.join(save_path, wsi_names[i_dx].split('.')[0])
                    # os.makedirs(wsi_folder, exist_ok=True)
                    # print(wsi_folder)
                    if 'bulk' in path_csv or 'haematopoietic' in path_csv:
                        wsi_folder = os.path.join(save_path, str(i_dx // max_patch_per_wsi))
                        os.makedirs(wsi_folder, exist_ok=True)
                        #print(wsi_folder)
                    else:
                        wsi_folder = os.path.join(save_path, wsi_names[i_dx].split('.')[0])
                        os.makedirs(wsi_folder, exist_ok=True)
                    total+=1
                    
                b = samples[i_dx]
                s_path = os.path.join(wsi_folder, str(i_dx % max_patch_per_wsi)+'.jpg')
                cv2.imwrite(s_path, b)
            print("processed %d rna" % total)
        
if __name__ == '__main__':
    args = arg_util.init_dist_and_get_args()
    print(args.cfg, args.top_k, args.top_p)
    main(args)