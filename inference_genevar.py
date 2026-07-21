################## 1. Download checkpoints and build models
import os
os.environ["CUDA_VISIBLE_DEVICES"]='0,1'
os.environ['HF_HUB_OFFLINE'] = '1'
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

def create_npz_from_sample_folder(sample_dir, num=50000):
    """
    Builds a single .npz file from a folder of .png samples.
    """
    samples = []
    for i in tqdm(range(num), desc="Building .npz file from samples"):
        sample_pil = Image.open(f"{sample_dir}/{i:06d}.png")
        sample_np = np.asarray(sample_pil).astype(np.uint8)
        samples.append(sample_np)
    samples = np.stack(samples)
    assert samples.shape == (num, samples.shape[1], samples.shape[2], 3)
    npz_path = f"{sample_dir}.npz"
    np.savez(npz_path, arr_0=samples)
    print(f"Saved .npz file to {npz_path} [shape={samples.shape}].")
    return npz_path

def normalize_01_into_pm1(x):  # normalize x from [0, 1] to [-1, 1] by (x*2) - 1
    return x.add(x).add_(-1)


def main(args):
    MODEL_DEPTH = 16    # TODO: =====> please specify MODEL_DEPTH <=====
    assert MODEL_DEPTH in {16, 20, 24, 30}
    
    ckpt = torch.load(args.infer_ckpt, map_location='cpu')
    var_ckpt = ckpt['trainer']['var_wo_ddp']
    vae_ckpt = ckpt['trainer']['vae_local']
    # build models
    
    # zjw added for mean_flow
    diffloss_w = 768 #1024 #1536
    diffloss_d = 6 #12
    cross = True
    block_kwargs = {
        "fused_attn": False,
        "qk_norm": False,
    }
    
    flownet = SimpleTransformerAdaLN(
        in_channels=args.codebook_embed_dim*args.product_quant, ################
        model_channels=diffloss_w,
        out_channels=args.codebook_embed_dim*args.product_quant,  # for vlb loss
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
    var.load_state_dict(var_ckpt, strict=True)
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
    
        # transforms.ToTensor(),
        transforms.ConvertImageDtype(torch.float), # zjw added
        # transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        normalize_01_into_pm1
    ])
    
    path_csv = './WSI_data_encoding/temp.csv'  #config['path_csv']
    eval_df = pd.read_csv(path_csv)
    
    if args.tcga_projects and 'TCGA-ALL' not in args.tcga_projects:
        eval_df = eval_df[eval_df['tcga_project'].isin(args.tcga_projects)]  
    
    total_images = 50000
    cases = eval_df.shape[0]
    # print(cases) #1596
    max_patch_per_wsi = (total_images//cases) + 10 #20 #200
    from read_data_using_moe import Whole_Slide_Bag_FP
    dataset_val = Whole_Slide_Bag_FP(
                                    csv_file=eval_df,
                                    max_patches_total=max_patch_per_wsi,
                                    pretrained=False,
                                    custom_transforms=transform_train,
                                    custom_downsample=1,
                                    target_patch_size=-1,
                                    # quick=True ##########
                                )    
    ld_val = DataLoader(
        dataset=dataset_val, num_workers=0, pin_memory=True,
        collate_fn = functools.partial(custom_collate_fn, dataset=dataset_val), # zjw added
        batch_size=args.bs, sampler=EvalDistributedSampler(dataset_val, num_replicas=dist.get_world_size(), rank=dist.get_rank()),
        shuffle=False, drop_last=False,
    )
    del dataset_val
    
    global_batch_size = args.bs
    total = 0
    ori_images = []
    samples = []
    for step, iter_data in enumerate(tqdm(ld_val, disable=(dist.get_rank() != 0))):
        #label = label.to(args.device, non_blocking=True, dtype=torch.long)
        with torch.inference_mode():
            with torch.autocast('cuda', enabled=True, dtype=torch.float16,
                                cache_enabled=True):  # using bfloat16 can be faster
                # zjw added
                ori_img = iter_data['image']
                
                # exit()
                rna_c = iter_data['rna_data']
                rna_c = rna_c.to(dist.get_device(), non_blocking=True)
                
                B = rna_c.shape[0]
                class_labels = np.random.choice(1000, B).tolist()
                label = torch.tensor(class_labels, device=dist.get_device())
                assert B == label.shape[0]
                #
                cm_steps = 2
                gen_B3HW = var.autoregressive_infer_cfg(flownet, meanflow_sampler, steps=cm_steps, B=label.shape[0], label_B=label, rna=rna_c, cfg=cfg, top_k=top_k, top_p=args.top_p, g_seed=total + dist.get_rank(),
                                                    more_smooth=more_smooth, joint_sample=joint_sample)
                # zjw added
                ori_img = torch.clamp(127.5 * ori_img + 128.0, 0, 255).permute(0, 2, 3, 1).to(dtype=torch.uint8).contiguous() 
                sample = torch.clamp(255 * gen_B3HW, 0, 255).permute(0, 2, 3, 1).to(dtype=torch.uint8).contiguous()
                # zjw added
                ori_img = dist.allgather(ori_img)
                sample = dist.allgather(sample)

            samples.append(sample.to("cpu", dtype=torch.uint8).numpy())
            # zjw added
            ori_images.append(ori_img.to("cpu", dtype=torch.uint8).numpy())
            total += sample.shape[0]

    dist.barrier()
    if dist.get_rank() == 0:
        # zjw added
        ori_images = np.concatenate(ori_images, axis=0)
        print('ori_images', ori_images.shape)
        #exit()
        samples = np.concatenate(samples, axis=0)
        
        if ori_images.shape[0] >= total_images:
            ori_images = ori_images[:total_images,:,:,:]
            samples = samples[:total_images,:,:,:]
        
        if args.save_dir != 'none':
            save_dir = args.save_dir + '_' + args.tcga_projects[0]
            save_path = os.path.join(save_dir, args.infer_ckpt.split('/')[-1].split('.')[0])
            save_path = os.path.join(save_path, 'VAR')
            
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            for i_dx in tqdm(range(ori_images.shape[0])):
                if i_dx < 50: 
                    a = ori_images[i_dx]
                    b = samples[i_dx]
                    re = np.concatenate((a,b), axis=1)
                    s_path = os.path.join(save_path, str(i_dx)+'.jpg')
                    cv2.imwrite(s_path, re)
        if args.eval_fid:
            np.random.shuffle(samples)
            config = tf.ConfigProto(
                    allow_soft_placement=True  # allows DecodeJpeg to run on CPU in Inception graph
            )
            config.gpu_options.allow_growth = True
            evaluator = Evaluator(tf.Session(config=config))
            evaluator.warmup()
            
            ref_acts = evaluator.read_activations(ori_images)
            ref_stats, ref_stats_spatial = evaluator.read_statistics(ori_images, ref_acts)
            sample_acts = evaluator.read_activations(samples)
            sample_stats, sample_stats_spatial = evaluator.read_statistics(samples, sample_acts)
            FID = sample_stats.frechet_distance(ref_stats)
            IS = evaluator.compute_inception_score(sample_acts[0])
            prec, recall = evaluator.compute_prec_recall(ref_acts[0], sample_acts[0])
            
        
            print(f"cfg: {args.cfg} topk: {args.top_k} topp: {args.top_p} FID: {FID} IS: {IS} Precision: {prec} Recall: {recall}")
            
            save_js_file = os.path.join(save_dir, args.tcga_projects[0]+'.json')
            
            data = {
                'cfg': args.cfg,
                'topk': args.top_k,
                'topp': args.top_p,
                'FID': FID,
                'IS': IS,
                'Precision': prec,
                'Recall': recall
            }
            if not os.path.exists(save_js_file):
                with open(save_js_file, "w") as f:
                    json.dump(data, f, indent=4)
            else:
                with open(save_js_file, "r") as f1:
                    old_data = json.load(f1)
                    old_data.update(data)
                with open(save_js_file, "w") as f2:
                    json.dump(old_data, f2, indent=4)
                
            
    dist.barrier()
    print("Done")
        


if __name__ == '__main__':
    args = arg_util.init_dist_and_get_args() # dist initialized
    print(args.cfg, args.top_k, args.top_p)
    main(args)