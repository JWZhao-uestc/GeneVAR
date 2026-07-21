# GeneVAR

GeneVAR: RNA-conditioned Autoregressive Visual Generation for Whole Slide Image Synthesis.

GeneVAR is a generative model that synthesizes histopathology Whole Slide Image (WSI) patches conditioned on bulk RNA expression profiles from TCGA. It combines a multi-scale autoregressive transformer (VAR) with a Causal MeanFlow module to progressively generate high-resolution pathology images from RNA sequences.

## Pipeline

The overall pipeline consists of 4 steps:

### Step 1: Data Preparation

1. Please download whole-slide images (WSIs) from [TCGA](https://www.cancer.gov/ccg/research/genome-sequencing/tcga), and follow the preprocessing scripts provided by [CLAM](https://github.com/mahmoodlab/CLAM) to perform tissue segmentation and extract WSI patches.

2. Navigate to the tokenizer directory and convert extracted patches into `.npy` files:

```bash
cd tokenizer/tokenizer_image_finetune

python preprocess_extract_patches_to_npy.py

python preprocess_aggregate_npys_to_npz.py
```

3. Please download the RNA embeddings from [RNA-CDM](https://www.nature.com/articles/s41551-024-01193-8) .

### Step 2: Inference

Use the trained GeneVAR + Causal MeanFlow to generate WSI image patches from RNA expression profiles. Two inference scripts are provided:

- **`generate_using_RNA.sh`** — Generate images using RNA conditions only (no ground truth reference images needed). Iterates over TCGA projects (GBM, CESC, COAD, KIRP, LUAD, ALL) and saves generated patches per WSI.

- **`inference_genevar.sh`** — Generate images with both ground truth and generated pairs for visual comparison and FID evaluation. Also iterates over TCGA projects.

Both scripts load:
- Pre-trained GeneVAR checkpoint (`ar-ckpt-last.pth`)
- Trained Causal MeanFlow checkpoint (`causal_mean_flow.pt`)

Key inference arguments:
| Argument | Description | Default |
|---|---|---|
| `--cfg` | Classifier-free guidance scale | 3.25 |
| `--top_k` | Top-k sampling | 750 |
| `--top_p` | Top-p (nucleus) sampling | 0.95 |
| `--bs` | Batch size | 20 / 40 |
| `--tcga_projects` | TCGA project filter (e.g., `TCGA-GBM`) | — |
| `--save_dir` | Output directory | — |
| `--eval_fid` | Whether to compute FID/IS/Precision/Recall | True |

Run example:
```bash
bash generate_using_RNA.sh
# or
bash inference_genevar.sh
```

### Step 3: Train Causal MeanFlow

Train the Causal MeanFlow module, a flow-matching network that learns to refine coarse autoregressive tokens conditioned on RNA expression. This module is used during both training and inference of the GeneVAR autoregressive model.

**Model**: `SimpleTransformerAdaLN` — a DiT-style transformer with adaptive LayerNorm, cross-attention to RNA embeddings, and a skip connection from the low-resolution latent input (`x_low`). It predicts the flow velocity field for a conditional flow-matching objective.

**Launch**:
```bash
bash train_causal_mean_flow.sh
```

Key training arguments:
| Argument | Description | Default |
|---|---|---|
| `--save_dir` | Checkpoint output directory | `./Causal_MeanFlow` |
| `--bs` | Global batch size | 24 |
| `--tblr` | Transformer learning rate | 8e-5 |
| `--fp16` | Enable mixed-precision training | 1 |
| `--wpe` | Weight decay for positional embeddings | 0.01 |
| `--vae_ckpt` | Path to pre-trained VQ-VAE checkpoint | — |
| `--save_total` | Number of checkpoints to save | 20 |
| `--resume_step` | Resume from step (>0 to resume) | 0 |
| `--val_flow_ckpt` | Path to existing flow checkpoint for resume | — |

The training uses HuggingFace `accelerate` with multi-GPU support:
```bash
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes=2 train_causal_mean_flow.py ...
```

### Step 4: Train GeneVAR

Train the GeneVAR autoregressive model. GeneVAR is a multi-scale visual autoregressive transformer that generates VQ-VAE image tokens in a coarse-to-fine manner (patch scales: 1x1, 2x2, ..., 16x16), conditioned on RNA expression vectors. During training, the pre-trained Causal MeanFlow (Step 3) is frozen and integrated into the forward pass to refine the teacher-forced latent tokens at the last few autoregressive steps.

**Model**: `geneVAR` — based on the VAR architecture with:
- RNA embedding layer (`rna_emb`) replacing class embeddings
- Unconditional RNA embedding (`uncond_rna_emb`) for classifier-free guidance
- Multi-scale autoregressive blocks with causal attention masking
- MeanFlow-augmented token refinement during the final autoregressive steps

**Launch**:
```bash
bash train_genevar.sh
```

Key training arguments:
| Argument | Description | Default |
|---|---|---|
| `--bs` | Global batch size | 90 |
| `--tblr` | Transformer learning rate | 8e-5 |
| `--fp16` | Enable mixed-precision training | 1 |
| `--vae_ckpt` | Path to pre-trained VQ-VAE checkpoint | — |
| `--val_flow_ckpt` | Path to trained Causal MeanFlow checkpoint | — |
| `--workers` | Number of data loading workers | 2 |

The training uses `torchrun` for distributed training:
```bash
torchrun --master_port 16662 --nproc_per_node=2 train.py ...
```

## Environment Setup

```bash
conda env create -f environment.yml
conda activate genevar
```

Key dependencies: PyTorch 2.4.1, torchvision 0.19.1, timm 1.0.9, accelerate 0.34.2, einops, transformers, wandb.

## Data

The model is trained on TCGA WSI data with paired RNA expression profiles:

- **CSV format** (`WSI_data_encoding/train.csv`): Each row contains WSI metadata and a 200-dimensional RNA expression vector (`rna_0` ... `rna_199`), along with TCGA project labels.
- **WSI patches**: Extracted as `.h5` patch files from original `.svs` slides.
- **TCGA projects used**: TCGA-GBM, TCGA-CESC, TCGA-COAD, TCGA-KIRP, TCGA-LUAD, TCGA-ALL.

## Checkpoints
> TODO: we will release the chekpoints.
| Checkpoint | Description | Path |
|---|---|---|
| VQ-VAE | Pre-trained tokenizer | `tokenizer/tokenizer_image_finetune/output/exp-msvr10p1-4096-v2/best_ckpt.pt` |
| Causal MeanFlow | Trained flow-matching model | `Causal_MeanFlow/checkpoints/causal_mean_flow.pt` |
| GeneVAR | Trained autoregressive model | `local_output_grad_p1/ar-ckpt-last.pth` |

## Acknowledge

We sincerely acknowledge the contributions of RNA-CDM, VAR, ImageFolder, and MeanFlow, which have greatly facilitated our research.

## Citation

If you find this work useful, please consider citing:
```bibtex
@inproceedings{zhao2026genevar,
  title={GeneVAR: Causal MeanFlow for Autoregressive Gene-to-WSI Tile Synthesis},
  author={Zhao, Jianwei and Yang, Fan and Li, Xin and Zhai, Qiang and Luo, Ao and Ren, Ziqi and Jiao, Zhicheng and Cheng, Hong},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={34116--34125},
  year={2026}
}