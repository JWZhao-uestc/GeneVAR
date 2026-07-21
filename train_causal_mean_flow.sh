CUDA_VISIBLE_DEVICES=0,1 accelerate launch --num_processes=2 train_causal_mean_flow.py \
--workers 2 --save_dir './Causal_MeanFlow' --logging_dir './Causal_MeanFlow/logger' \
--bs=24 --alng=1e-4 --fp16=1 --wpe=0.01 --save_total 20 \
--tblr=8e-5 --data_path /path/to/ImageNet2012/ --encoder_model vit_base_patch14_dinov2.lvd142m --decoder_model vit_base_patch14_dinov2.lvd142m \
--product_quant 1 --semantic_guide dinov2 --num_latent_tokens 256 --v_patch_nums 1 2 3 4 5 6 8 10 13 16 --pn 1_2_3_4_5_6_8_10_13_16 \
--patch_size 16 --vae_ckpt ./tokenizer/tokenizer_image_finetune/output/exp-msvr10p1-4096-v2/best_ckpt.pt --sem_half True \
--resume_step 0 --val_flow_ckpt ./Causal_MeanFlow/checkpoints/causal_mean_flow.pt
# /media/lenovo/ZJW/Research_code/WSI-G/ImageFolder-v2/local_output/mean_flow_offical/uncertainty/checkpoints/0003070.pt