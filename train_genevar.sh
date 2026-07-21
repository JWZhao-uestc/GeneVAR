torchrun --master_port 16662 --nproc_per_node=2 train.py --bs=90 --alng=1e-4 --fp16=1 --wpe=0.01 --workers 2 \
--tblr=8e-5 --data_path /path/to/ImageNet2012/ --encoder_model vit_base_patch14_dinov2.lvd142m --decoder_model vit_base_patch14_dinov2.lvd142m \
--product_quant 1 --semantic_guide dinov2 --num_latent_tokens 256 --v_patch_nums 1 2 3 4 5 6 8 10 13 16 --pn 1_2_3_4_5_6_8_10_13_16 \
--patch_size 16 --vae_ckpt ./tokenizer/tokenizer_image_finetune/output/exp-msvr10p1-4096-v2/best_ckpt.pt --sem_half True \
--val_flow_ckpt ./Causal_MeanFlow/checkpoints/causal_mean_flow.pt
