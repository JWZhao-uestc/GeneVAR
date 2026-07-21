for dataset in GBM CESC COAD KIRP LUAD ALL;
do
torchrun --master_port 16667 --nproc_per_node=2 inference_genevar.py --infer_ckpt ./local_output_grad_p1/ar-ckpt-last.pth --bs=40 --data_path /path/to/ImageNet \
--depth=16 --encoder_model vit_base_patch14_dinov2.lvd142m --decoder_model vit_base_patch14_dinov2.lvd142m \
--product_quant 1 --semantic_guide dinov2 --num_latent_tokens 256 --v_patch_nums 1 2 3 4 5 6 8 10 13 16 --pn 1_2_3_4_5_6_8_10_13_16 \
--patch_size 16 --sem_half True --cfg 3.25 --top_k 750 --top_p 0.95 --eval_fid False --save_dir './local_output_grad_p1/inf_results' --eval_fid True \
--val_flow_ckpt ./Causal_MeanFlow/checkpoints/causal_mean_flow.pt \
--tcga_projects TCGA-${dataset}
done
# TCGA-LUAD TCGA-GBM TCGA-CESC TCGA-COAD TCGA-KIRP


