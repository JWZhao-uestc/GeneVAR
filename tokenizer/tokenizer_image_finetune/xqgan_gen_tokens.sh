#
torchrun --master_port 15660 --nproc_per_node=2 xqgan_gen_tokens.py --config ../../configs/MSVR10P2-4096.yaml --tcga_projects TCGA-KIRP
# #
# torchrun --nproc_per_node=2 xqgan_gen_tokens.py --config ../../configs/MSVR10P2-4096.yaml --tcga_projects TCGA-GBM
# #
# torchrun --nproc_per_node=2 xqgan_gen_tokens.py --config ../../configs/MSVR10P2-4096.yaml --tcga_projects TCGA-COAD
# #
# torchrun --nproc_per_node=2 xqgan_gen_tokens.py --config ../../configs/MSVR10P2-4096.yaml --tcga_projects TCGA-CESC
# #
# torchrun --nproc_per_node=2 xqgan_gen_tokens.py --config ../../configs/MSVR10P2-4096.yaml --tcga_projects TCGA-LUAD