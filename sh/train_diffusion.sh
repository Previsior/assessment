export CUDA_VISIBLE_DEVICES=1

python train_diffusion.py --out_dir ./output/train_diffusion/ --batch_size 256 --lr 5e-4