export CUDA_VISIBLE_DEVICES=0

python train_igpt.py --vqgan_config ./configs/cifar10_vqgan_f4.yaml \
    --out_dir ./output/train_igpt/ \
    --vqgan_ckpt ./logs/2025-12-26T03-28-21_cifar10_vqgan_f4/checkpoints/last.ckpt \
    --d_model 384 --n_heads 6 --n_layers 8 \
    --epochs 100 --lr 2e-4 --weight_decay 0.05 \
    --batch_size 256 --warmup_steps 1000 --amp
