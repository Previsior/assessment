export CUDA_VISIBLE_DEVICES=0

# diffusion
# python eval.py --mode diffusion --device cuda \
#   --ckpt output/train_diffusion/20251227_081634/checkpoints/last.pt \
#   --out_dir output/gen_diffusion_50k \
#   --num_images 50000 --batch_size 64 \
#   --seed 0 --clip_xhat \
#   --warmup --save_timing_json

# igpt
# python eval.py --mode igpt --device cuda \
#   --ckpt output/train_igpt/20251226_143831/checkpoints/last.pt \
#   --vqgan_config configs/cifar10_vqgan_f4.yaml \
#   --vqgan_ckpt logs/2025-12-26T03-28-21_cifar10_vqgan_f4/checkpoints/last.ckpt \
#   --out_dir output/gen_igpt_50k \
#   --num_images 50000 --batch_size 64 \
#   --seed 0 \
#   --temperature 1.0 --top_k 0 \
#   --warmup --save_timing_json
