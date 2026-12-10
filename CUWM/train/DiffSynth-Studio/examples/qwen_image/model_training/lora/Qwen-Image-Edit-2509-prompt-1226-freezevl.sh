#!/usr/bin/env bash
export WANDB_API_KEY="${WANDB_API_KEY:?Set WANDB_API_KEY in the environment}"
DATA_ROOT="${DATA_ROOT:-./data}"
accelerate launch examples/qwen_image/model_training/train.py \
  --dataset_base_path "${DATA_ROOT}" \
  --dataset_metadata_path examples/qwen_image/model_training/lora/pairs_summary_data_sample_3000_train_prompt_1226.csv \
  --data_file_keys "image,edit_image" \
  --extra_inputs "edit_image" \
  --max_pixels 1048576 \
  --dataset_repeat 10 \
  --model_id_with_origin_paths "Qwen/Qwen-Image-Edit-2509:transformer/diffusion_pytorch_model*.safetensors,Qwen/Qwen-Image:text_encoder/model*.safetensors,Qwen/Qwen-Image:vae/diffusion_pytorch_model.safetensors" \
  --learning_rate 1e-4 \
  --num_epochs 100 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "models/train/Qwen-Image-Edit-2509_data_sample_3000_freezeqwenvl_lora_prompt1226" \
  --lora_base_model "dit" \
  --lora_target_modules "to_q,to_k,to_v,add_q_proj,add_k_proj,add_v_proj,to_out.0,to_add_out,img_mlp.net.2,img_mod.1,txt_mlp.net.2,txt_mod.1" \
  --lora_rank 32 \
  --use_gradient_checkpointing \
  --dataset_num_workers 8 \
  --find_unused_parameters
