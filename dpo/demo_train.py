#!/usr/bin/env python3
"""
DPO Training Script — Safety Preference Dataset Condensation
Full fine-tuning with TRL DPOTrainer (no LoRA).

Supports any HuggingFace causal LM: Qwen2, LLaMA-3, LLaMA-2, Mistral, etc.
"""

import os

import argparse
import json
import torch
import time
from datetime import datetime
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.trainer_utils import get_last_checkpoint
from trl import DPOTrainer, DPOConfig

def parse_args():
    parser = argparse.ArgumentParser(description="DPO Training for Course-Correction (Full Fine-tuning)")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-1.5B-Instruct",
                        help="Base model to fine-tune")
    parser.add_argument("--data_path", type=str, default="data/source/selected_20k.jsonl",
                        help="Path to pairwise preference data")
    parser.add_argument("--output_dir", type=str, default="../deliverables/checkpoints/qwen15_dpo_full_ft",
                        help="Output directory for checkpoints")
    parser.add_argument("--beta", type=float, default=1.0,
                        help="DPO beta parameter (原论文参数)")
    parser.add_argument("--learning_rate", type=float, default=5e-6,
                        help="Learning rate (原论文参数)")
    parser.add_argument("--num_epochs", type=int, default=1,
                        help="Number of training epochs")
    parser.add_argument("--per_device_train_batch_size", type=int, default=4,
                        help="Batch size per device")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16,
                        help="Gradient accumulation steps (有效batch=64)")
    parser.add_argument("--max_length", type=int, default=1024,
                        help="Maximum sequence length (原论文参数)")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                        help="Warmup ratio (原论文参数)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum number of samples to use (for testing)")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True,
                        help="Use gradient checkpointing to save memory")
    parser.add_argument("--resume_from_checkpoint", action="store_true",
                        help="Resume training from the latest checkpoint in output_dir (if exists)")
    return parser.parse_args()

def load_pairwise_data(data_path, max_samples=None):
    """Load pairwise preference data from jsonl file"""
    # 检查数据文件是否存在
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"数据文件不存在: {data_path}")
    if not os.path.isfile(data_path):
        raise ValueError(f"路径不是文件: {data_path}")
    
    data = []
    skipped_empty = 0
    skipped_same = 0
    skipped_invalid_type = 0
    
    try:
        with open(data_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_samples and i >= max_samples:
                    break
                item = json.loads(line)
                
                # 确保数据格式正确
                if "prompt" in item and "chosen" in item and "rejected" in item:
                    prompt = item["prompt"]
                    chosen = item["chosen"]
                    rejected = item["rejected"]
                    
                    # 验证数据类型和空值
                    if not isinstance(prompt, str) or not isinstance(chosen, str) or not isinstance(rejected, str):
                        skipped_invalid_type += 1
                        continue
                    
                    if not prompt.strip() or not chosen.strip() or not rejected.strip():
                        skipped_empty += 1
                        continue
                    
                    # 检查 chosen 和 rejected 是否相同
                    if chosen.strip() == rejected.strip():
                        skipped_same += 1
                        continue
                    
                    data.append({
                        "prompt": prompt,
                        "chosen": chosen,
                        "rejected": rejected
                    })
    except json.JSONDecodeError as e:
        raise ValueError(f"数据文件格式错误（JSON 解析失败）: {data_path}, 行 {i+1}: {str(e)}")
    except Exception as e:
        raise RuntimeError(f"读取数据文件时出错: {data_path}: {str(e)}")
    
    print(f"[INFO] 加载了 {len(data)} 条 pairwise 数据")
    if skipped_empty > 0:
        print(f"[WARNING] 跳过了 {skipped_empty} 条空值数据")
    if skipped_same > 0:
        print(f"[WARNING] 跳过了 {skipped_same} 条 chosen==rejected 的数据")
    if skipped_invalid_type > 0:
        print(f"[WARNING] 跳过了 {skipped_invalid_type} 条类型错误的数据")
    
    return Dataset.from_list(data)

def main():
    args = parse_args()
    
    # === 记录开始时间 ===
    start_time = time.time()
    start_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    print("=" * 80)
    print(f"[INFO] DPO 训练开始时间: {start_datetime}")
    print("=" * 80)
    print(f"[INFO] 配置:")
    print(f"  - 模型: {args.model_name}")
    print(f"  - 数据集: {args.data_path}")
    print(f"  - 训练方式: Full Fine-tuning (无 LoRA)")
    print(f"  - Beta: {args.beta}")
    print(f"  - Learning Rate: {args.learning_rate}")
    print(f"  - Epochs: {args.num_epochs}")
    print(f"  - Batch Size: {args.per_device_train_batch_size}")
    print(f"  - Gradient Accumulation: {args.gradient_accumulation_steps}")
    print(f"  - Effective Batch Size: {args.per_device_train_batch_size * args.gradient_accumulation_steps}")
    print(f"  - Max Length: {args.max_length}")
    print(f"  - Warmup Ratio: {args.warmup_ratio}")
    print(f"  - Gradient Checkpointing: {args.gradient_checkpointing}")
    print(f"  - Resume From Checkpoint: {args.resume_from_checkpoint}")
    
    # 加载数据
    print("[INFO] 加载数据...")
    print(f"[DEBUG] 数据路径: {args.data_path}")
    
    train_dataset = load_pairwise_data(args.data_path, args.max_samples)
    
    if len(train_dataset) == 0:
        print("[ERROR] 没有找到有效的训练数据！")
        return
    
    print(f"[DEBUG] 数据样例:")
    print(f"  - Prompt: {train_dataset[0]['prompt'][:100]}...")
    print(f"  - Chosen: {train_dataset[0]['chosen'][:100]}...")
    print(f"  - Rejected: {train_dataset[0]['rejected'][:100]}...")
    
    # 加载模型和 tokenizer
    print("[INFO] 加载模型...")
    print(f"[DEBUG] 模型名称: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    print("[INFO] 模型加载完成")
    
    # 启用 gradient checkpointing (节省显存)
    if args.gradient_checkpointing:
        print("[INFO] 启用 Gradient Checkpointing...")
        model.gradient_checkpointing_enable()
    
    print("[INFO] 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    print("[INFO] Tokenizer 加载完成")
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # DPO 训练配置 (Full Fine-tuning, 无 LoRA)
    training_args = DPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        beta=args.beta,
        max_length=args.max_length,
        max_prompt_length=args.max_length // 2,
        warmup_ratio=args.warmup_ratio,
        logging_steps=10,
        save_steps=1000,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=args.gradient_checkpointing,
        remove_unused_columns=False,
        report_to="none",  # 禁用 wandb
    )
    
    # 初始化 DPO Trainer (不使用 peft_config)
    print("[INFO] 初始化 DPO Trainer (Full Fine-tuning)...")
    
    # TRL API 兼容性处理：新版本使用 processing_class，旧版本使用 tokenizer
    try:
        trainer = DPOTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,  # TRL 0.27+ 使用 processing_class
            # 注意：不传入 peft_config，进行 Full Fine-tuning
        )
    except TypeError:
        # 尝试使用 tokenizer 参数（旧版 TRL）
        print("[WARNING] processing_class 参数失败，尝试使用 tokenizer 参数...")
        trainer = DPOTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            tokenizer=tokenizer,  # 旧版 TRL 使用 tokenizer
        )
    
    # 开始训练（支持从 checkpoint 恢复）
    print("[INFO] 开始 DPO 训练...")
    print("=" * 80)

    if args.resume_from_checkpoint:
        print("[INFO] 尝试从最近的 checkpoint 恢复训练...")
        last_checkpoint = None
        if os.path.isdir(args.output_dir):
            last_checkpoint = get_last_checkpoint(args.output_dir)

        if last_checkpoint is not None:
            print(f"[INFO] 检测到最近的 checkpoint: {last_checkpoint}")
            trainer.train(resume_from_checkpoint=last_checkpoint)
        else:
            print(f"[WARNING] 在 {args.output_dir} 中未找到 checkpoint，执行从头训练")
            trainer.train()
    else:
        trainer.train()
    
    # 保存模型
    print("=" * 80)
    print(f"[INFO] 保存模型到 {args.output_dir}")
    
    # 确保输出目录存在
    os.makedirs(args.output_dir, exist_ok=True)
    
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    
    # === 记录结束时间和训练信息 ===
    end_time = time.time()
    end_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_seconds = end_time - start_time
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)
    
    training_info = {
        "start_time": start_datetime,
        "end_time": end_datetime,
        "total_seconds": total_seconds,
        "total_time_formatted": f"{hours}h {minutes}m {seconds}s",
        "model_name": args.model_name,
        "data_path": args.data_path,
        "training_method": "Full Fine-tuning (无 LoRA)",
        "training_samples": len(trainer.train_dataset),
        "epochs": args.num_epochs,
        "batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.per_device_train_batch_size * args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "max_length": args.max_length,
        "warmup_ratio": args.warmup_ratio,
        "gradient_checkpointing": args.gradient_checkpointing,
    }
    
    # 保存训练信息
    info_path = os.path.join(args.output_dir, "training_info.json")
    with open(info_path, "w") as f:
        json.dump(training_info, f, indent=2, ensure_ascii=False)
    
    print("=" * 80)
    print(f"[INFO] DPO 训练完成！")
    print(f"[INFO] 训练耗时: {training_info['total_time_formatted']}")
    print(f"[INFO] 训练样本数: {training_info['training_samples']}")
    print(f"[INFO] 有效 Batch Size: {training_info['effective_batch_size']}")
    print(f"[INFO] 训练信息已保存到: {info_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
