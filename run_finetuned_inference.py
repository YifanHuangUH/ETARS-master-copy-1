#!/usr/bin/env python3
"""
SmolVLA 本地推理 - 使用本地微调模型和本地 LeRobot 数据
"""

import torch
import torchvision.transforms as transforms
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def load_finetuned_model(model_path, device="cpu"):
    """加载本地微调的 SmolVLA 模型"""
    print(f"Loading finetuned model from {model_path}...")
    
    model = SmolVLAPolicy.from_pretrained(model_path)
    model.eval()
    
    # 修改这里：优先使用 cuda
    if torch.cuda.is_available():
        device = "cuda"
        print("CUDA is available, using GPU")
    else:
        device = "cpu"
        print("CUDA not available, using CPU")
    
    model = model.to(device)
    print(f"Model loaded on {device}")
    return model, device

def load_lerobot_sample(dataset_path, episode_index=0, frame_index=0):
    """从本地 LeRobot 数据集加载一个样本"""
    print(f"\nLoading dataset from {dataset_path}...")
    
    dataset = LeRobotDataset(
        repo_id=dataset_path,
        root=dataset_path,
        episodes=[episode_index],
    )
    
    print(f"Dataset loaded. Total episodes: {len(dataset.episodes)}")
    
    sample = dataset[frame_index]
    print(f"\nSample keys: {list(sample.keys())}")
    
    # 提取图像 - 原始尺寸 640x480
    front = sample.get('observation.images.front')
    left = sample.get('observation.images.left')
    right = sample.get('observation.images.right')
    
    # 定义图像预处理：resize 到 256x256 并归一化
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    
    def process_image(img):
        if isinstance(img, np.ndarray):
            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
            img = transform(img)
        return img.unsqueeze(0)
    
    front = process_image(front)
    left = process_image(left) if left is not None else None
    right = process_image(right) if right is not None else None
    
    # 提取状态 (14维)
    state = sample.get('observation.state')
    if isinstance(state, np.ndarray):
        state = torch.from_numpy(state).float()
    if state.dim() == 1:
        state = state.unsqueeze(0)
    
    # 提取任务指令
    task = sample.get('task', sample.get('observation.language.task', 'default task'))
    
    # 提取动作真值
    action = sample.get('action')
    if action is not None and isinstance(action, np.ndarray):
        action = torch.from_numpy(action).float()
        if action.dim() == 1:
            action = action.unsqueeze(0)
    
    print(f"\nProcessed data:")
    print(f"  front: {front.shape}")
    print(f"  left: {left.shape if left is not None else 'None'}")
    print(f"  right: {right.shape if right is not None else 'None'}")
    print(f"  state: {state.shape}")
    print(f"  task: {task}")
    
    return front, left, right, state, task, action


def tokenize_task(task, tokenizer, max_length=48):
    """将任务指令转换为模型输入"""
    tokens = tokenizer(
        task,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_length
    )
    return tokens['input_ids'], tokens['attention_mask']


def prepare_batch_for_model(front, left, right, state, token_ids, attention_mask, device):
    """准备模型输入字典 - 使用模型期望的键名 camera1/camera2/camera3"""
    # 关键：将 attention_mask 转换为 bool 类型
    attention_mask_bool = attention_mask.bool()
    
    batch = {
        'observation.images.camera1': front.to(device),
        'observation.images.camera2': left.to(device) if left is not None else front.to(device),
        'observation.images.camera3': right.to(device) if right is not None else front.to(device),
        'observation.state': state.to(device),
        'observation.language.tokens': token_ids.to(device),
        'observation.language.attention_mask': attention_mask_bool.to(device),  # 转为 bool
        'action': torch.zeros(1, 7).to(device),
    }
    return batch


def run_inference(model, batch, device):
    """执行推理"""
    with torch.no_grad():
        if hasattr(model, 'predict_action_chunk'):
            output = model.predict_action_chunk(batch)
        elif hasattr(model, 'select_action'):
            output = model.select_action(batch)
        else:
            result = model(batch)
            if isinstance(result, dict):
                output = result.get('action', list(result.values())[0])
            else:
                output = result
    return output


def compare_with_ground_truth(output, ground_truth):
    """与真值对比"""
    if ground_truth is None:
        print("\nNo ground truth available for comparison")
        return
    
    if output.shape != ground_truth.shape:
        min_steps = min(output.shape[1], ground_truth.shape[1])
        output = output[:, :min_steps, :]
        ground_truth = ground_truth[:, :min_steps, :]
    
    diff = torch.abs(output - ground_truth)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    
    print(f"\nComparison with ground truth:")
    print(f"  Max difference: {max_diff:.6f}")
    print(f"  Mean difference: {mean_diff:.6f}")
    
    if max_diff < 0.1:
        print("  Model output is close to ground truth")
    else:
        print("  Model output differs from ground truth")


def save_outputs(output, front, left, right, state, task, save_path="./output/results.npz"):
    """保存推理结果"""
    output_path = Path(save_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    save_dict = {
        'actions': output.cpu().numpy(),
        'front': front.cpu().numpy(),
        'state': state.cpu().numpy(),
        'task': task,
    }
    if left is not None:
        save_dict['left'] = left.cpu().numpy()
    if right is not None:
        save_dict['right'] = right.cpu().numpy()
    
    np.savez(output_path, **save_dict)
    print(f"\nResults saved to: {output_path}")


def main():
    # 配置路径
    MODEL_PATH = "/home/wwh/work/hyf/pretrained_model"
    DATA_PATH = "/home/wwh/work/hyf/pick_up_long"
    EPISODE_INDEX = 0
    FRAME_INDEX = 0
    
    print("=" * 60)
    print("SmolVLA Local Inference - Finetuned Model + LeRobot Data")
    print("=" * 60)
    
    # 1. 加载模型
    print("\n[1/4] Loading finetuned model...")
    model, device = load_finetuned_model(MODEL_PATH)
    
    # 2. 加载数据
    print("\n[2/4] Loading LeRobot data...")
    front, left, right, state, task, ground_truth = load_lerobot_sample(
        DATA_PATH, EPISODE_INDEX, FRAME_INDEX
    )
    
    # 3. 加载 tokenizer
    print("\n[3/4] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        trust_remote_code=True
    )
    
    # 4. Tokenize 任务指令
    token_ids, attention_mask = tokenize_task(task, tokenizer)
    
    # 5. 准备模型输入
    batch = prepare_batch_for_model(front, left, right, state, token_ids, attention_mask, device)
    
    print(f"\nBatch keys: {list(batch.keys())}")
    print(f"attention_mask dtype: {batch['observation.language.attention_mask'].dtype}")
    
    # 6. 执行推理
    print("\n[4/4] Running inference...")
    import time
    start_time = time.time()
    output = run_inference(model, batch, device)
    inference_time = (time.time() - start_time) * 1000
    
    print(f"\nInference completed in {inference_time:.2f} ms")
    print(f"Output shape: {output.shape}")
    
    # 7. 显示输出动作
    print(f"\nOutput actions (first 5 steps):")
    for i in range(min(5, output.shape[1])):
        print(f"  Step {i}: {output[0, i, :].cpu().numpy()}")
    
    # 8. 与真值对比
    if ground_truth is not None:
        print(f"\nGround truth shape: {ground_truth.shape}")
        # 确保维度正确
        if ground_truth.dim() == 2:
            ground_truth = ground_truth.unsqueeze(0)
        
        if output.shape != ground_truth.shape:
            min_steps = min(output.shape[1], ground_truth.shape[1])
            output_subset = output[:, :min_steps, :]
            gt_subset = ground_truth[:, :min_steps, :]
            diff = torch.abs(output_subset - gt_subset)
            print(f"\nComparison with ground truth (first {min_steps} steps):")
            print(f"  Max difference: {diff.max().item():.6f}")
            print(f"  Mean difference: {diff.mean().item():.6f}")
        else:
            diff = torch.abs(output - ground_truth)
            print(f"\nComparison with ground truth:")
            print(f"  Max difference: {diff.max().item():.6f}")
            print(f"  Mean difference: {diff.mean().item():.6f}")
    else:
        print("\nNo ground truth available for comparison")
    
    # 9. 保存结果
    save_outputs(output, front, left, right, state, task)
    
    print("\n" + "=" * 60)
    print("Inference completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
