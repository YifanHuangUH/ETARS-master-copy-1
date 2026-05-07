#!/usr/bin/env python3
"""
验证 TorchScript 模型与原始 PyTorch 模型输出的一致性
"""

import torch
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import torchvision.transforms as transforms
from PIL import Image

def main():
    MODEL_PATH = "/home/wwh/work/hyf/pretrained_model"
    DATA_PATH = "/home/wwh/work/hyf/pick_up_long"
    SCRIPT_PATH = "./output/smolvla_script_gpu.pt"
    
    print("=" * 60)
    print("验证 TorchScript vs 原始 PyTorch 模型")
    print("=" * 60)
    
    # 1. 加载数据
    print("\n[1/5] 加载数据集...")
    dataset = LeRobotDataset(
        repo_id=DATA_PATH,
        root=DATA_PATH,
        episodes=[0],
        video_backend="pyav"
    )
    sample = dataset[0]
    task = sample['task']
    print(f"任务: {task}")
    
    # 2. 处理图像
    print("\n[2/5] 处理输入数据...")
    
    # 获取图像并确保是 numpy 格式 (H, W, C)
    front_img = sample['observation.images.front']
    left_img = sample['observation.images.left']
    right_img = sample['observation.images.right']
    
    # 如果已经是 Tensor，转换为 numpy 并调整维度
    if isinstance(front_img, torch.Tensor):
        front_img = front_img.cpu().numpy()
        # 如果是 (C, H, W) 格式，转换为 (H, W, C)
        if front_img.ndim == 3 and front_img.shape[0] == 3:
            front_img = np.transpose(front_img, (1, 2, 0))
    if isinstance(left_img, torch.Tensor):
        left_img = left_img.cpu().numpy()
        if left_img.ndim == 3 and left_img.shape[0] == 3:
            left_img = np.transpose(left_img, (1, 2, 0))
    if isinstance(right_img, torch.Tensor):
        right_img = right_img.cpu().numpy()
        if right_img.ndim == 3 and right_img.shape[0] == 3:
            right_img = np.transpose(right_img, (1, 2, 0))
    
    # 确保值在 0-255 范围
    if front_img.max() <= 1.0:
        front_img = (front_img * 255).astype(np.uint8)
        left_img = (left_img * 255).astype(np.uint8)
        right_img = (right_img * 255).astype(np.uint8)
    
    # 应用 transform
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    
    front = transform(front_img).unsqueeze(0)
    left = transform(left_img).unsqueeze(0)
    right = transform(right_img).unsqueeze(0)
    
    # 处理状态
    state = sample['observation.state']
    if isinstance(state, torch.Tensor):
        state = state.float().unsqueeze(0)
    else:
        state = torch.from_numpy(state).float().unsqueeze(0)
    
    # Tokenize
    tokenizer = AutoTokenizer.from_pretrained(
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        trust_remote_code=True
    )
    tokens = tokenizer(task, return_tensors="pt", padding="max_length", 
                       truncation=True, max_length=48)
    
    # 移到 GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    front = front.to(device)
    left = left.to(device)
    right = right.to(device)
    state = state.to(device)
    token_ids = tokens['input_ids'].to(device)
    attention_mask = tokens['attention_mask'].bool().to(device)
    
    print(f"设备: {device}")
    print(f"front shape: {front.shape}")
    print(f"state shape: {state.shape}")
    
    # 3. 准备 batch
    print("\n[3/5] 准备模型输入...")
    batch = {
        'observation.images.camera1': front,
        'observation.images.camera2': left,
        'observation.images.camera3': right,
        'observation.state': state,
        'observation.language.tokens': token_ids,
        'observation.language.attention_mask': attention_mask,
        'action': torch.zeros(1, 7).to(device),
    }
    
    # 4. 加载原始 PyTorch 模型
    print("\n[4/5] 加载原始 PyTorch 模型...")
    pytorch_model = SmolVLAPolicy.from_pretrained(MODEL_PATH)
    pytorch_model.eval()
    pytorch_model = pytorch_model.to(device)
    print("原始模型加载完成")
    
    # 5. 加载 TorchScript 模型
    print("\n加载 TorchScript 模型...")
    if not Path(SCRIPT_PATH).exists():
        print(f"错误: TorchScript 模型不存在: {SCRIPT_PATH}")
        print("请先运行 export_torchscript.py 导出模型")
        return
    
    script_model = torch.jit.load(SCRIPT_PATH, map_location=device)
    script_model.eval()
    print("TorchScript 模型加载完成")
    
    # 6. 推理并对比
    print("\n[5/5] 运行推理并对比...")
    import time
    
    with torch.no_grad():
        # 原始模型推理
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.time()
        pytorch_output = pytorch_model.predict_action_chunk(batch)
        if device == "cuda":
            torch.cuda.synchronize()
        pytorch_time = (time.time() - start) * 1000
        
        # TorchScript 推理
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.time()
        script_output = script_model(front, left, right, state, token_ids, attention_mask)
        if device == "cuda":
            torch.cuda.synchronize()
        script_time = (time.time() - start) * 1000
    
    # 计算差异
    diff = torch.abs(pytorch_output - script_output)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()
    
    # 统计信息
    print("\n" + "=" * 60)
    print("验证结果")
    print("=" * 60)
    
    print(f"\n输出形状:")
    print(f"  PyTorch: {pytorch_output.shape}")
    print(f"  TorchScript: {script_output.shape}")
    
    print(f"\n推理时间:")
    print(f"  PyTorch: {pytorch_time:.2f} ms")
    print(f"  TorchScript: {script_time:.2f} ms")
    if script_time > 0:
        print(f"  加速比: {pytorch_time / script_time:.2f}x")
    
    print(f"\n输出差异:")
    print(f"  最大差异: {max_diff:.10f}")
    print(f"  平均差异: {mean_diff:.10f}")
    
    # 判断是否一致
    if max_diff < 1e-5:
        print("\n✅ 验证通过！两个模型输出完全一致 (差异 < 1e-5)")
    elif max_diff < 1e-3:
        print("\n⚠️ 轻微差异 (差异 < 1e-3)，可能由于浮点精度")
    else:
        print("\n❌ 验证失败！两个模型输出差异较大")
    
    # 显示部分输出值
    print(f"\n输出样本 (前3步, 前3维):")
    print("  PyTorch:")
    for i in range(min(3, pytorch_output.shape[1])):
        print(f"    Step {i}: {pytorch_output[0, i, :3].cpu().numpy()}")
    print("  TorchScript:")
    for i in range(min(3, script_output.shape[1])):
        print(f"    Step {i}: {script_output[0, i, :3].cpu().numpy()}")
    
    # 保存结果
    output_path = Path("./output/verification_result.npz")
    output_path.parent.mkdir(exist_ok=True)
    np.savez(
        output_path,
        pytorch_output=pytorch_output.cpu().numpy(),
        script_output=script_output.cpu().numpy(),
        max_diff=max_diff,
        mean_diff=mean_diff,
    )
    print(f"\n结果已保存到: {output_path}")

if __name__ == "__main__":
    main()
