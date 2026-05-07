# test_deterministic_fixed.py
"""
测试模型确定性 - 固定所有随机种子
"""

import torch
import numpy as np
import random
from transformers import AutoTokenizer
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import torchvision.transforms as transforms


def set_seed(seed=42):
    """固定所有随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def test_deterministic():
    MODEL_PATH = "/home/wwh/work/hyf/ETARS-master/smolvla_base"
    DATA_PATH = "/home/wwh/work/hyf/pick_up_long"
    
    print("=" * 60)
    print("测试模型确定性（固定随机种子）")
    print("=" * 60)
    
    # 固定种子
    set_seed(42)
    
    # 1. 加载模型
    print("\n[1/4] 加载模型...")
    model = SmolVLAPolicy.from_pretrained(MODEL_PATH)
    model.eval()
    model = model.cuda()
    
    # 禁用所有可能的随机层
    for module in model.modules():
        if hasattr(module, 'dropout') and hasattr(module.dropout, 'p'):
            module.dropout.p = 0.0
        if hasattr(module, 'training'):
            module.training = False
    
    # 2. 加载 tokenizer
    print("\n[2/4] 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        trust_remote_code=True
    )
    
    # 3. 加载数据
    print("\n[3/4] 加载测试数据...")
    dataset = LeRobotDataset(
        repo_id=DATA_PATH,
        root=DATA_PATH,
        episodes=[0],
        video_backend="pyav"
    )
    sample = dataset[0]
    task = sample['task']
    print(f"任务: {task}")
    
    # 4. 预处理
    print("\n[4/4] 运行确定性测试...")
    
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    
    def process_image(img):
        if isinstance(img, torch.Tensor):
            img = img.cpu().numpy()
        if img.ndim == 3 and img.shape[0] == 3:
            img = img.transpose(1, 2, 0)
        if img.max() <= 1.0:
            img = (img * 255).astype('uint8')
        return transform(img).unsqueeze(0)
    
    front = process_image(sample['observation.images.front'])
    left = process_image(sample['observation.images.left'])
    right = process_image(sample['observation.images.right'])
    
    state = sample['observation.state']
    if isinstance(state, torch.Tensor):
        state = state.float().unsqueeze(0)
    else:
        state = torch.from_numpy(state).float().unsqueeze(0)
    
    tokens = tokenizer(
        task,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=48
    )
    
    front = front.cuda()
    left = left.cuda()
    right = right.cuda()
    state = state.cuda()
    token_ids = tokens['input_ids'].cuda()
    attention_mask = tokens['attention_mask'].bool().cuda()
    
    batch = {
        'observation.images.front': front,
        'observation.images.left': left,
        'observation.images.right': right,
        'observation.state': state,
        'observation.language.tokens': token_ids,
        'observation.language.attention_mask': attention_mask,
        'action': torch.zeros(1, 7).cuda(),
    }
    
    # 多次推理对比
    outputs = []
    print("\n运行多次推理...")
    for i in range(5):
        with torch.no_grad():
            out = model.predict_action_chunk(batch, num_inference_steps=1)
        out_np = out[0].cpu().numpy()
        outputs.append(out_np)
        print(f"  推理 {i+1}: 范围 [{out_np.min():.4f}, {out_np.max():.4f}]")
    
    # 计算一致性
    print("\n" + "=" * 60)
    print("一致性分析")
    print("=" * 60)
    
    max_diffs = []
    for i in range(1, len(outputs)):
        diff = np.abs(outputs[0] - outputs[i])
        max_diffs.append(diff.max())
        print(f"推理1 vs 推理{i+1}")
        print(f"  最大差异: {diff.max():.6f}")
        print(f"  平均差异: {diff.mean():.6f}")
    
    if max(max_diffs) < 1e-5:
        print("\n✅ 模型是确定性的（相同输入 -> 相同输出）")
        print("   流水线差异来自输入预处理不一致")
    elif max(max_diffs) < 1e-2:
        print("\n⚠️ 模型有微小随机性，可能来自 CUDA 算子")
    else:
        print("\n❌ 模型有显著随机性")
        print("   这是因为 predict_action_chunk 内部有随机噪声采样")
        print("   对于流匹配模型，这是正常行为")
        print("   流水线输出与原始输出的差异是预期的")


if __name__ == "__main__":
    test_deterministic()
