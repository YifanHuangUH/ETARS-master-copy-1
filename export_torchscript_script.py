#!/usr/bin/env python3
"""
使用 torch.jit.script 导出 TorchScript 模型
"""

import torch
from pathlib import Path
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

class SmolVLAWrapper(torch.nn.Module):
    """包装器 - 需要能被 script 正确解析"""
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, front, left, right, state, tokens, mask):
        # 使用 bool 转换
        mask_bool = mask.bool()
        
        batch = {
            'observation.images.camera1': front,
            'observation.images.camera2': left,
            'observation.images.camera3': right,
            'observation.state': state,
            'observation.language.tokens': tokens,
            'observation.language.attention_mask': mask_bool,
            'action': torch.zeros(front.shape[0], 7, device=front.device),
        }
        
        # 直接调用模型的内部方法
        return self.model.predict_action_chunk(batch)

def main():
    MODEL_PATH = "/home/wwh/work/hyf/pretrained_model"
    OUTPUT_PATH = "./output/smolvla_script_traced.pt"  # 使用新文件名
    
    print("=" * 60)
    print("重新导出 TorchScript 模型 (带着修正)")
    print("=" * 60)
    
    # 1. 加载模型
    print("\n[1/4] 加载模型...")
    model = SmolVLAPolicy.from_pretrained(MODEL_PATH)
    model.eval()
    model = model.cuda()
    print("✓ 模型已加载到 GPU")
    
    # 2. 创建包装器
    print("\n[2/4] 创建包装器...")
    wrapper = SmolVLAWrapper(model)
    wrapper = wrapper.cuda()
    wrapper.eval()
    
    # 3. 准备示例输入（与训练/数据预处理完全一致）
    print("\n[3/4] 准备示例输入...")
    batch_size = 1
    seq_len = 48
    dummy_front = torch.randn(batch_size, 3, 256, 256).cuda()
    dummy_left = torch.randn(batch_size, 3, 256, 256).cuda()
    dummy_right = torch.randn(batch_size, 3, 256, 256).cuda()
    dummy_state = torch.randn(batch_size, 14).cuda()
    dummy_tokens = torch.randint(1, 100, (batch_size, seq_len)).cuda()
    dummy_mask = torch.ones(batch_size, seq_len).cuda()
    
    # 4. 使用 torch.jit.script 导出（不是 trace）
    print("\n[4/4] 使用 torch.jit.script 导出（这可能需要 1-2 分钟）...")
    
    try:
        # 方法A：直接 script
        script_model = torch.jit.script(wrapper)
        script_model.save(OUTPUT_PATH)
        print(f"✓ TorchScript 模型已保存 (script): {OUTPUT_PATH}")
        
        # 快速验证一致性
        with torch.no_grad():
            orig_out = wrapper(dummy_front, dummy_left, dummy_right, dummy_state, dummy_tokens, dummy_mask)
            script_out = script_model(dummy_front, dummy_left, dummy_right, dummy_state, dummy_tokens, dummy_mask)
            diff = (orig_out - script_out).abs().max().item()
            print(f"快速验证一致性: 最大差异 = {diff:.6f}")
            
    except Exception as e:
        print(f"Script 失败: {e}")
        print("回退到 trace 方法...")
        
        # 方法B：trace 但然后严格验证
        with torch.no_grad():
            traced_model = torch.jit.trace(
                wrapper,
                (dummy_front, dummy_left, dummy_right, dummy_state, dummy_tokens, dummy_mask),
                check_trace=False
            )
        
        traced_model.save(OUTPUT_PATH)
        print(f"✓ TorchScript 模型已保存 (trace): {OUTPUT_PATH}")
        
        # 验证
        with torch.no_grad():
            orig_out = wrapper(dummy_front, dummy_left, dummy_right, dummy_state, dummy_tokens, dummy_mask)
            traced_out = traced_model(dummy_front, dummy_left, dummy_right, dummy_state, dummy_tokens, dummy_mask)
            diff = (orig_out - traced_out).abs().max().item()
            print(f"快速验证一致性: 最大差异 = {diff:.6f}")
    
    # 文件大小
    size_mb = Path(OUTPUT_PATH).stat().st_size / 1024 / 1024
    print(f"文件大小: {size_mb:.1f} MB")
    print("=" * 60)

if __name__ == "__main__":
    main()
