import os
import torch
import numpy as np
from pathlib import Path
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata, LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from src.utils.deterministrc import set_deterministic

# 引入不同版本的策略
from src.lerobot.policies.smolvla_trt.modeling_smolvla_trt import SmolVLAPolicyTrt
from src.lerobot.policies.smolvla.modeling_smolvla_offline import SmolVLAPolicyOffline

set_deterministic(0)

def main():
    # ================= 1. 环境与路径配置 =================
    os.environ["HF_HUB_OFFLINE"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 路径配置 (请根据实际位置调整)
    local_model_path = "/home/wwh/work/hyf/ETARS-master/smolvla_base"
    full_data_path = "/home/wwh/work/hyf/pick_up_long"
    local_TRT_path = "/home/wwh/work/hyf/smolvla_onnx_to_engine/openpi_on_thor/trt_engines_final_04201500"  # 存放 9 个 .engine 的目录

    # 检查必要文件是否存在
    model_path = Path(local_model_path)
    if not model_path.exists():
        print(f"错误: 模型路径不存在: {local_model_path}")
        return

    # ================= 2. 加载配置与数据集 =================
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    config_path = Path(local_model_path) / "config.json"
    if not config_path.exists():
        print(f"错误: 配置文件不存在: {config_path}")
        return

    # 读取配置文件内容
    import json
    with open(config_path, 'r') as f:
        config_dict = json.load(f)

    # 从字典中移除不兼容的键
    filtered_config = {k: v for k, v in config_dict.items() if k != 'type'}

    # 创建配置对象
    config = SmolVLAConfig(**filtered_config)
    config.pretrained_path = local_model_path
    config.device = device

    # 检查数据集路径
    data_path = Path(full_data_path)
    if not data_path.exists():
        print(f"错误: 数据集路径不存在: {full_data_path}")
        return

    ds_meta = LeRobotDatasetMetadata(repo_id="", root=full_data_path)
    # 修复名称映射 (camera1, camera2...)
    rename_map = {
        "observation.images.front": "observation.images.camera1",
        "observation.images.left": "observation.images.camera2",
        "observation.images.right": "observation.images.camera3",
    }

    for old_key, new_key in rename_map.items():
        if old_key in ds_meta.features:
            ds_meta.features[new_key] = ds_meta.features.pop(old_key)
        if old_key in ds_meta.stats:
            ds_meta.stats[new_key] = ds_meta.stats.pop(old_key)

    ds = LeRobotDataset(repo_id="", root=full_data_path, episodes=[0], video_backend="pyav")
    preprocessor, postprocessor = make_pre_post_processors(config, dataset_stats=ds_meta.stats)

    # ================= 3. 获取预处理后的数据 =================
    raw_item = ds[0]
    item_for_pre = {rename_map.get(k, k): v for k, v in raw_item.items()}

    # 预处理
    batch = preprocessor(item_for_pre)

    # 维度校准 (保持与 ONNX 脚本逻辑一致，但保持在 GPU 上)
    for key in list(batch.keys()):
        v = batch[key]
        if isinstance(v, torch.Tensor):
            if "images" in key:
                if v.ndim == 3: v = v.unsqueeze(0)
                if v.shape[-1] == 3: v = v.permute(0, 3, 1, 2)
                batch[key] = v.to(device).float()
            elif "tokens" in key or "input_ids" in key:
                batch[key] = v.to(device).long()
            else:
                batch[key] = v.to(device).float()

    # ================= 4. 生成噪声 =================
    noise = torch.randn(1, 50, 32, device=device, dtype=torch.float32)

    print("=" * 60)
    print("开始对比推理测试...")
    print("=" * 60)

    # ================= 5. TensorRT 版本 =================
    print("\n【TensorRT 版本】")
    try:
        trt_policy = SmolVLAPolicyTrt(config=config, ds_meta=ds_meta.stats, repo=local_TRT_path)
        trt_policy.eval()

        print(f"正在执行 TensorRT 完整流推理...")  # 确保模型使用FP32精度
        trt_policy = trt_policy.to(torch.float32)

        with torch.inference_mode():
            trt_actions = trt_policy.select_action(batch, noise=noise)

        print(f"TensorRT 推理成功完成！")
        print(f"生成的动作序列形状: {trt_actions.shape}")
        print(f"前 7 个动作步:\n{trt_actions[0, :7]}")
        print(f"动作均值: {trt_actions.mean().item():.6f}, 标准差: {trt_actions.std().item():.6f}")
    except Exception as e:
        print(f"TensorRT 推理失败: {e}")
        import traceback
        traceback.print_exc()

    # ================= 6. PyTorch 版本（离线） =================
    print("\n【PyTorch 版本（离线）】")
    try:
        # 尝试加载离线PyTorch版本
        torch_policy = SmolVLAPolicyOffline(config=config, dataset_stats=ds_meta.stats)
        torch_policy.eval()

        with torch.inference_mode():
            torch_actions = torch_policy.select_action(batch, noise=noise)

        print(f"PyTorch 推理成功完成！")
        print(f"生成的动作序列形状: {torch_actions.shape}")
        print(f"前 7 个动作步:\n{torch_actions[0, :7]}")
        print(f"动作均值: {torch_actions.mean().item():.6f}, 标准差: {torch_actions.std().item():.6f}")
        
        # 计算与TensorRT版本的差异
        diff = torch.abs(trt_actions - torch_actions)
        print(f"与TensorRT版本的最大差异: {diff.max().item():.6f}")
        print(f"与TensorRT版本的平均差异: {diff.mean().item():.6f}")
    except Exception as e:
        print(f"PyTorch 推理失败: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 60)
    print("对比推理测试完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
