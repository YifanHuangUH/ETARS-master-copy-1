import os
import torch
import numpy as np
from pathlib import Path
import json
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata, LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from src.utils.deterministrc import set_deterministic

# 引入我们实现的 TRT 版本 Policy
from src.lerobot.policies.smolvla_trt.modeling_smolvla_trt import SmolVLAPolicyTrt

set_deterministic(0)

def main():
    # ================= 1. 环境与路径配置 =================
    os.environ["HF_HUB_OFFLINE"] = "1"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 路径配置 (请根据实际位置调整)
    local_model_path = "/home/wwh/work/hyf/pretrained_model"
    full_data_path = "/home/wwh/work/hyf/pick_up_long"
    local_TRT_path = "/home/wwh/work/hyf/smolvla_onnx_to_engine/openpi_on_thor/trt_engines_final_04211554"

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

    # ================= 3. 初始化 TRT 策略 =================
    print(f"正在加载 TensorRT Engines (9个模块)...")
    # 这里传入 repo 路径，内部会去寻找 vision.engine, text.engine 等
    policy = SmolVLAPolicyTrt(config=config, ds_meta=ds_meta.stats, repo=local_TRT_path)
    policy.eval()

    # ================= 4. 获取数据并处理 =================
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

    # ================= 5. 执行 TRT 推理 =================
    # 注意：TRT 版本我们直接传入 GPU 上的 Tensor，内部利用 data_ptr 推理
    noise = torch.ones(1, 50, 32, device=device, dtype=torch.float32)

    print(f"正在执行 TensorRT 完整流推理...")
    with torch.inference_mode():
        # select_action 内部会调用我们定义的 9 个 engine
        actions = policy.select_action(batch, noise=noise)

    print("-" * 50)
    print("TensorRT 推理成功完成！")
    print(f"生成的动作序列形状: {actions.shape}")
    print(f"前 7 个动作步:\n{actions[0, :7]}")


if __name__ == "__main__":
    main()