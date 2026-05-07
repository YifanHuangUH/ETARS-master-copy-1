import os
import torch
from pathlib import Path

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.factory import make_policy

from src.utils.deterministrc import set_deterministic

set_deterministic(0)

# 设置环境变量为离线模式
os.environ["HF_HUB_OFFLINE"] = "1"

# 路径配置
local_model_path = "/home/yifan-huang/vla_training/smolvla_onnx_version/smolvla-jetson_orin/models/fp32/0080000/pretrained_model"
full_data_path = "/home/yifan-huang/vla_training/pick_up_long"

# 检查路径是否存在
model_path = Path(local_model_path)
data_path = Path(full_data_path)

if not model_path.exists():
    print(f"错误: 模型路径不存在: {local_model_path}")
    exit(1)

if not data_path.exists():
    print(f"错误: 数据集路径不存在: {full_data_path}")
    exit(1)

# 从本地加载配置
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
import json

config_path = Path(local_model_path) / "config.json"
with open(config_path, 'r') as f:
    config_dict = json.load(f)

# 移除不需要的键
filtered_config = {k: v for k, v in config_dict.items() if k not in ['type', 'model_type']}

# 创建配置对象
config = SmolVLAConfig(**filtered_config)
config.pretrained_path = local_model_path

# 加载数据集和元数据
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

# 使用离线策略
from src.lerobot.policies.smolvla.modeling_smolvla_offline import SmolVLAPolicyOffline

policy = SmolVLAPolicyOffline(config=config, dataset_stats=ds_meta.stats).eval()
preprocessor, postprocessor = make_pre_post_processors(config, dataset_stats=ds_meta.stats)

raw_item = ds[0]
item_for_pre = {rename_map.get(k, k): v for k, v in raw_item.items()}
batch = preprocessor(item_for_pre)

# 维度校准 (保持与 TRT 脚本逻辑一致，但保持在 GPU 上)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

noise = torch.randn(1, 50, 32, device=device, dtype=torch.float32)

with torch.inference_mode():
    out = policy.select_action(batch, noise=noise)

print("--------------------------------------------------------------")
print(f"Taken action is {out}")