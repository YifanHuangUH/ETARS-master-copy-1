import argparse
import numpy as np
import torch
from pathlib import Path
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata, LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

from src.lerobot.policies.smolvla.modeling_smolvla_ort import SmolVLAPolicyOnnx
from src.utils.deterministrc import set_deterministic
import os
import sys


def resize_with_pad(img, width, height, pad_value=-1):
    """
    Resize an image to a target size while keeping the aspect ratio.
    The image is padded with pad_value to keep the original aspect ratio.
    """
    import torch.nn.functional as F
    from torchvision.transforms import InterpolationMode
    import torchvision.transforms as T
    
    b, c, h, w = img.shape
    scale = min(width / w, height / h)
    new_h = int(h * scale)
    new_w = int(w * scale)
    
    img = F.interpolate(
        img,
        size=(new_h, new_w),
        mode="bicubic",  # same as in SigLIP
        align_corners=True,  # same as in SigLIP
    )
    
    # Pad to target size
    pad_h_before = 0
    pad_h_after = height - new_h
    pad_w_before = 0
    pad_w_after = width - new_w
    
    img = F.pad(
        img,
        (pad_w_before, pad_w_after, pad_h_before, pad_h_after),
        mode="constant",
        value=pad_value,
    )
    return img


def main():
    parser = argparse.ArgumentParser(description="Run SmolVLA policy once on a sample.")
    parser.add_argument("--device", type=str, choices=["CPU", "ET", "TRT"], default="TRT", help="Device to run inference on")
    parser.add_argument("--engine-path", type=Path, default=Path("./trt_engines"), help="Path to TensorRT engines or ONNX models")
    parser.add_argument("--onnx-path", type=Path, default=None, help="Path to ONNX models (optional, overrides engine-path for CPU/ET modes)")
    args = parser.parse_args()
    
    # 根据设备类型选择路径
    if args.device == "TRT":
        repo_path = args.engine_path
    elif args.onnx_path is not None:
        repo_path = args.onnx_path
    else:
        repo_path = args.engine_path  # fallback to engine_path if onnx_path not provided for CPU/ET
    
    set_deterministic(0)

    # 设置离线模式
    os.environ["HF_HUB_OFFLINE"] = "1"
    
    # 从本地加载配置而不是从网络下载
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    config = SmolVLAConfig()
    config.prefix_length = 213  # 设置为TensorRT引擎期望的长度

    ds_name = "aifoundry-org/libero"
    ds = LeRobotDataset(ds_name, episodes=[0])
    ds_meta = LeRobotDatasetMetadata(ds_name)
    preprocessor, postprocessor = make_pre_post_processors(config, dataset_stats=ds_meta.stats)
    noise = np.ones((1, 50, 32), dtype=np.float32)

    config.device = args.device  # "CPU" or "ET" or "TRT"
    
    # 使用命令行传入的路径
    policy = SmolVLAPolicyOnnx(config=config, ds_meta=ds_meta.stats, repo=repo_path)

    # 重写prepare_images方法以直接处理图像
    from lerobot.utils.constants import OBS_IMAGES
    
    def custom_prepare_images(batch):
        """Apply SmolVLA preprocessing to the images, like resizing to 224x224 and padding to keep aspect ratio, and
        convert pixel range from [0.0, 1.0] to [-1.0, 1.0] as requested by SigLIP.
        """
        from lerobot.utils.constants import OBS_IMAGES
        image_features = [f"{OBS_IMAGES}.image", f"{OBS_IMAGES}.image2"]
        
        images = []
        img_masks = []
        present_img_keys = [key for key in image_features if key in batch]
        missing_img_keys = [key for key in image_features if key not in batch]

        if len(present_img_keys) == 0:
            raise ValueError(
                f"All image features are missing from the batch. At least one expected. (batch: {batch.keys()}) (image_features:{image_features})"
            )
        
        # 收集所有存在的图像
        for key in present_img_keys:
            img = batch[key]
            # 如果是5维张量，取最后一个时间步
            if img.ndim == 5:
                img = img[:, -1, :, :, :]
            
            if policy.config.resize_imgs_with_padding is not None:
                img = resize_with_pad(img, *policy.config.resize_imgs_with_padding, pad_value=0)

            # Normalize from range [0,1] to [-1,1] as expacted by siglip
            img = img * 2.0 - 1.0

            bsize = img.shape[0]
            device = img.device
            if f"{key}_padding_mask" in batch:
                mask = batch[f"{key}_padding_mask"].bool()
            else:
                mask = torch.ones(bsize, dtype=torch.bool, device=device)
            
            # 确保图像张量是4维的 [B, C, H, W]
            if img.ndim == 3:
                img = img.unsqueeze(0)  # 添加批次维度
                
            images.append(img)
            img_masks.append(mask)

        # Create image features not present in the batch
        # as fully 0 padded images.
        for num_empty_cameras in range(len(missing_img_keys)):
            if num_empty_cameras >= policy.config.empty_cameras:
                break
            # 创建与第一个图像相同尺寸的零图像
            if images:
                # 使用第一张图片的尺寸作为参考
                ref_img = images[0]
                img = torch.ones_like(ref_img) * -1
            else:
                # 如果没有图像，创建默认尺寸
                img = torch.ones(1, 3, 512, 512, dtype=batch[present_img_keys[0]].dtype, device=batch[present_img_keys[0]].device) * -1
            mask = torch.zeros_like(img_masks[0]) if img_masks else torch.zeros(1, dtype=torch.bool, device=img.device)
            images.append(img)
            img_masks.append(mask)
        
        # 由于当前TensorRT引擎是按照单图像输入构建的，我们只能传递第一张图像
        # 但这是临时解决方案，正确的做法是重新构建支持多图像输入的TensorRT引擎
        # 根据"[TensorRT多图像输入引擎构建与维度匹配规范]"，我们需要：
        # 1. 重新导出ONNX模型以支持多图像输入格式
        # 2. 重新构建TensorRT引擎以支持多图像输入
        first_image = images[0]  # 取第一张图像 [B, C, H, W]
        
        # 返回单图像和对应掩码，以适应当前TensorRT引擎的限制
        return [first_image], [img_masks[0]]

    # 将自定义方法绑定到策略实例
    policy.prepare_images = custom_prepare_images
    
    # 重写_get_action_chunk方法以确保使用自定义的prepare_images
    def custom_get_action_chunk(batch, noise=None):
        """获取动作块，重写此方法以确保使用我们的prepare_images方法"""
        from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK, OBS_STATE
        
        # 首先打印当前批次数据的形状信息，帮助调试
        print("Debug info:")
        for key, value in batch.items():
            if torch.is_tensor(value):
                print(f"  {key}: {value.shape}")
            else:
                print(f"  {key}: non-tensor type")
        
        # 准备图像 - 现在返回的是一个包含单个图像的列表和对应的掩码
        images_list, img_masks = policy.prepare_images(batch)
        
        # 获取语言token和mask
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        
        # 获取状态并确保维度正确
        state = batch[OBS_STATE]
        
        # 打印处理前的张量形状
        print(f"\nBefore processing:")
        for i, img_tensor in enumerate(images_list):
            print(f"  Images tensor {i}: {img_tensor.shape}")
        print(f"  State: {state.shape}")
        print(f"  Lang tokens: {lang_tokens.shape}")
        print(f"  Lang masks: {lang_masks.shape}")
        
        # 确保state维度正确 - 符合期望的[batch, 32]格式
        if state.ndim == 1:
            # 如果是 [32]，则扩展为 [1, 32]
            state = state.unsqueeze(0)
        elif state.ndim == 3:
            # 如果是 [1, 1, 32]，则压缩为 [1, 32]
            state = state.squeeze(1)
        elif state.ndim == 2 and state.shape[1] != 32:
            # 如果是 [batch, ?] 但第二维不是32，需要调整
            current_dim = state.shape[1]
            if current_dim < 32:
                # 填充到32维
                padding_size = 32 - current_dim
                zeros_padding = torch.zeros(state.shape[0], padding_size, dtype=state.dtype, device=state.device)
                state = torch.cat([state, zeros_padding], dim=1)
            elif current_dim > 32:
                # 截断到32维
                state = state[:, :32]
        
        # 处理语言张量维度 - 确保语言张量有合适的维度
        if lang_tokens.dim() == 2:
            # 如果是 [batch, seq_len]，保持
            pass
        elif lang_tokens.dim() == 1:
            # 如果是 [seq_len]，扩展为 [1, seq_len]
            lang_tokens = lang_tokens.unsqueeze(0)
        
        if lang_masks.dim() == 2:
            # 如果是 [batch, seq_len]，保持
            pass
        elif lang_masks.dim() == 1:
            # 如果是 [seq_len]，扩展为 [1, seq_len]
            lang_masks = lang_masks.unsqueeze(0)
        
        print(f"\nAfter processing:")
        for i, img_tensor in enumerate(images_list):
            print(f"  Processed images tensor {i}: {img_tensor.shape}")
        print(f"  Processed state: {state.shape}")
        print(f"  Processed lang tokens: {lang_tokens.shape}")
        print(f"  Processed lang masks: {lang_masks.shape}")
        
        # 现在调用模型采样动作
        # 注意：由于我们只传递了单个图像，模型内部可能需要特殊处理
        try:
            actions = policy.model.sample_actions(
                images=images_list,  # 传入图像张量的列表
                img_masks=img_masks,
                lang_tokens=lang_tokens,
                lang_masks=lang_masks,
                state=state,
                noise=noise
            )
        except RuntimeError as e:
            if "Tensors must have same number of dimensions" in str(e):
                print(f"Dimension mismatch error: {e}")
                # 这可能是因为模型期望多图像输入，但实际接收到单图像
                # 或者模型内部处理过程中的维度不匹配
                # 这种情况下，唯一正确的解决方案是重新构建支持多图像的TensorRT引擎
                raise e
            else:
                raise e
        
        # 反归一化动作
        actions = policy.unnormalize_outputs({"action": actions})["action"]
        return actions
    
    # 将自定义方法绑定到策略实例
    policy._get_action_chunk = custom_get_action_chunk

    batch = preprocessor(ds[0])

    try:
        out = policy.select_action(batch, noise=noise)
        print("--------------------------------------------------------------")
        print(f"Taken action is {out}")
        print("Successfully completed inference!")
        
        # 立即刷新输出缓冲区
        sys.stdout.flush()
        
    except Exception as e:
        print(f"Error during inference: {e}")
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
    finally:
        # 清理TensorRT资源
        if hasattr(policy, 'model'):
            if hasattr(policy.model, 'vision_module') and hasattr(policy.model.vision_module, 'cleanup'):
                policy.model.vision_module.cleanup()
            if hasattr(policy.model, 'llm_module') and hasattr(policy.model.llm_module, 'cleanup'):
                policy.model.llm_module.cleanup()
            if hasattr(policy.model, 'state_projector') and hasattr(policy.model.state_projector, 'cleanup'):
                policy.model.state_projector.cleanup()
            if hasattr(policy.model, 'action_in_projector') and hasattr(policy.model.action_in_projector, 'cleanup'):
                policy.model.action_in_projector.cleanup()
            if hasattr(policy.model, 'action_out_projector') and hasattr(policy.model.action_out_projector, 'cleanup'):
                policy.model.action_out_projector.cleanup()
            if hasattr(policy.model, 'time_in_projector') and hasattr(policy.model.time_in_projector, 'cleanup'):
                policy.model.time_in_projector.cleanup()
            if hasattr(policy.model, 'time_out_projector') and hasattr(policy.model.time_out_projector, 'cleanup'):
                policy.model.time_out_projector.cleanup()
        
        # 强制垃圾回收
        import gc
        del policy
        gc.collect()
        
        # 如果使用CUDA，清空缓存
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            
        # 显式清理CUDA上下文
        try:
            import pycuda.driver as cuda
            cuda.Context.pop()
        except:
            pass
            
        # 立即退出以避免段错误
        sys.exit(0)


if __name__ == "__main__":
    main()