import os
import sys
import json
import numpy as np
import torch
from pathlib import Path
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.factory import make_policy
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors
import tensorrt as trt
import math
from collections import deque
from typing import TypedDict
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from typing_extensions import Unpack
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.policies.smolvla.smolvlm_with_expert import SmolVLMWithExpertModel
from lerobot.policies.utils import (
    populate_queues,
)
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from lerobot.utils.utils import get_safe_dtype
import pycuda.driver as cuda
import pycuda.autoinit  # 自动管理 CUDA 上下文
import atexit
import time


# 抑制 CUDA 相关的部分警告和日志
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
# 禁用HuggingFace联网
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

sys.path.insert(0, '/home/wwh/work/hyf/ETARS-master/lerobot/src')

class SmolVLAInferencePipeline:
    """SmolVLA多引擎推理管道 - 专为Jetson Orin优化 (TensorRT 10.x)"""
    
    """Hybrid TRT + PyTorch pipeline"""

    def __init__(self, engine_dir="./trt_engines_final", policy=None):
        cuda.init()

        self.engine_dir = engine_dir
        self.policy = policy

        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.trt_logger)

        self.engines = {}
        self.contexts = {}

        engine_files = [
            "smolvlm_vision.engine",
            "smolvlm_text.engine",
            "smolvlm_expert_prefill.engine",
            "state_projector.engine",
            "action_out_projector.engine"
        ]

        for engine_file in engine_files:
            engine_path = os.path.join(engine_dir, engine_file)
            if os.path.exists(engine_path):
                name = engine_file.replace(".engine", "")
                engine = self.load_engine(engine_path)
                self.engines[name] = engine
                self.contexts[name] = engine.create_execution_context()
                print(f"✅ Loaded {engine_file}")
            else:
                print(f"⚠️ Missing {engine_file}")

        self.print_engine_info()
        atexit.register(self.cleanup)
    
    def run_inference(self, context, input_data_dict):
        """使用TensorRT 10.x API执行推理"""
        buffers = {}
        host_outputs = {}
        stream = None
        
        try:
            buffers, host_outputs, input_names, output_names = self.allocate_buffers(context, input_data_dict)
            
            stream = cuda.Stream()
            
            for name in input_names:
                input_data = input_data_dict[name]
                if not input_data.flags['C_CONTIGUOUS']:
                    input_data = np.ascontiguousarray(input_data)
                
                cuda.memcpy_htod_async(buffers[name], input_data, stream)
                context.set_tensor_address(name, buffers[name])
            
            for name in output_names:
                context.set_tensor_address(name, buffers[name])
            
            stream.synchronize()
            
            if not context.execute_async_v3(stream.handle):
                raise RuntimeError("TensorRT execution failed")
            
            stream.synchronize()
            
            outputs = {}
            for name in output_names:
                shape = context.get_tensor_shape(name)
                cuda.memcpy_dtoh_async(host_outputs[name], buffers[name], stream)
            
            stream.synchronize()
            
            for name in output_names:
                shape = context.get_tensor_shape(name)
                outputs[name] = host_outputs[name].reshape(shape)
            
            return outputs
            
        finally:
            if stream is not None:
                try:
                    stream.synchronize()
                except:
                    pass
            
            for buf in buffers.values():
                try:
                    buf.free()
                except:
                    pass

    def run_vision_encoder(self, image_input):
        """运行视觉编码器"""
        engine = self.engines.get('smolvlm_vision')
        if engine is None:
            raise RuntimeError("Vision encoder engine not loaded")
        context = self.contexts['smolvlm_vision']
        
        input_data = {"image": np.ascontiguousarray(image_input.astype(np.float32))}
        outputs = self.run_inference(context, input_data)
        
        # 尝试不同的输出名称
        if 'output_embeds' in outputs:
            return outputs['output_embeds']
        elif 'output' in outputs:
            return outputs['output']
        else:
            # 取第一个输出
            output_names = self.get_io_names(engine)[1]
            return outputs[output_names[0]]

    def run_text_encoder(self, text_input):
        """运行文本编码器"""
        engine = self.engines.get('smolvlm_text')
        if engine is None:
            raise RuntimeError("Text encoder engine not loaded")
        context = self.contexts['smolvlm_text']
        
        input_data = {"tokens": np.ascontiguousarray(text_input.astype(np.int64))}
        outputs = self.run_inference(context, input_data)
        
        if 'output_embeds' in outputs:
            return outputs['output_embeds']
        elif 'output' in outputs:
            return outputs['output']
        else:
            output_names = self.get_io_names(engine)[1]
            return outputs[output_names[0]]

    def run_state_projector(self, state_input):
        """运行状态投影器"""
        engine = self.engines.get('state_projector')
        if engine is None:
            raise RuntimeError("State projector engine not loaded")
        context = self.contexts['state_projector']
        
        input_data = {"state": np.ascontiguousarray(state_input.astype(np.float32))}
        outputs = self.run_inference(context, input_data)
        
        if 'linear' in outputs:
            return outputs['linear']
        elif 'output' in outputs:
            return outputs['output']
        else:
            output_names = self.get_io_names(engine)[1]
            return outputs[output_names[0]]

    def run_prefill_stage(self, combined_features):
        """运行prefill阶段 - 返回 (output_embeds, past_key_values)"""
        engine = self.engines.get('smolvlm_expert_prefill')
        if engine is None:
            raise RuntimeError("Prefill engine not loaded")
        context = self.contexts['smolvlm_expert_prefill']
        
        batch_size, seq_len, hidden_dim = combined_features.shape
        
        # 获取输入输出名称
        input_names, output_names = self.get_io_names(engine)
        print(f"  Prefill inputs: {input_names}")
        print(f"  Prefill outputs: {output_names}")
        
        # 准备输入
        attn_mask = np.ones((batch_size, seq_len, seq_len), dtype=np.bool_)
        pos_ids = np.arange(seq_len, dtype=np.int64).reshape(1, -1)
        pos_ids = np.repeat(pos_ids, batch_size, axis=0)
        
        input_data = {
            "vlm_embeds": np.ascontiguousarray(combined_features.astype(np.float32)),
            "attention_mask": np.ascontiguousarray(attn_mask),
            "position_ids": np.ascontiguousarray(pos_ids)
        }
        
        # 执行推理
        outputs = self.run_inference(context, input_data)
        
        # 提取 output embeddings
        if 'vlm_output_embeds' in outputs:
            output_embeds = outputs['vlm_output_embeds']
        elif 'output' in outputs:
            output_embeds = outputs['output']
        else:
            output_embeds = outputs[output_names[0]]
        
        # 提取 KV cache
        past_key_values = self._extract_kv_cache(outputs, output_names)
        
        return output_embeds, past_key_values

    def _extract_kv_cache(self, outputs, output_names):
        """从 TRT 输出中提取 KV cache，转换为 PyTorch 格式"""
        # 首先打印所有输出用于调试
        print(f"  Debug - Available outputs: {list(outputs.keys())}")
        
        # 检查是否有 past_key_values 输出
        if 'past_key_values' in outputs:
            pkv = outputs['past_key_values']
            print(f"  past_key_values type: {type(pkv)}, shape: {pkv.shape if hasattr(pkv, 'shape') else 'N/A'}")
            
            # 如果 past_key_values 是单个数组，可能需要解析
            # 根据 ONNX 导出，这应该是一个打包的元组
            # 暂时返回 None，等看到实际格式后再实现
            return None
        
        # 检查是否有分层的 key/value 输出
        kv_pairs = []
        for name in output_names:
            if 'key' in name.lower() or 'value' in name.lower():
                print(f"  Found KV output: {name} shape={outputs[name].shape}")
        
        return None

    def run_action_out_projector(self, action_features):
        """运行动作输出投影器"""
        engine = self.engines.get('action_out_projector')
        if engine is None:
            raise RuntimeError("Action projector engine not loaded")
        context = self.contexts['action_out_projector']
        
        input_names, output_names = self.get_io_names(engine)
        
        # 确保数据是连续的
        if not action_features.flags['C_CONTIGUOUS']:
            action_features = np.ascontiguousarray(action_features.astype(np.float32))
        else:
            action_features = action_features.astype(np.float32)
        
        input_data = {input_names[0]: action_features}
        outputs = self.run_inference(context, input_data)
        
        result = outputs[output_names[0]]
        return result

    def trt_infer_with_denoise(self, policy, batch, noise=None):
        """
        Hybrid inference:
        TRT: vision/text/state encoding + prefill (KV cache)
        PyTorch: denoise loop
        """
        device = next(policy.parameters()).device
        
        # ========= 1. 准备输入 =========
        images, img_masks = policy.prepare_images(batch)
        state = policy.prepare_state(batch)
        lang_tokens = batch["observation.language.tokens"]
        lang_masks = batch["observation.language.attention_mask"]
        
        # 转换为 numpy
        if len(images) > 0:
            image_input = images[0].cpu().numpy().astype(np.float32)
        else:
            # 如果没有图像，创建占位符
            image_input = np.zeros((1, 3, 224, 224), dtype=np.float32)
        
        text_input = lang_tokens.cpu().numpy().astype(np.int64)
        state_input = state.cpu().numpy().astype(np.float32)
        
        # ========= 2. TRT 编码 =========
        try:
            image_embeds = self.run_vision_encoder(image_input)
            text_embeds = self.run_text_encoder(text_input)
            state_embeds = self.run_state_projector(state_input)
        except Exception as e:
            print(f"⚠️ TRT encoding failed: {e}, falling back to PyTorch")
            return self._pytorch_fallback(policy, batch, noise)
        
        # 拼接
        state_embeds_seq = state_embeds.reshape(state_embeds.shape[0], 1, -1)
        combined_features = np.concatenate([
            image_embeds,
            text_embeds,
            state_embeds_seq
        ], axis=1)
        
        print(f"  Combined features shape: {combined_features.shape}")
        
        # ========= 3. TRT Prefill (暂时跳过，因为 KV cache 转换还未完成) =========
        # 先用 PyTorch 做 prefix，只验证编码部分
        print("  Using PyTorch for prefix (KV cache conversion WIP)")
        
        # ========= 4. PyTorch prefix (获取 KV cache) =========
        with torch.no_grad():
            prefix_embs, prefix_pad_masks, prefix_att_masks = \
                policy.model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state)
            
            prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
            prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
            
            _, past_key_values = policy.model.vlm_with_expert.forward(
                attention_mask=prefix_att_2d_masks,
                position_ids=prefix_position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, None],
                use_cache=True,
                fill_kv_cache=True,
            )
        
        # ========= 5. Denoise 循环 =========
        bsize = state.shape[0]
        chunk = policy.config.chunk_size
        act_dim = policy.config.max_action_dim
        
        if noise is None:
            x_t = torch.randn((bsize, chunk, act_dim), device=device)
        else:
            x_t = noise.to(device)
        
        num_steps = policy.config.num_steps
        dt = -1.0 / num_steps
        
        for step in range(num_steps):
            t = 1.0 + step * dt
            t_tensor = torch.full((bsize,), t, device=device)
            
            v_t = policy.model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=t_tensor,
            )
            
            x_t = x_t + dt * v_t
        
        actions = x_t[:, :, :policy.config.action_feature.shape[0]]
        return actions.cpu().numpy()

    def _pytorch_fallback(self, policy, batch, noise=None):
        """回退到纯 PyTorch 推理"""
        print("  Using pure PyTorch fallback")
        with torch.no_grad():
            actions = policy.predict_action_chunk(batch, noise=noise)
        return actions.cpu().numpy()

    def print_engine_info(self):
        """打印所有引擎的输入输出信息"""
        print("\n=== Engine Information ===")
        for name, engine in self.engines.items():
            print(f"\n[{name}]")
            for i in range(engine.num_io_tensors):
                tensor_name = engine.get_tensor_name(i)
                mode = engine.get_tensor_mode(tensor_name)
                dtype = engine.get_tensor_dtype(tensor_name)
                shape = engine.get_tensor_shape(tensor_name)
                mode_str = "INPUT" if mode == trt.TensorIOMode.INPUT else "OUTPUT"
                print(f"  {mode_str}: {tensor_name} shape={shape} dtype={dtype}")
        print("==========================\n")
    
    def load_engine(self, engine_path):
        """加载TensorRT引擎"""
        with open(engine_path, 'rb') as f:
            engine_data = f.read()
        engine = self.runtime.deserialize_cuda_engine(engine_data)
        return engine

    def get_io_names(self, engine):
        """获取引擎的输入输出张量名称"""
        input_names = []
        output_names = []
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                input_names.append(name)
            else:
                output_names.append(name)
        return input_names, output_names

    def allocate_buffers(self, context, input_data_dict):
        """为TensorRT 10.x分配GPU内存缓冲区"""
        engine = context.engine
        buffers = {}
        host_outputs = {}
        
        try:
            input_names, output_names = self.get_io_names(engine)
            
            # 设置输入形状
            for name in input_names:
                if name in input_data_dict:
                    input_data = input_data_dict[name]
                    if not input_data.flags['C_CONTIGUOUS']:
                        input_data = np.ascontiguousarray(input_data)
                        input_data_dict[name] = input_data
                    
                    if not context.set_input_shape(name, input_data.shape):
                        min_shape = engine.get_tensor_profile_shape(name, 0)[0]
                        opt_shape = engine.get_tensor_profile_shape(name, 0)[1]
                        max_shape = engine.get_tensor_profile_shape(name, 0)[2]
                        raise RuntimeError(
                            f"Failed to set input shape for '{name}': {input_data.shape}. "
                            f"Engine supports shapes in range {min_shape} -> {opt_shape} -> {max_shape}"
                        )
                else:
                    raise ValueError(f"Missing input tensor: {name}")
            
            # 分配输入内存
            for name in input_names:
                if name in input_data_dict:
                    input_data = input_data_dict[name]
                    buffers[name] = cuda.mem_alloc(input_data.nbytes)
            
            # 分配输出内存
            for name in output_names:
                shape = context.get_tensor_shape(name)
                dtype = engine.get_tensor_dtype(name)
                
                if any(dim <= 0 for dim in shape):
                    raise RuntimeError(f"Invalid output shape for '{name}': {shape}")
                
                size = trt.volume(shape) * dtype.itemsize
                buffers[name] = cuda.mem_alloc(size)
                host_outputs[name] = cuda.pagelocked_empty(trt.volume(shape), dtype=trt.nptype(dtype))
            
            return buffers, host_outputs, input_names, output_names
        
        except Exception as e:
            for buf in buffers.values():
                try:
                    buf.free()
                except:
                    pass
            raise

    def cleanup(self):
        try:
            for ctx in self.contexts.values():
                try:
                    pass
                except Exception as e:
                    print(f"Warning during context cleanup: {e}")
            
            self.contexts.clear()
            self.engines.clear()
            
            try:
                cuda.Context.synchronize()
            except:
                pass
            
        except Exception as e:
            print(f"Warning during cleanup: {e}")

# =========================
# SAFE CONFIG LOADER (FIX)
# =========================
def load_config_safe(model_path):
    config_path = Path(model_path) / "config.json"

    if not config_path.exists():
        raise FileNotFoundError(f"❌ config.json not found: {config_path}")

    with open(config_path, "r") as f:
        cfg = json.load(f)

    # 🔥 FIX: missing model_type
    if "model_type" not in cfg:
        print("⚠️ model_type missing → auto-fix to 'smolvlm'")
        cfg["model_type"] = "smolvlm"

        with open(config_path, "w") as f:
            json.dump(cfg, f, indent=2)

    return cfg


# =========================
# SAFE DATA BATCH BUILDER
# =========================
def build_batch_safe(raw_item, device="cuda"):
    batch = {}

    for k, v in raw_item.items():
        if torch.is_tensor(v):
            v = v.to(device)
        elif isinstance(v, np.ndarray):
            v = torch.from_numpy(v).to(device)

        if torch.is_tensor(v):
            if v.ndim == 3 and "image" in k:
                v = v.unsqueeze(0).float()
            elif v.ndim == 1:
                v = v.unsqueeze(0)

        batch[k] = v

    return batch

def create_sinusoidal_pos_embedding(
    time: torch.tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction

    # Compute the outer product
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    pos_emb = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)
    return pos_emb


def make_att_2d_masks(pad_masks, att_masks):
    """Copied from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` int[B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: int32[B, N] mask that's 1 where previous tokens cannot depend on
        it and 0 where it shares the same attention mask as the previous token.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    att_2d_masks = att_2d_masks & pad_2d_masks
    return att_2d_masks


def resize_with_pad(img, width, height, pad_value=-1):
    # assume no-op when width height fits already
    if img.ndim != 4:
        raise ValueError(f"(b,c,h,w) expected, but {img.shape}")

    cur_height, cur_width = img.shape[2:]

    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized_img = F.interpolate(
        img, size=(resized_height, resized_width), mode="bilinear", align_corners=False
    )

    pad_height = max(0, int(height - resized_height))
    pad_width = max(0, int(width - resized_width))

    # pad on left and top of image
    padded_img = F.pad(resized_img, (pad_width, 0, pad_height, 0), value=pad_value)
    return padded_img


def pad_vector(vector, new_dim):
    """Can be (batch_size x sequence_length x features_dimension)
    or (batch_size x features_dimension)
    """
    if vector.shape[-1] == new_dim:
        return vector
    shape = list(vector.shape)
    current_dim = shape[-1]
    shape[-1] = new_dim
    new_vector = torch.zeros(*shape, dtype=vector.dtype, device=vector.device)
    new_vector[..., :current_dim] = vector
    return new_vector


def normalize(x, min_val, max_val):
    return (x - min_val) / (max_val - min_val)


def unnormalize(x, min_val, max_val):
    return x * (max_val - min_val) + min_val


def safe_arcsin(value):
    # This ensures that the input stays within
    # [−1,1] to avoid invalid values for arcsin
    return torch.arcsin(torch.clamp(value, -1.0, 1.0))


def aloha_gripper_to_angular(value):
    # Aloha transforms the gripper positions into a linear space. The following code
    # reverses this transformation to be consistent with smolvla which is pretrained in
    # angular space.
    #
    # These values are coming from the Aloha code:
    # PUPPET_GRIPPER_POSITION_OPEN, PUPPET_GRIPPER_POSITION_CLOSED
    value = unnormalize(value, min_val=0.01844, max_val=0.05800)

    # This is the inverse of the angular to linear transformation inside the Interbotix code.
    def linear_to_radian(linear_position, arm_length, horn_radius):
        value = (horn_radius**2 + linear_position**2 - arm_length**2) / (2 * horn_radius * linear_position)
        return safe_arcsin(value)

    # The constants are taken from the Interbotix code.
    value = linear_to_radian(value, arm_length=0.036, horn_radius=0.022)

    # Normalize to [0, 1].
    # The values 0.4 and 1.5 were measured on an actual Trossen robot.
    return normalize(value, min_val=0.4, max_val=1.5)


def aloha_gripper_from_angular(value):
    # Convert from the gripper position used by smolvla to the gripper position that is used by Aloha.
    # Note that the units are still angular but the range is different.

    # The values 0.4 and 1.5 were measured on an actual Trossen robot.
    value = unnormalize(value, min_val=0.4, max_val=1.5)

    # These values are coming from the Aloha code:
    # PUPPET_GRIPPER_JOINT_OPEN, PUPPET_GRIPPER_JOINT_CLOSE
    return normalize(value, min_val=-0.6213, max_val=1.4910)


def aloha_gripper_from_angular_inv(value):
    # Directly inverts the gripper_from_angular function.
    value = unnormalize(value, min_val=-0.6213, max_val=1.4910)
    return normalize(value, min_val=0.4, max_val=1.5)


def run_prefill_stage(self, combined_features):
    """返回 (output_embeds, past_key_values)"""
    engine = self.engines['smolvlm_expert_prefill']
    context = self.contexts['smolvlm_expert_prefill']
    
    batch_size, seq_len, hidden_dim = combined_features.shape
    
    # 获取输入输出名称
    input_names, output_names = self.get_io_names(engine)
    print(f"  Prefill inputs: {input_names}")
    print(f"  Prefill outputs: {output_names}")
    
    # 准备输入
    attn_mask = np.ones((batch_size, seq_len, seq_len), dtype=np.bool_)
    pos_ids = np.arange(seq_len, dtype=np.int64).reshape(1, -1)
    pos_ids = np.repeat(pos_ids, batch_size, axis=0)
    
    input_data = {
        "vlm_embeds": np.ascontiguousarray(combined_features.astype(np.float32)),
        "attention_mask": np.ascontiguousarray(attn_mask),
        "position_ids": np.ascontiguousarray(pos_ids)
    }
    
    # 执行推理
    outputs = self.run_inference(context, input_data)
    
    # 🔑 关键：提取 KV cache
    # 根据你的导出代码，输出顺序是 [output, past_key_values]
    output_embeds = outputs['output']  # 或 outputs[output_names[0]]
    
    # KV cache 需要转换回 PyTorch 格式
    past_key_values = self.convert_trt_kv_to_pytorch(outputs, output_names)
    
    return output_embeds, past_key_values

def convert_trt_kv_to_pytorch(self, outputs, output_names):
    """将 TRT 输出的 KV cache 转换为 PyTorch 格式"""
    # 假设 past_key_values 是 tuple of tuples
    # 格式: ((key_layer0, value_layer0), (key_layer1, value_layer1), ...)
    
    # 首先找出所有 KV 相关的输出
    kv_outputs = {}
    for name in output_names:
        if 'past_key' in name.lower() or 'past_value' in name.lower():
            kv_outputs[name] = outputs[name]
    
    # 按层组织
    num_layers = len([n for n in kv_outputs.keys() if 'key' in n])
    past_key_values = []
    
    for layer_idx in range(num_layers):
        key_name = f"past_key_values.{layer_idx}.key"
        value_name = f"past_key_values.{layer_idx}.value"
        
        if key_name in kv_outputs and value_name in kv_outputs:
            # 转换为 torch tensor
            key_tensor = torch.from_numpy(kv_outputs[key_name])
            value_tensor = torch.from_numpy(kv_outputs[value_name])
            past_key_values.append((key_tensor, value_tensor))
    
    # 如果没有独立的 key/value 输出，可能 past_key_values 是单个输出
    if not past_key_values and 'past_key_values' in outputs:
        # 需要解析这个复合输出
        past_key_values = self.parse_composite_kv(outputs['past_key_values'])
    
    return tuple(past_key_values) if past_key_values else None


class ActionSelectKwargs(TypedDict, total=False):
    inference_delay: int | None
    prev_chunk_left_over: Tensor | None
    execution_horizon: int | None



class SmolVLAPolicy(PreTrainedPolicy):
    """Wrapper class around VLAFlowMatching model to train and run inference within LeRobot."""

    config_class = SmolVLAConfig
    name = "smolvla"

    def __init__(
        self,
        config: SmolVLAConfig,
        **kwargs,
    ):
        """
        Args:
            config: Policy configuration class instance or None, in which case the default instantiation of
                    the configuration class is used.
        """

        super().__init__(config)
        config.validate_features()
        self.config = config
        self.init_rtc_processor()
        self.model = VLAFlowMatching(config, rtc_processor=self.rtc_processor)
        self.reset()

    def reset(self):
        """This should be called whenever the environment is reset."""
        self._queues = {
            ACTION: deque(maxlen=self.config.n_action_steps),
        }

    def init_rtc_processor(self):
        """Initialize RTC processor if RTC is enabled in config."""
        self.rtc_processor = None

        # Lets create processor if the config provided
        # If RTC is not enabled - we still can track the denoising data
        if self.config.rtc_config is not None:
            self.rtc_processor = RTCProcessor(self.config.rtc_config)

            # In case of calling init_rtc_processor after the model is created
            # We need to set the rtc_processor to the model
            # During the normal initialization process the model is not created yet
            model_value = getattr(self, "model", None)
            if model_value is not None:
                model_value.rtc_processor = self.rtc_processor

    def get_optim_params(self) -> dict:
        return self.parameters()

    def _get_action_chunk(
        self, batch: dict[str, Tensor], noise: Tensor | None = None, **kwargs: Unpack[ActionSelectKwargs]
    ) -> Tensor:
        # TODO: Check if this for loop is needed.
        # Context: In fact, self.queues contains only ACTION field, and in inference, we don't have action in the batch
        # In the case of offline inference, we have the action in the batch
        # that why without the k != ACTION check, it will raise an error because we are trying to stack
        # on an empty container.
        for k in batch:
            if k in self._queues and k != ACTION:
                batch[k] = torch.stack(list(self._queues[k]), dim=1)

        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens = batch[f"{OBS_LANGUAGE_TOKENS}"]
        lang_masks = batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]

        actions = self.model.sample_actions(
            images, img_masks, lang_tokens, lang_masks, state, noise=noise, **kwargs
        )

        # Unpad actions
        original_action_dim = self.config.action_feature.shape[0]
        actions = actions[:, :, :original_action_dim]

        if self.config.adapt_to_pi_aloha:
            actions = self._pi_aloha_encode_actions(actions)

        return actions

    def _prepare_batch(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])

        return batch

    @torch.no_grad()
    def predict_action_chunk(
        self, batch: dict[str, Tensor], noise: Tensor | None = None, **kwargs: Unpack[ActionSelectKwargs]
    ) -> Tensor:
        self.eval()

        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])

        actions = self._get_action_chunk(batch, noise, **kwargs)
        return actions

    @torch.no_grad()
    def select_action(
        self, batch: dict[str, Tensor], noise: Tensor | None = None, **kwargs: Unpack[ActionSelectKwargs]
    ) -> Tensor:
        """Select a single action given environment observations.

        This method wraps `select_actions` in order to return one action at a time for execution in the
        environment. It works by managing the actions in a queue and only calling `select_actions` when the
        queue is empty.
        """

        assert not self._rtc_enabled(), (
            "RTC is not supported for select_action, use it with predict_action_chunk"
        )

        self.eval()
        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])

        if self._check_get_actions_condition():
            actions = self._get_action_chunk(batch, noise)

            # `self.predict_action_chunk` returns a (batch_size, n_action_steps, action_dim) tensor, but the queue
            # effectively has shape (n_action_steps, batch_size, *), hence the transpose.
            self._queues[ACTION].extend(actions.transpose(0, 1)[: self.config.n_action_steps])

        return self._queues[ACTION].popleft()

    def _check_get_actions_condition(self) -> bool:
        return len(self._queues[ACTION]) == 0

    def _rtc_enabled(self) -> bool:
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def forward(
        self, batch: dict[str, Tensor], noise=None, time=None, reduction: str = "mean"
    ) -> dict[str, Tensor]:
        """Do a full training forward pass to compute the loss.

        Args:
            batch: Training batch containing observations and actions.
            noise: Optional noise tensor for flow matching.
            time: Optional time tensor for flow matching.
            reduction: How to reduce the loss. Options:
                - "mean": Return scalar mean loss (default, backward compatible)
                - "none": Return per-sample losses of shape (batch_size,) for RA-BC weighting
        """
        if self.config.adapt_to_pi_aloha:
            batch[OBS_STATE] = self._pi_aloha_decode_state(batch[OBS_STATE])
            batch[ACTION] = self._pi_aloha_encode_actions_inv(batch[ACTION])

        images, img_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        lang_tokens = batch[f"{OBS_LANGUAGE_TOKENS}"]
        lang_masks = batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]
        actions = self.prepare_action(batch)
        actions_is_pad = batch.get("actions_id_pad")
        loss_dict = {}
        losses = self.model.forward(images, img_masks, lang_tokens, lang_masks, state, actions, noise, time)
        loss_dict["losses_after_forward"] = losses.clone()

        if actions_is_pad is not None:
            in_episode_bound = ~actions_is_pad
            losses = losses * in_episode_bound.unsqueeze(-1)
            loss_dict["losses_after_in_ep_bound"] = losses.clone()

        # Remove padding
        losses = losses[:, :, : self.config.max_action_dim]
        loss_dict["losses_after_rm_padding"] = losses.clone()

        if reduction == "none":
            # Return per-sample losses (B,) by averaging over time and action dims
            per_sample_loss = losses.mean(dim=(1, 2))
            loss_dict["loss"] = per_sample_loss.mean().item()
            return per_sample_loss, loss_dict
        else:
            # Default: return scalar mean loss
            loss = losses.mean()
            loss_dict["loss"] = loss.item()
            return loss, loss_dict

    def prepare_images(self, batch):
        """Apply SmolVLA preprocessing to the images, like resizing to 224x224 and padding to keep aspect ratio, and
        convert pixel range from [0.0, 1.0] to [-1.0, 1.0] as requested by SigLIP.
        """
        images = []
        img_masks = []
        present_img_keys = [key for key in self.config.image_features if key in batch]
        missing_img_keys = [key for key in self.config.image_features if key not in batch]

        if len(present_img_keys) == 0:
            raise ValueError(
                f"All image features are missing from the batch. At least one expected. (batch: {batch.keys()}) (image_features:{self.config.image_features})"
            )
        # Preprocess image features present in the batch
        for key in present_img_keys:
            img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]
            if self.config.resize_imgs_with_padding is not None:
                img = resize_with_pad(img, *self.config.resize_imgs_with_padding, pad_value=0)

            # Normalize from range [0,1] to [-1,1] as expacted by siglip
            img = img * 2.0 - 1.0

            bsize = img.shape[0]
            device = img.device
            if f"{key}_padding_mask" in batch:
                mask = batch[f"{key}_padding_mask"].bool()
            else:
                mask = torch.ones(bsize, dtype=torch.bool, device=device)
            images.append(img)
            img_masks.append(mask)

        # Create image features not present in the batch
        # as fully 0 padded images.
        for num_empty_cameras in range(len(missing_img_keys)):
            if num_empty_cameras >= self.config.empty_cameras:
                break
            img = torch.ones_like(img) * -1
            mask = torch.zeros_like(mask)
            images.append(img)
            img_masks.append(mask)
        return images, img_masks

    def _pi_aloha_decode_state(self, state):
        # Flip the joints.
        for motor_idx in [1, 2, 8, 9]:
            state[:, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            state[:, motor_idx] = aloha_gripper_to_angular(state[:, motor_idx])
        return state

    def _pi_aloha_encode_actions(self, actions):
        # Flip the joints.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular(actions[:, :, motor_idx])
        return actions

    def _pi_aloha_encode_actions_inv(self, actions):
        # Flip the joints again.
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        # Reverse the gripper transformation that is being applied by the Aloha runtime.
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular_inv(actions[:, :, motor_idx])
        return actions

    def prepare_state(self, batch):
        """Pad state"""
        state = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]
        state = pad_vector(state, self.config.max_state_dim)
        return state

    def prepare_action(self, batch):
        """Pad action"""
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)
        return actions


def pad_tensor(tensor, max_len, pad_value=0):
    """
    Efficiently pads a tensor along sequence dimension to match max_len.

    Args:
        tensor (torch.Tensor): Shape (B, L, ...) or (B, L).
        max_len (int): Fixed sequence length.
        pad_value (int/float): Value for padding.

    Returns:
        torch.Tensor: Shape (B, max_len, ...) or (B, max_len).
    """
    b, d = tensor.shape[:2]

    # Create a padded tensor of max_len and copy the existing values
    padded_tensor = torch.full(
        (b, max_len, *tensor.shape[2:]), pad_value, dtype=tensor.dtype, device=tensor.device
    )
    padded_tensor[:, :d] = tensor  # Efficient in-place copy

    return padded_tensor


class VLAFlowMatching(nn.Module):
    """
    SmolVLA

    [Paper]()

    Designed by Hugging Face.
    ┌──────────────────────────────┐
    │                 actions      │
    │                    ▲         │
    │ ┌─────────┐      ┌─|────┐    │
    │ |         │────► │      │    │
    │ |         │ kv   │      │    │
    │ |         │────► │Action│    │
    │ |   VLM   │cache │Expert│    |
    │ │         │────► |      │    │
    │ │         │      │      │    │
    │ └▲──▲───▲─┘      └───▲──┘    |
    │  │  |   |            │       |
    │  |  |   |          noise     │
    │  │  │ state                  │
    │  │ language tokens           │
    │  image(s)                    │
    └──────────────────────────────┘
    """

    def __init__(self, config: SmolVLAConfig, rtc_processor: RTCProcessor | None = None):
        super().__init__()
        self.config = config

        self.vlm_with_expert = SmolVLMWithExpertModel(
            model_id=self.config.vlm_model_name,
            freeze_vision_encoder=self.config.freeze_vision_encoder,
            train_expert_only=self.config.train_expert_only,
            load_vlm_weights=self.config.load_vlm_weights,
            attention_mode=self.config.attention_mode,
            num_expert_layers=self.config.num_expert_layers,
            num_vlm_layers=self.config.num_vlm_layers,
            self_attn_every_n_layers=self.config.self_attn_every_n_layers,
            expert_width_multiplier=self.config.expert_width_multiplier,
            device=self.config.device if self.config.device is not None else "auto",
        )
        self.state_proj = nn.Linear(
            self.config.max_state_dim, self.vlm_with_expert.config.text_config.hidden_size
        )
        self.action_in_proj = nn.Linear(self.config.max_action_dim, self.vlm_with_expert.expert_hidden_size)
        self.action_out_proj = nn.Linear(self.vlm_with_expert.expert_hidden_size, self.config.max_action_dim)

        self.action_time_mlp_in = nn.Linear(
            self.vlm_with_expert.expert_hidden_size * 2, self.vlm_with_expert.expert_hidden_size
        )
        self.action_time_mlp_out = nn.Linear(
            self.vlm_with_expert.expert_hidden_size, self.vlm_with_expert.expert_hidden_size
        )

        self.set_requires_grad()
        self.fake_image_token = self.vlm_with_expert.processor.tokenizer.fake_image_token_id
        self.global_image_token = self.vlm_with_expert.processor.tokenizer.global_image_token_id
        self.global_image_start_token = torch.tensor(
            [self.fake_image_token, self.global_image_token], dtype=torch.long
        )

        self.add_image_special_tokens = self.config.add_image_special_tokens
        self.image_end_token = torch.tensor([self.fake_image_token], dtype=torch.long)
        self.prefix_length = self.config.prefix_length
        self.rtc_processor = rtc_processor

    def _rtc_enabled(self):
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def set_requires_grad(self):
        for params in self.state_proj.parameters():
            params.requires_grad = self.config.train_state_proj

    def sample_noise(self, shape, device):
        noise = torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )
        return noise

    def sample_time(self, bsize, device):
        beta_dist = torch.distributions.Beta(concentration1=1.5, concentration0=1.0)
        time_beta = beta_dist.sample((bsize,)).to(device=device, dtype=torch.float32)
        time = time_beta * 0.999 + 0.001
        return time

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks, state: torch.Tensor = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for SmolVLM transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []
        for _img_idx, (
            img,
            img_mask,
        ) in enumerate(zip(images, img_masks, strict=False)):
            if self.add_image_special_tokens:
                image_start_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.global_image_start_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_start_mask = torch.ones_like(
                    image_start_token[:, :, 0], dtype=torch.bool, device=image_start_token.device
                )
                att_masks += [0] * (image_start_mask.shape[-1])
                embs.append(image_start_token)
                pad_masks.append(image_start_mask)

            img_emb = self.vlm_with_expert.embed_image(img)
            img_emb = img_emb

            # Normalize image embeddings
            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)

            bsize, num_img_embs = img_emb.shape[:2]
            img_mask = img_mask[:, None].expand(bsize, num_img_embs)

            embs.append(img_emb)
            pad_masks.append(img_mask)

            att_masks += [0] * (num_img_embs)
            if self.add_image_special_tokens:
                image_end_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.image_end_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_end_mask = torch.ones_like(
                    image_end_token[:, :, 0], dtype=torch.bool, device=image_end_token.device
                )
                embs.append(image_end_token)
                pad_masks.append(image_end_mask)
                att_masks += [0] * (image_end_mask.shape[1])
        lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)
        # Normalize language embeddings
        lang_emb_dim = lang_emb.shape[-1]
        lang_emb = lang_emb * math.sqrt(lang_emb_dim)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        state_emb = self.state_proj(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
        embs.append(state_emb)
        bsize = state_emb.shape[0]
        device = state_emb.device

        states_seq_len = state_emb.shape[1]
        state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)

        # Set attention masks so that image and language inputs do not attend to state or actions
        att_masks += [1] * (states_seq_len)
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :]

        seq_len = pad_masks.shape[1]
        if seq_len < self.prefix_length:
            embs = pad_tensor(embs, self.prefix_length, pad_value=0)
            pad_masks = pad_tensor(pad_masks, self.prefix_length, pad_value=0)
            att_masks = pad_tensor(att_masks, self.prefix_length, pad_value=0)

        att_masks = att_masks.expand(bsize, -1)

        return embs, pad_masks, att_masks

    def embed_suffix(self, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        # Fuse timestep + action information using an MLP
        action_emb = self.action_in_proj(noisy_actions)
        device = action_emb.device
        bsize = action_emb.shape[0]
        dtype = action_emb.dtype
        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.vlm_with_expert.expert_hidden_size,
            self.config.min_period,
            self.config.max_period,
            device=device,
        )
        time_emb = time_emb.type(dtype=dtype)

        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)

        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)  # swish == silu
        action_time_emb = self.action_time_mlp_out(action_time_emb)

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] * self.config.chunk_size
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att_masks

    def forward(
        self, images, img_masks, lang_tokens, lang_masks, state, actions, noise=None, time=None
    ) -> Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, time)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        (_, suffix_out), _ = self.vlm_with_expert.forward(
            attention_mask=att_2d_masks,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            fill_kv_cache=False,
        )
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        # Original openpi code, upcast attention output
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        losses = F.mse_loss(u_t, v_t, reduction="none")
        return losses

    def sample_actions(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        state,
        noise=None,
        **kwargs: Unpack[ActionSelectKwargs],
    ) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = state.shape[0]
        device = state.device

        if noise is None:
            actions_shape = (bsize, self.config.chunk_size, self.config.max_action_dim)
            noise = self.sample_noise(actions_shape, device)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        # Compute image and language key value cache
        _, past_key_values = self.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.config.use_cache,
            fill_kv_cache=True,
        )
        num_steps = self.config.num_steps
        dt = -1.0 / num_steps

        x_t = noise
        for step in range(num_steps):
            time = 1.0 + step * dt
            time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(bsize)

            def denoise_step_partial_call(input_x_t, current_timestep=time_tensor):
                return self.denoise_step(
                    x_t=input_x_t,
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=past_key_values,
                    timestep=current_timestep,
                )

            if self._rtc_enabled():
                inference_delay = kwargs.get("inference_delay")
                prev_chunk_left_over = kwargs.get("prev_chunk_left_over")
                execution_horizon = kwargs.get("execution_horizon")

                v_t = self.rtc_processor.denoise_step(
                    x_t=x_t,
                    prev_chunk_left_over=prev_chunk_left_over,
                    inference_delay=inference_delay,
                    time=time,
                    original_denoise_step_partial=denoise_step_partial_call,
                    execution_horizon=execution_horizon,
                )
            else:
                v_t = denoise_step_partial_call(x_t)

            x_t = x_t + dt * v_t

            if self.rtc_processor is not None and self.rtc_processor.is_debug_enabled():
                self.rtc_processor.track(time=time, x_t=x_t, v_t=v_t)

        return x_t

    def denoise_step(
        self,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        outputs_embeds, _ = self.vlm_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=self.config.use_cache,
            fill_kv_cache=False,
        )
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.chunk_size :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return v_t


# =========================
# TENSORRT INFERENCE WRAPPER
# =========================
class SmolVLATRTWrapper:
    def __init__(self, engine_dir, policy):
        self.policy = policy
        self.trt_runner = SmolVLAInferencePipeline(
            engine_dir,
            policy=policy
        )

    def predict_action_chunk(self, batch, noise=None):
        trt_out = self.trt_runner.trt_infer_with_denoise(
            self.policy,
            batch,
            noise=noise   # ✅ FIX
        )
        return torch.from_numpy(trt_out)


# =========================
# CLEAN COMPARISON
# =========================
def run_compare(policy, batch, trt_wrapper):
    print("\n=== TRT vs Torch ===")

    device = next(policy.parameters()).device

    noise = torch.randn(
        1,
        policy.config.chunk_size,
        policy.config.max_action_dim,
        device=device
    )

    # Torch
    with torch.inference_mode():
        torch_out = policy.predict_action_chunk(batch, noise=noise)

    torch_out = torch_out.cpu().numpy()

    # TRT
    trt_out = trt_wrapper.predict_action_chunk(batch, noise=noise)

    # Align
    min_t = min(torch_out.shape[1], trt_out.shape[1])
    t1 = torch_out[:, :min_t]
    t2 = trt_out[:, :min_t]

    diff = np.abs(t1 - t2)

    print(f"MSE: {np.mean(diff**2):.6f}")
    print(f"MAE: {np.mean(diff):.6f}")
    print(f"Cos: {np.sum(t1*t2)/(np.linalg.norm(t1)*np.linalg.norm(t2)+1e-8):.6f}")

    return torch_out, trt_out


def sanitize_smolvla_config(cfg_dict):
    """
    只保留 SmolVLAConfig 支持的字段，避免 draccus decode 报错
    """
    allowed_fields = set(SmolVLAConfig.__dataclass_fields__.keys())
    
    cleaned = {}
    for k, v in cfg_dict.items():
        if k in allowed_fields:
            cleaned[k] = v
        else:
            print(f"⚠️ drop unsupported config field: {k}")
    
    return cleaned


# =========================
# FIXED MAIN ENTRY POINT
# =========================
def main(args):
    print("🚀 ENTER MAIN FUNCTION")

    print(f"📋 Args: {vars(args)}")
    print(f"\n[MODE] {args.inference_mode}")

    # cfg_dict = load_config_safe(args.model_path)

    # print(cfg_dict.keys())
    # # 删除 HF/不兼容字段
    # cfg_dict.pop("model_type", None)
    # cfg_dict.pop("device", None)

    # # 先取出 feature
    # input_features_cfg = cfg_dict.pop("input_features")
    # output_features_cfg = cfg_dict.pop("output_features")

    # # 构建 config
    # config = SmolVLAConfig(**cfg_dict)
    cfg_dict = load_config_safe(args.model_path)

    # 只保留合法字段（关键）
    ALLOWED_KEYS = set(SmolVLAConfig.__dataclass_fields__.keys())
    cfg_dict = {k: v for k, v in cfg_dict.items() if k in ALLOWED_KEYS}

    input_features_cfg = cfg_dict.pop("input_features")
    output_features_cfg = cfg_dict.pop("output_features")

    config = SmolVLAConfig(**cfg_dict)
    
    from lerobot.configs.types import PolicyFeature, FeatureType

    def convert_features(feature_dict):
        converted = {}

        for key, value in feature_dict.items():
            converted[key] = PolicyFeature(
                type=FeatureType[value["type"]],
                shape=tuple(value["shape"])
            )

        return converted

    # 恢复 feature
    config.input_features = convert_features(input_features_cfg)
    config.output_features = convert_features(output_features_cfg)

    # 本地 VLM
    config.vlm_model_name = "/home/wwh/work/hyf/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/7b375e1b73b11138ff12fe22c8f2822d8fe03467"

    print("\n=== CONFIG FEATURES ===")
    for k, v in config.input_features.items():
        print(k, type(v), v.type, v.shape)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------
    # dataset
    # -------------------------
    ds_meta = LeRobotDatasetMetadata(repo_id="", root=args.dataset_path)

        # 打印数据集信息
    print(f"\n📊 Dataset Info:")
    print(f"   Action shape in dataset: {ds_meta.features['action']['shape'] if isinstance(ds_meta.features['action'], dict) else 'unknown'}")
    if "action" in ds_meta.stats:
        print(f"   Action mean: {ds_meta.stats['action']['mean'][:5]}...")  # 只显示前5个
        print(f"   Action std: {ds_meta.stats['action']['std'][:5]}...")
    
    # 特征名称映射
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

    # 加载指定episode的数据
    print("\n🔄 Loading dataset...")
    ds = LeRobotDataset(
        repo_id="",
        root=args.dataset_path,
        episodes=[args.episode_idx],
        video_backend="pyav"
    )

    raw_item = ds[args.frame_idx]

    # -------------------------
    # Batch rename helper
    # -------------------------
    def standardize_batch(batch):
        rename_map = {
            "observation.images.front": "observation.images.camera1",
            "observation.images.left": "observation.images.camera2",
            "observation.images.right": "observation.images.camera3",
        }
        for old_key, new_key in rename_map.items():
            if old_key in batch:
                batch[new_key] = batch.pop(old_key)
        return batch


    # -------------------------
    # policy
    # -------------------------
    # policy = make_policy(cfg=config, ds_meta=ds_meta).to(device).eval()
    policy_cls = SmolVLAPolicy

    policy = policy_cls.from_pretrained(
        args.model_path,   # 🔥 指向本地
        config=config,
    ).to(device).eval()
    preprocessor, _ = make_pre_post_processors(config, dataset_stats=ds_meta.stats)

    batch = preprocessor(raw_item)
    batch = standardize_batch(batch)    # 🔥 Rename keys to match policy
    batch = build_batch_safe(batch, device=device)

    print("✅ Batch ready")

    # -------------------------
    # TRT
    # -------------------------
    trt_wrapper = SmolVLATRTWrapper(
    args.engine_dir,
    policy   # ✅ 必须传
)

    # -------------------------
    # RUN
    # -------------------------
    torch_out, trt_out = run_compare(policy, batch, trt_wrapper)

    print("\n✅ DONE")


# =========================
# CLI
# =========================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--engine-dir", type=str, required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--dataset-path", type=str, required=True)

    parser.add_argument("--inference-mode", type=str, default="compare")
    parser.add_argument("--episode-idx", type=int, default=0)
    parser.add_argument("--frame-idx", type=int, default=0)

    args = parser.parse_args()

    main(args)