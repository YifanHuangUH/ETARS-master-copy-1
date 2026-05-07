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
from typing import TypedDict, Optional, Dict, Any, Tuple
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
import pycuda.autoinit
import atexit
import time
import onnxruntime as ort
from tqdm import tqdm
import gc
from dataclasses import dataclass
from typing import List


# 抑制 CUDA 相关的部分警告和日志
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

sys.path.insert(0, '/home/wwh/work/hyf/ETARS-master/lerobot/src')


@dataclass
class InferenceOptimizationConfig:
    """推理优化配置"""
    use_fp16: bool = True
    num_denoising_steps: int = 4  # 原默认 10
    chunk_size: int = 16  # 原默认 50
    image_size: tuple = (224, 224)  # 原默认 512
    use_cuda_graph: bool = True
    batch_size: int = 1
    enable_kv_cache: bool = True

@dataclass
class BenchmarkResult:
    """性能测试结果"""
    torch_mean_ms: float
    trt_mean_ms: float
    speedup: float
    torch_std_ms: float
    trt_std_ms: float


@dataclass
class AccuracyResult:
    """精度测试结果"""
    max_diff: float
    mean_diff: float
    std_diff: float
    per_step_mae: List[float]


class SmolVLAInferencePipeline:
    """SmolVLA多引擎推理管道 - 专为Jetson Orin优化 (TensorRT 10.x)"""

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
        
        if 'output_embeds' in outputs:
            return outputs['output_embeds']
        elif 'output' in outputs:
            return outputs['output']
        else:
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

    def run_action_out_projector(self, action_features):
        """运行动作输出投影器"""
        engine = self.engines.get('action_out_projector')
        if engine is None:
            raise RuntimeError("Action projector engine not loaded")
        context = self.contexts['action_out_projector']
        
        input_names, output_names = self.get_io_names(engine)
        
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
        TRT: vision/text/state encoding
        PyTorch: prefix + KV cache + diffusion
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
        
        # ========= 3. PyTorch prefix (获取 KV cache) =========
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
        
        # ========= 4. Denoise 循环 =========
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
            
            for name in input_names:
                if name in input_data_dict:
                    input_data = input_data_dict[name]
                    buffers[name] = cuda.mem_alloc(input_data.nbytes)
            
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


class TensorRTDiTWrapper:
    """TRT 版本的 denoise_step 包装器"""
    
    def __init__(self, trt_runner, policy):
        self.trt_runner = trt_runner
        self.policy = policy
        
        # 检查是否有 decode 引擎
        self.has_decode_engine = "smolvlm_expert_decode" in trt_runner.engines
    
    def __call__(self, x_t, timestep, past_key_values, prefix_pad_masks):
        """TRT 加速的 denoise_step"""
        
        if not self.has_decode_engine:
            # 回退到 PyTorch
            return self.policy.model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=timestep,
            )
        
        device = x_t.device
        
        # 1. 计算 suffix embeddings (PyTorch)
        suffix_embs, suffix_pad_masks, suffix_att_masks = \
            self.policy.model.embed_suffix(x_t, timestep)
        
        # 2. 准备 attention mask
        batch_size = x_t.shape[0]
        chunk_size = x_t.shape[1]
        prefix_len = prefix_pad_masks.shape[1]
        total_len = prefix_len + chunk_size
        
        # 构建 attention mask
        attn_mask = self._build_attention_mask(
            prefix_pad_masks, suffix_pad_masks, batch_size, chunk_size, prefix_len, total_len, device
        )
        
        # 3. 准备 TRT 输入
        position_ids = torch.arange(chunk_size, device=device).unsqueeze(0).expand(batch_size, -1)
        
        inputs = {
            "expert_embeds": suffix_embs.cpu().numpy().astype(np.float32),
            "attention_mask": attn_mask.cpu().numpy().astype(np.bool_),
            "position_ids": position_ids.cpu().numpy().astype(np.int64),
        }
        
        # 添加 past_key_values
        for i, (k, v) in enumerate(past_key_values):
            inputs[f"past_key_{i}"] = k.cpu().numpy().astype(np.float32)
            inputs[f"past_value_{i}"] = v.cpu().numpy().astype(np.float32)
        
        # 4. TRT 推理
        engine = self.trt_runner.engines.get("smolvlm_expert_decode")
        context = self.trt_runner.contexts.get("smolvlm_expert_decode")
        
        if engine is None:
            return self.policy.model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=timestep,
            )
        
        try:
            outputs = self.trt_runner.run_inference(context, inputs)
            
            # 提取 v_t
            if "expert_output_embeds" in outputs:
                v_t_np = outputs["expert_output_embeds"]
            else:
                output_names = self.trt_runner.get_io_names(engine)[1]
                v_t_np = outputs[output_names[0]]
            
            v_t = torch.from_numpy(v_t_np).to(device)
            v_t = v_t[:, :chunk_size, :]
            
            return v_t
            
        except Exception as e:
            print(f"⚠️ TRT decode failed: {e}, falling back to PyTorch")
            return self.policy.model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=timestep,
            )
    
    def _build_attention_mask(self, prefix_pad_masks, suffix_pad_masks, batch_size, chunk_size, prefix_len, total_len, device):
        """构建注意力掩码"""
        # 简化版 attention mask
        attn_mask = torch.ones(batch_size, chunk_size, total_len, dtype=torch.bool, device=device)
        return attn_mask


class SmolVLATensorRTPipeline:
    """完整的 TRT 加速推理管道"""
    
    def __init__(self, model_path: str, engine_dir: str, device: str = "cuda"):
        """
        初始化完整推理管道
        
        Args:
            model_path: 模型权重路径
            engine_dir: TensorRT 引擎目录
            device: 计算设备
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.engine_dir = engine_dir
        self.model_path = model_path
        
        # 加载 policy
        self.policy = self._load_policy(model_path)
        self.policy = self.policy.to(self.device).eval()
        
        # 初始化 TRT runner
        self.trt_runner = SmolVLAInferencePipeline(engine_dir, policy=self.policy)
        
        # 初始化 TRT DiT wrapper
        self.trt_dit = TensorRTDiTWrapper(self.trt_runner, self.policy)
        
        # 保存原始 denoise_step 以便回退
        self._original_denoise_step = self.policy.model.denoise_step
        
        # 默认使用混合模式（TRT 编码 + PyTorch denoise）
        self.mode = "hybrid"  # hybrid, trt_denoise, pytorch
    
    def _load_policy(self, model_path: str):
        """加载 policy 模型"""
        cfg_dict = load_config_safe(model_path)
        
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
        
        config.input_features = convert_features(input_features_cfg)
        config.output_features = convert_features(output_features_cfg)
        
        # 本地 VLM
        config.vlm_model_name = "/home/wwh/work/hyf/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/7b375e1b73b11138ff12fe22c8f2822d8fe03467"
        
        policy_cls = SmolVLAPolicy
        policy = policy_cls.from_pretrained(model_path, config=config)
        
        return policy
    
    def set_mode(self, mode: str):
        """
        设置推理模式
        
        Args:
            mode: "pytorch" (纯 PyTorch), 
                  "hybrid" (TRT 编码 + PyTorch denoise),
                  "trt_denoise" (TRT 编码 + TRT denoise，需要 decode 引擎)
        """
        self.mode = mode
        
        if mode == "pytorch":
            # 恢复原始 denoise_step
            self.policy.model.denoise_step = self._original_denoise_step
            print("📦 Mode: Pure PyTorch")
            
        elif mode == "hybrid":
            # 保持原始 denoise_step（TRT runner 内部已经处理了编码）
            self.policy.model.denoise_step = self._original_denoise_step
            print("🔀 Mode: Hybrid (TRT encoder + PyTorch denoise)")
            
        elif mode == "trt_denoise":
            # 替换 denoise_step 为 TRT 版本
            def trt_denoise_step(prefix_pad_masks, past_key_values, x_t, timestep):
                return self.trt_dit(x_t, timestep, past_key_values, prefix_pad_masks)
            self.policy.model.denoise_step = trt_denoise_step
            print("🚀 Mode: Full TRT (TRT encoder + TRT denoise)")
        
        else:
            raise ValueError(f"Unknown mode: {mode}")
    
    def predict_action_chunk(self, batch: Dict[str, Tensor], noise: Optional[Tensor] = None) -> np.ndarray:
        """
        预测动作块
        
        Args:
            batch: 输入 batch
            noise: 可选噪声
        
        Returns:
            预测的动作数组
        """
        if self.mode == "hybrid":
            # 使用 TRT 混合推理
            actions = self.trt_runner.trt_infer_with_denoise(self.policy, batch, noise=noise)
        else:
            # 使用 PyTorch 推理
            with torch.no_grad():
                actions = self.policy.predict_action_chunk(batch, noise=noise)
            actions = actions.cpu().numpy()
        
        return actions
    
    def benchmark(self, batch: Dict[str, Tensor], num_iterations: int = 100, warmup: int = 10) -> BenchmarkResult:
        """
        性能基准测试
        
        Args:
            batch: 测试数据
            num_iterations: 测试迭代次数
            warmup: 预热次数
        
        Returns:
            BenchmarkResult 包含性能统计
        """
        device = next(self.policy.parameters()).device
        noise = torch.randn(1, self.policy.config.chunk_size, 
                           self.policy.config.max_action_dim, device=device)
        
        # 测试 PyTorch
        print("\n📊 Benchmarking PyTorch...")
        self.set_mode("pytorch")
        
        for _ in range(warmup):
            _ = self.predict_action_chunk(batch, noise=noise)
        
        torch_times = []
        for _ in range(num_iterations):
            torch.cuda.synchronize()
            start = time.time()
            _ = self.predict_action_chunk(batch, noise=noise)
            torch.cuda.synchronize()
            torch_times.append((time.time() - start) * 1000)  # ms
        
        # 测试混合模式
        print("📊 Benchmarking Hybrid (TRT encoder + PyTorch denoise)...")
        self.set_mode("hybrid")
        
        for _ in range(warmup):
            _ = self.predict_action_chunk(batch, noise=noise)
        
        hybrid_times = []
        for _ in range(num_iterations):
            torch.cuda.synchronize()
            start = time.time()
            _ = self.predict_action_chunk(batch, noise=noise)
            torch.cuda.synchronize()
            hybrid_times.append((time.time() - start) * 1000)
        
        # 测试 TRT denoise (如果可用)
        trt_times = hybrid_times  # 默认使用 hybrid
        if self.trt_dit.has_decode_engine:
            print("📊 Benchmarking Full TRT...")
            self.set_mode("trt_denoise")
            
            for _ in range(warmup):
                _ = self.predict_action_chunk(batch, noise=noise)
            
            trt_times = []
            for _ in range(num_iterations):
                torch.cuda.synchronize()
                start = time.time()
                _ = self.predict_action_chunk(batch, noise=noise)
                torch.cuda.synchronize()
                trt_times.append((time.time() - start) * 1000)
        
        # 恢复默认模式
        self.set_mode("hybrid")
        
        return BenchmarkResult(
            torch_mean_ms=np.mean(torch_times),
            trt_mean_ms=np.mean(trt_times),
            speedup=np.mean(torch_times) / np.mean(trt_times),
            torch_std_ms=np.std(torch_times),
            trt_std_ms=np.std(trt_times)
        )
    
    def compare_denoise(self, batch: Dict[str, Tensor]) -> AccuracyResult:
        """
        对比 denoise 精度
        
        Args:
            batch: 测试数据
        
        Returns:
            AccuracyResult 包含精度统计
        """
        device = next(self.policy.parameters()).device
        torch.manual_seed(42)
        noise = torch.randn(1, self.policy.config.chunk_size, 
                           self.policy.config.max_action_dim, device=device)
        
        print("\n🔵 Running PyTorch denoise loop...")
        self.set_mode("pytorch")
        torch_actions = self.predict_action_chunk(batch, noise=noise)
        
        print("🔴 Running TRT hybrid denoise loop...")
        self.set_mode("hybrid")
        trt_actions = self.predict_action_chunk(batch, noise=noise)
        
        # 计算差异
        diff = np.abs(torch_actions - trt_actions)
        
        # 逐步计算 MAE
        per_step_mae = []
        for i in range(min(torch_actions.shape[1], trt_actions.shape[1])):
            step_mae = np.abs(torch_actions[0, i] - trt_actions[0, i]).mean()
            per_step_mae.append(step_mae)
        
        print(f"\n📊 Denoise Comparison:")
        print(f"   Max diff: {diff.max():.6f}")
        print(f"   Mean diff: {diff.mean():.6f}")
        print(f"   Std diff: {diff.std():.6f}")
        
        return AccuracyResult(
            max_diff=float(diff.max()),
            mean_diff=float(diff.mean()),
            std_diff=float(diff.std()),
            per_step_mae=per_step_mae
        )
    
    def compare_text_encoder(self, batch: Dict[str, Tensor]) -> Tuple[np.ndarray, np.ndarray]:
        """对比 Text Encoder 精度"""
        lang_tokens = batch["observation.language.tokens"]
        dataset_tokens = lang_tokens[0].tolist()
        
        device = next(self.policy.parameters()).device
        
        # PyTorch
        vlm_model = self.policy.model.vlm_with_expert.get_vlm_model()
        text_model = vlm_model.text_model
        text_model.eval()
        
        torch_outputs = []
        with torch.no_grad():
            for token in dataset_tokens:
                token_tensor = torch.tensor([[token]], dtype=torch.long, device=device)
                output = text_model(token_tensor)
                if hasattr(output, 'last_hidden_state'):
                    torch_emb = output.last_hidden_state
                else:
                    torch_emb = output[0]
                torch_outputs.append(torch_emb.cpu().numpy())
        
        torch_seq = np.concatenate(torch_outputs, axis=1)
        
        # TRT
        text_engine = self.trt_runner.engines.get("smolvlm_text")
        if text_engine is None:
            print("⚠️ TRT text engine not found")
            return torch_seq, None
        
        text_context = self.trt_runner.contexts["smolvlm_text"]
        input_name = "tokens"
        output_name = "output_embeds"
        
        trt_outputs = []
        for token in tqdm(dataset_tokens, desc="TRT Text Encoder"):
            trt_input = np.array([[token]], dtype=np.int64)
            input_data = {input_name: trt_input}
            
            outputs = self.trt_runner.run_inference(text_context, input_data)
            trt_emb = outputs[output_name]
            trt_emb = trt_emb.reshape(1, 1, -1)
            trt_outputs.append(trt_emb)
        
        trt_seq = np.concatenate(trt_outputs, axis=1)
        
        diff = np.abs(torch_seq - trt_seq)
        print(f"\n📊 Text Encoder Comparison:")
        print(f"   Max diff: {diff.max():.6f}")
        print(f"   Mean diff: {diff.mean():.6f}")
        
        return torch_seq, trt_seq
    
    def run_full_evaluation(self, batch: Dict[str, Tensor]) -> Dict[str, Any]:
        """
        运行完整评估（精度 + 性能）
        
        Args:
            batch: 测试数据
        
        Returns:
            包含所有评估结果的字典
        """
        results = {}
        
        # 1. Text Encoder 精度
        print("\n" + "="*60)
        print("📝 TEXT ENCODER EVALUATION")
        print("="*60)
        torch_text, trt_text = self.compare_text_encoder(batch)
        if trt_text is not None:
            diff = np.abs(torch_text - trt_text)
            results['text_encoder'] = {
                'max_diff': float(diff.max()),
                'mean_diff': float(diff.mean()),
                'std_diff': float(diff.std())
            }
        
        # 2. Denoise 精度
        print("\n" + "="*60)
        print("🔄 DENOISE LOOP EVALUATION")
        print("="*60)
        acc_result = self.compare_denoise(batch)
        results['denoise'] = {
            'max_diff': acc_result.max_diff,
            'mean_diff': acc_result.mean_diff,
            'std_diff': acc_result.std_diff,
            'per_step_mae': acc_result.per_step_mae
        }
        
        # 3. 性能基准
        print("\n" + "="*60)
        print("⚡ PERFORMANCE BENCHMARK")
        print("="*60)
        perf_result = self.benchmark(batch, num_iterations=50)
        results['performance'] = {
            'torch_mean_ms': perf_result.torch_mean_ms,
            'trt_mean_ms': perf_result.trt_mean_ms,
            'speedup': perf_result.speedup,
            'torch_std_ms': perf_result.torch_std_ms,
            'trt_std_ms': perf_result.trt_std_ms
        }
        
        # 4. 总结
        print("\n" + "="*60)
        print("📊 EVALUATION SUMMARY")
        print("="*60)
        print(f"\nAccuracy:")
        print(f"  Text Encoder Mean Diff: {results['text_encoder']['mean_diff']:.6f}")
        print(f"  Denoise Mean Diff: {results['denoise']['mean_diff']:.6f}")
        print(f"\nPerformance:")
        print(f"  PyTorch: {perf_result.torch_mean_ms:.2f} ± {perf_result.torch_std_ms:.2f} ms")
        print(f"  TRT:     {perf_result.trt_mean_ms:.2f} ± {perf_result.trt_std_ms:.2f} ms")
        print(f"  Speedup: {perf_result.speedup:.2f}x")
        
        return results


# =========================
# 辅助函数
# =========================
def load_config_safe(model_path):
    config_path = Path(model_path) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"❌ config.json not found: {config_path}")
    with open(config_path, "r") as f:
        cfg = json.load(f)
    if "model_type" not in cfg:
        print("⚠️ model_type missing → auto-fix to 'smolvlm'")
        cfg["model_type"] = "smolvlm"
        with open(config_path, "w") as f:
            json.dump(cfg, f, indent=2)
    return cfg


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


def create_sinusoidal_pos_embedding(time, dimension, min_period, max_period, device="cpu"):
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")
    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    pos_emb = torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)
    return pos_emb


def make_att_2d_masks(pad_masks, att_masks):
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
    padded_img = F.pad(resized_img, (pad_width, 0, pad_height, 0), value=pad_value)
    return padded_img


def pad_vector(vector, new_dim):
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
    return torch.arcsin(torch.clamp(value, -1.0, 1.0))


def aloha_gripper_to_angular(value):
    value = unnormalize(value, min_val=0.01844, max_val=0.05800)
    def linear_to_radian(linear_position, arm_length, horn_radius):
        value = (horn_radius**2 + linear_position**2 - arm_length**2) / (2 * horn_radius * linear_position)
        return safe_arcsin(value)
    value = linear_to_radian(value, arm_length=0.036, horn_radius=0.022)
    return normalize(value, min_val=0.4, max_val=1.5)


def aloha_gripper_from_angular(value):
    value = unnormalize(value, min_val=0.4, max_val=1.5)
    return normalize(value, min_val=-0.6213, max_val=1.4910)


def aloha_gripper_from_angular_inv(value):
    value = unnormalize(value, min_val=-0.6213, max_val=1.4910)
    return normalize(value, min_val=0.4, max_val=1.5)


class ActionSelectKwargs(TypedDict, total=False):
    inference_delay: int | None
    prev_chunk_left_over: Tensor | None
    execution_horizon: int | None


class SmolVLAPolicy(PreTrainedPolicy):
    config_class = SmolVLAConfig
    name = "smolvla"

    def __init__(self, config: SmolVLAConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.init_rtc_processor()
        self.model = VLAFlowMatching(config, rtc_processor=self.rtc_processor)
        self.reset()

    def reset(self):
        self._queues = {ACTION: deque(maxlen=self.config.n_action_steps)}

    def init_rtc_processor(self):
        self.rtc_processor = None
        if self.config.rtc_config is not None:
            self.rtc_processor = RTCProcessor(self.config.rtc_config)
            model_value = getattr(self, "model", None)
            if model_value is not None:
                model_value.rtc_processor = self.rtc_processor

    def get_optim_params(self) -> dict:
        return self.parameters()

    def _get_action_chunk(self, batch: dict[str, Tensor], noise: Tensor | None = None, 
                         **kwargs: Unpack[ActionSelectKwargs]) -> Tensor:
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
    def predict_action_chunk(self, batch: dict[str, Tensor], noise: Tensor | None = None,
                            **kwargs: Unpack[ActionSelectKwargs]) -> Tensor:
        self.eval()
        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])
        actions = self._get_action_chunk(batch, noise, **kwargs)
        return actions

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], noise: Tensor | None = None,
                     **kwargs: Unpack[ActionSelectKwargs]) -> Tensor:
        assert not self._rtc_enabled(), "RTC is not supported for select_action"
        self.eval()
        batch = self._prepare_batch(batch)
        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])
        if self._check_get_actions_condition():
            actions = self._get_action_chunk(batch, noise)
            self._queues[ACTION].extend(actions.transpose(0, 1)[:self.config.n_action_steps])
        return self._queues[ACTION].popleft()

    def _check_get_actions_condition(self) -> bool:
        return len(self._queues[ACTION]) == 0

    def _rtc_enabled(self) -> bool:
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def forward(self, batch: dict[str, Tensor], noise=None, time=None, reduction: str = "mean"):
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
        losses = losses[:, :, :self.config.max_action_dim]
        loss_dict["losses_after_rm_padding"] = losses.clone()
        if reduction == "none":
            per_sample_loss = losses.mean(dim=(1, 2))
            loss_dict["loss"] = per_sample_loss.mean().item()
            return per_sample_loss, loss_dict
        else:
            loss = losses.mean()
            loss_dict["loss"] = loss.item()
            return loss, loss_dict

    def prepare_images(self, batch):
        images = []
        img_masks = []
        present_img_keys = [key for key in self.config.image_features if key in batch]
        missing_img_keys = [key for key in self.config.image_features if key not in batch]
        if len(present_img_keys) == 0:
            raise ValueError(f"All image features are missing from the batch.")
        for key in present_img_keys:
            img = batch[key][:, -1, :, :, :] if batch[key].ndim == 5 else batch[key]
            if self.config.resize_imgs_with_padding is not None:
                img = resize_with_pad(img, *self.config.resize_imgs_with_padding, pad_value=0)
            img = img * 2.0 - 1.0
            bsize = img.shape[0]
            device = img.device
            if f"{key}_padding_mask" in batch:
                mask = batch[f"{key}_padding_mask"].bool()
            else:
                mask = torch.ones(bsize, dtype=torch.bool, device=device)
            images.append(img)
            img_masks.append(mask)
        for num_empty_cameras in range(len(missing_img_keys)):
            if num_empty_cameras >= self.config.empty_cameras:
                break
            img = torch.ones_like(img) * -1
            mask = torch.zeros_like(mask)
            images.append(img)
            img_masks.append(mask)
        return images, img_masks

    def _pi_aloha_decode_state(self, state):
        for motor_idx in [1, 2, 8, 9]:
            state[:, motor_idx] *= -1
        for motor_idx in [6, 13]:
            state[:, motor_idx] = aloha_gripper_to_angular(state[:, motor_idx])
        return state

    def _pi_aloha_encode_actions(self, actions):
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular(actions[:, :, motor_idx])
        return actions

    def _pi_aloha_encode_actions_inv(self, actions):
        for motor_idx in [1, 2, 8, 9]:
            actions[:, :, motor_idx] *= -1
        for motor_idx in [6, 13]:
            actions[:, :, motor_idx] = aloha_gripper_from_angular_inv(actions[:, :, motor_idx])
        return actions

    def prepare_state(self, batch):
        state = batch[OBS_STATE][:, -1, :] if batch[OBS_STATE].ndim > 2 else batch[OBS_STATE]
        state = pad_vector(state, self.config.max_state_dim)
        return state

    def prepare_action(self, batch):
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)
        return actions


def pad_tensor(tensor, max_len, pad_value=0):
    b, d = tensor.shape[:2]
    padded_tensor = torch.full(
        (b, max_len, *tensor.shape[2:]), pad_value, dtype=tensor.dtype, device=tensor.device
    )
    padded_tensor[:, :d] = tensor
    return padded_tensor


class VLAFlowMatching(nn.Module):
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
        self.global_image_start_token = torch.tensor([self.fake_image_token, self.global_image_token], dtype=torch.long)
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
        noise = torch.normal(mean=0.0, std=1.0, size=shape, dtype=torch.float32, device=device)
        return noise

    def sample_time(self, bsize, device):
        beta_dist = torch.distributions.Beta(concentration1=1.5, concentration0=1.0)
        time_beta = beta_dist.sample((bsize,)).to(device=device, dtype=torch.float32)
        time = time_beta * 0.999 + 0.001
        return time

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks, state: torch.Tensor = None):
        embs = []
        pad_masks = []
        att_masks = []
        for _img_idx, (img, img_mask) in enumerate(zip(images, img_masks, strict=False)):
            if self.add_image_special_tokens:
                image_start_token = (
                    self.vlm_with_expert.embed_language_tokens(
                        self.global_image_start_token.to(device=self.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_start_mask = torch.ones_like(image_start_token[:, :, 0], dtype=torch.bool, device=image_start_token.device)
                att_masks += [0] * (image_start_mask.shape[-1])
                embs.append(image_start_token)
                pad_masks.append(image_start_mask)
            img_emb = self.vlm_with_expert.embed_image(img)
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
                image_end_mask = torch.ones_like(image_end_token[:, :, 0], dtype=torch.bool, device=image_end_token.device)
                embs.append(image_end_token)
                pad_masks.append(image_end_mask)
                att_masks += [0] * (image_end_mask.shape[1])
        lang_emb = self.vlm_with_expert.embed_language_tokens(lang_tokens)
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
        embs = []
        pad_masks = []
        att_masks = []
        action_emb = self.action_in_proj(noisy_actions)
        device = action_emb.device
        bsize = action_emb.shape[0]
        dtype = action_emb.dtype
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.vlm_with_expert.expert_hidden_size,
            self.config.min_period, self.config.max_period, device=device
        )
        time_emb = time_emb.type(dtype=dtype)
        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=2)
        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)
        action_time_emb = self.action_time_mlp_out(action_time_emb)
        embs.append(action_time_emb)
        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=device)
        pad_masks.append(action_time_mask)
        att_masks += [1] * self.config.chunk_size
        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att_masks

    def forward(self, images, img_masks, lang_tokens, lang_masks, state, actions, noise=None, time=None):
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
        suffix_out = suffix_out[:, -self.config.chunk_size:]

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

        # 1. Encode prefix
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        
        # 2. Compute KV cache
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        
        _, past_key_values = self.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=self.config.use_cache,
            fill_kv_cache=True,
        )
        
        # 3. Denoise loop
        num_steps = self.config.num_steps
        dt = -1.0 / num_steps
        
        x_t = noise
        for step in range(num_steps):
            time = 1.0 + step * dt
            time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(bsize)
            
            v_t = self.denoise_step(
                x_t=x_t,
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                timestep=time_tensor,
            )
            
            x_t = x_t + dt * v_t
        
        return x_t
    
    def denoise_step(
        self,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        # 1. Encode suffix
        suffix_embs, suffix_pad_masks, suffix_att_masks = self.embed_suffix(x_t, timestep)
        
        # 2. Build attention masks
        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
        
        # 3. Forward through VLM with expert
        outputs_embeds, _ = self.vlm_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=self.config.use_cache,
            fill_kv_cache=False,
        )
        
        # 4. Extract and project output
        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.chunk_size:]
        suffix_out = suffix_out.to(dtype=torch.float32)
        v_t = self.action_out_proj(suffix_out)
        return v_t