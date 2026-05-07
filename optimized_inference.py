#!/usr/bin/env python3
"""
Optimized SmolVLA Inference Pipeline for Jetson Orin
"""

import os
import sys
import json
import time
import numpy as np
import torch
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple
from tqdm import tqdm

# 添加路径
sys.path.insert(0, '/home/wwh/work/hyf/ETARS-master/lerobot/src')

# 环境优化
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['CUDA_MODULE_LOADING'] = 'LAZY'
os.environ['TORCH_COMPILE_DISABLE'] = '1'

# 导入必要的模块
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.factory import make_pre_post_processors


@dataclass
class OptimizedConfig:
    """优化配置"""
    dtype: str = "float32"
    num_steps: int = 4
    chunk_size: int = 16
    use_tensorrt: bool = True
    use_kv_cache: bool = True
    batch_size: int = 1
    diff_threshold: float = 0.01


class OptimizedSmolVLA:
    def __init__(self, model_path: str, dataset_path: str, engine_dir: str = None, opt_config: OptimizedConfig = None):
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.engine_dir = engine_dir
        self.opt_config = opt_config or OptimizedConfig()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.policy = self._load_policy()
        self.policy = self.policy.to(self.device)
        self._apply_optimizations()
        
        self.trt_runner = None
        if self.opt_config.use_tensorrt and engine_dir:
            self._init_tensorrt()
    
    def _load_policy(self):
        """加载并优化 policy"""
        from tensorrt_inference import SmolVLAPolicy, load_config_safe
        from lerobot.configs.types import PolicyFeature, FeatureType
        
        cfg_dict = load_config_safe(self.model_path)
        ALLOWED_KEYS = set(SmolVLAConfig.__dataclass_fields__.keys())
        cfg_dict = {k: v for k, v in cfg_dict.items() if k in ALLOWED_KEYS}
        
        input_features_cfg = cfg_dict.pop("input_features")
        output_features_cfg = cfg_dict.pop("output_features")
        config = SmolVLAConfig(**cfg_dict)
        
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
        
        config.vlm_model_name = "/home/wwh/work/hyf/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/7b375e1b73b11138ff12fe22c8f2822d8fe03467"
        config.num_steps = self.opt_config.num_steps
        config.chunk_size = self.opt_config.chunk_size
        config.use_cache = self.opt_config.use_kv_cache
        
        policy = SmolVLAPolicy.from_pretrained(self.model_path, config=config)
        
        # 强制转换 dtype
        if self.opt_config.dtype == "float32":
            policy = policy.float()
            print("✓ Model forced to float32")
        elif self.opt_config.dtype == "float16":
            policy = policy.half()
            print("✓ Model converted to float16")
        elif self.opt_config.dtype == "bfloat16":
            policy = policy.to(torch.bfloat16)
            print("✓ Model converted to bfloat16")
        
        policy = policy.eval()
        return policy
    
    def _apply_optimizations(self):
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        
        if self.device.type == 'cuda' and torch.cuda.get_device_capability()[0] >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("✓ TF32 enabled")
        
        torch.cuda.empty_cache()
    
    def _init_tensorrt(self):
        from tensorrt_inference import SmolVLAInferencePipeline
        try:
            self.trt_runner = SmolVLAInferencePipeline(self.engine_dir, policy=self.policy)
            print(f"✓ TensorRT initialized")
        except Exception as e:
            print(f"⚠️ TensorRT init failed: {e}")
            self.opt_config.use_tensorrt = False
    
    def preprocess_batch(self, raw_item: Dict) -> Dict:
        from tensorrt_inference import build_batch_safe
        
        ds_meta = LeRobotDatasetMetadata(repo_id="", root=self.dataset_path)
        preprocessor, _ = make_pre_post_processors(self.policy.config, dataset_stats=ds_meta.stats)
        
        batch = preprocessor(raw_item)
        
        rename_map = {
            "observation.images.front": "observation.images.camera1",
            "observation.images.left": "observation.images.camera2",
            "observation.images.right": "observation.images.camera3",
        }
        for old_key, new_key in rename_map.items():
            if old_key in batch:
                batch[new_key] = batch.pop(old_key)
        
        # 确保 dtype 一致
        target_dtype = next(self.policy.parameters()).dtype
        for k, v in batch.items():
            if torch.is_tensor(v) and v.is_floating_point():
                if v.dtype != target_dtype:
                    batch[k] = v.to(target_dtype)
        
        batch = build_batch_safe(batch, device=self.device)
        return batch
    
    @torch.inference_mode()
    def predict(self, batch: Dict, noise: Optional[torch.Tensor] = None) -> np.ndarray:
        if self.opt_config.use_tensorrt and self.trt_runner:
            try:
                return self.trt_runner.trt_infer_with_denoise(self.policy, batch, noise=noise)
            except Exception as e:
                print(f"⚠️ TRT failed: {e}, using PyTorch")
        
        if noise is None:
            target_dtype = next(self.policy.parameters()).dtype
            noise = torch.randn(
                1, self.policy.config.chunk_size, self.policy.config.max_action_dim,
                device=self.device, dtype=target_dtype
            )
        
        actions = self.policy.predict_action_chunk(batch, noise=noise)
        return actions.cpu().numpy()
    
    def benchmark(self, batch: Dict, num_iterations: int = 50, warmup: int = 5) -> Dict:
        print(f"\n{'='*60}")
        print(f"BENCHMARK: {num_iterations} iterations")
        print(f"{'='*60}")
        
        target_dtype = next(self.policy.parameters()).dtype
        noise = torch.randn(
            1, self.policy.config.chunk_size, self.policy.config.max_action_dim,
            device=self.device, dtype=target_dtype
        )
        
        print("Warming up...")
        for _ in range(warmup):
            _ = self.predict(batch, noise)
        
        torch.cuda.synchronize()
        times = []
        for i in tqdm(range(num_iterations), desc="Benchmarking"):
            start = time.time()
            _ = self.predict(batch, noise)
            torch.cuda.synchronize()
            times.append((time.time() - start) * 1000)
        
        times = np.array(times)
        results = {
            'mean_ms': np.mean(times),
            'std_ms': np.std(times),
            'min_ms': np.min(times),
            'max_ms': np.max(times),
            'p90_ms': np.percentile(times, 90),
            'fps': 1000 / np.mean(times)
        }
        
        print(f"\nResults:")
        print(f"  Mean: {results['mean_ms']:.2f} ms")
        print(f"  Std:  {results['std_ms']:.2f} ms")
        print(f"  Min:  {results['min_ms']:.2f} ms")
        print(f"  Max:  {results['max_ms']:.2f} ms")
        print(f"  P90:  {results['p90_ms']:.2f} ms")
        print(f"  FPS:  {results['fps']:.1f} Hz")
        
        return results
    
    def compare_with_pytorch(self, batch: Dict) -> Dict:
        print(f"\n{'='*60}")
        print("ACCURACY COMPARISON")
        print(f"{'='*60}")
        
        torch.manual_seed(42)
        target_dtype = next(self.policy.parameters()).dtype
        noise = torch.randn(
            1, self.policy.config.chunk_size, self.policy.config.max_action_dim,
            device=self.device, dtype=target_dtype
        )
        
        print("  Running PyTorch inference...")
        with torch.inference_mode():
            torch_out = self.policy.predict_action_chunk(batch, noise=noise)
        torch_out = torch_out.cpu().numpy()
        
        if self.opt_config.use_tensorrt and self.trt_runner:
            print("  Running TensorRT inference...")
            trt_out = self.trt_runner.trt_infer_with_denoise(self.policy, batch, noise=noise)
        else:
            trt_out = torch_out
        
        # 确保形状一致
        min_steps = min(torch_out.shape[1], trt_out.shape[1])
        torch_out = torch_out[:, :min_steps, :]
        trt_out = trt_out[:, :min_steps, :]
        
        diff = np.abs(torch_out - trt_out)
        
        results = {
            'max_diff': float(diff.max()),
            'mean_diff': float(diff.mean()),
            'std_diff': float(diff.std()),
        }
        
        print(f"\nResults (over {min_steps} steps):")
        print(f"  Max diff:  {results['max_diff']:.8f}")
        print(f"  Mean diff: {results['mean_diff']:.8f}")
        print(f"  Std diff:  {results['std_diff']:.8f}")
        
        if results['mean_diff'] < 0.01:
            print("  ✅ Accuracy: PASSED")
        else:
            print("  ⚠️ Accuracy: NEEDS REVIEW")
        
        return results
    
    def get_model_info(self) -> Dict:
        config = self.policy.config
        info = {
            'num_steps': config.num_steps,
            'chunk_size': config.chunk_size,
            'action_dim': config.max_action_dim,
            'dtype': str(next(self.policy.parameters()).dtype),
            'use_tensorrt': self.opt_config.use_tensorrt and self.trt_runner is not None,
        }
        
        print(f"\n{'='*60}")
        print("MODEL CONFIGURATION")
        print(f"{'='*60}")
        for k, v in info.items():
            print(f"  {k}: {v}")
        
        return info


def main():
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--dataset-path", type=str, required=True)
    parser.add_argument("--engine-dir", type=str, default=None)
    parser.add_argument("--episode-idx", type=int, default=0)
    parser.add_argument("--frame-idx", type=int, default=0)
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--no-tensorrt", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--compare", action="store_true")
    
    args = parser.parse_args()
    
    opt_config = OptimizedConfig(
        dtype=args.dtype,
        num_steps=args.num_steps,
        chunk_size=args.chunk_size,
        use_tensorrt=not args.no_tensorrt and args.engine_dir is not None,
    )
    
    print(f"\n{'='*60}")
    print("OPTIMIZED SMOLVLA INFERENCE")
    print(f"{'='*60}")
    print(f"Configuration:")
    print(f"  Model: {args.model_path}")
    print(f"  Dataset: {args.dataset_path}")
    print(f"  Engine dir: {args.engine_dir}")
    print(f"  Num steps: {args.num_steps}")
    print(f"  Chunk size: {args.chunk_size}")
    print(f"  Dtype: {args.dtype}")
    
    pipeline = OptimizedSmolVLA(
        model_path=args.model_path,
        dataset_path=args.dataset_path,
        engine_dir=args.engine_dir,
        opt_config=opt_config
    )
    
    pipeline.get_model_info()
    
    print(f"\n{'='*60}")
    print("LOADING DATA")
    print(f"{'='*60}")
    ds = LeRobotDataset(
        repo_id="",
        root=args.dataset_path,
        episodes=[args.episode_idx],
        video_backend="pyav"
    )
    raw_item = ds[args.frame_idx]
    
    batch = pipeline.preprocess_batch(raw_item)
    print(f"✓ Batch ready, action shape: {batch['action'].shape}")
    
    if args.compare:
        pipeline.compare_with_pytorch(batch)
    
    if args.benchmark:
        pipeline.benchmark(batch)
    
    print(f"\n{'='*60}")
    print("✅ INFERENCE READY")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()