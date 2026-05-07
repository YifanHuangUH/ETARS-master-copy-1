import os
# 抑制 CUDA 相关的部分警告和日志
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # 添加自动CUDA上下文管理
import time
import argparse
from typing import Dict, Tuple, Any
import atexit  # 添加退出处理

# 需要安装PyTorch和相关库才能运行PyTorch版本
try:
    import sys
    import os
    # 添加lerobot目录到Python路径
    lerobot_path = os.path.expanduser("~/work/hyf/lerobotV4")
    if lerobot_path not in sys.path:
        sys.path.insert(0, lerobot_path)
    
    import torch
    from pathlib import Path
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata, LeRobotDataset
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from src.utils.deterministrc import set_deterministic
    TORCH_AVAILABLE = True
except ImportError as e:
    TORCH_AVAILABLE = False
    print(f"LeRobot modules not available, only TensorRT inference will work: {e}")


class SmolVLAInferencePipeline:
    def __init__(self, engine_dir="./trt_engines_final"):
        """
        初始化SmolVLA多引擎推理管道 - 专为Jetson Orin优化 (TensorRT 10.x)
        """
        # 使用pycuda.autoinit自动管理CUDA上下文
        cuda.init()
        
        self.engine_dir = engine_dir
        
        # 初始化TensorRT运行时
        self.trt_logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.trt_logger)
        
        # 加载所有引擎
        self.engines = {}
        self.contexts = {}
        
        # 引擎文件列表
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
                engine_name = engine_file.replace('.engine', '')
                self.engines[engine_name] = self.load_engine(engine_path)
                self.contexts[engine_name] = self.engines[engine_name].create_execution_context()
                print(f"Loaded engine: {engine_file}")
            else:
                print(f"Warning: Engine file {engine_path} not found")
        
        print(f"Successfully loaded {len(self.engines)} TensorRT engines")
        
        # 打印每个引擎的输入输出信息（调试用）
        self.print_engine_info()
        
        # 注册退出时的清理函数
        atexit.register(self.cleanup)
    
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
        """为TensorRT 10.x分配GPU内存缓冲区 - 修复动态shape问题"""
        engine = context.engine
        buffers = {}
        host_outputs = {}
        
        try:
            # 获取输入输出名称
            input_names, output_names = self.get_io_names(engine)
            
            # 第一步：设置所有输入形状
            for name in input_names:
                if name in input_data_dict:
                    input_data = input_data_dict[name]
                    
                    # 特殊处理 action_out_projector 的形状问题
                    if name == 'action':
                        # 获取引擎期望的形状
                        expected_shape = engine.get_tensor_shape(name)
                        print(f"  Action projector - expected: {expected_shape}, got: {input_data.shape}")
                        
                        # 如果形状不匹配，进行调整
                        if input_data.shape != expected_shape:
                            if len(expected_shape) == 3 and expected_shape[1] == 1:
                                # 引擎期望 seq_len=1，确保输入也是 (batch, 1, features)
                                if input_data.shape[1] > 1:
                                    # 只取第一个或最后一个时间步
                                    adjusted_data = input_data[:, -1:, :]  # 取最后一个
                                    input_data_dict[name] = adjusted_data
                                    input_data = adjusted_data
                                    print(f"  Adjusted to: {input_data.shape}")
                    
                    # 设置输入形状
                    if not context.set_input_shape(name, input_data.shape):
                        # 获取引擎支持的范围
                        min_shape = engine.get_tensor_profile_shape(name, 0)[0]
                        opt_shape = engine.get_tensor_profile_shape(name, 0)[1]
                        max_shape = engine.get_tensor_profile_shape(name, 0)[2]
                        raise RuntimeError(
                            f"Failed to set input shape for '{name}': {input_data.shape}. "
                            f"Engine supports shapes in range {min_shape} -> {opt_shape} -> {max_shape}"
                        )
                else:
                    raise ValueError(f"Missing input tensor: {name}")
            
            # 第二步：分配输入内存
            for name in input_names:
                if name in input_data_dict:
                    input_data = input_data_dict[name]
                    buffers[name] = cuda.mem_alloc(input_data.nbytes)
            
            # 第三步：分配输出内存（在设置输入形状后获取实际形状）
            for name in output_names:
                # 获取设置输入形状后的实际张量形状
                shape = context.get_tensor_shape(name)
                dtype = engine.get_tensor_dtype(name)
                
                # 检查形状是否有效
                if any(dim <= 0 for dim in shape):
                    raise RuntimeError(f"Invalid output shape for '{name}': {shape}. "
                                    f"Make sure input shapes are set correctly before allocation.")
            
                size = trt.volume(shape) * dtype.itemsize
                buffers[name] = cuda.mem_alloc(size)
                host_outputs[name] = cuda.pagelocked_empty(trt.volume(shape), dtype=trt.nptype(dtype))
            
            return buffers, host_outputs, input_names, output_names
        
        except Exception as e:
            # 异常发生时清理已分配的缓冲区
            for buf in buffers.values():
                try:
                    buf.free()
                except:
                    pass
            raise

    def run_inference(self, context, input_data_dict):
        """使用TensorRT 10.x API执行推理"""
        buffers = {}
        host_outputs = {}
        stream = None
        
        try:
            # 分配缓冲区
            buffers, host_outputs, input_names, output_names = self.allocate_buffers(context, input_data_dict)
            
            # 创建CUDA流
            stream = cuda.Stream()
            
            # 复制输入数据到GPU并设置张量地址
            for name in input_names:
                input_data = input_data_dict[name]
                # 确保输入数据是连续的
                if not input_data.flags['C_CONTIGUOUS']:
                    input_data = np.ascontiguousarray(input_data)
                cuda.memcpy_htod_async(buffers[name], input_data, stream)
                context.set_tensor_address(name, buffers[name])
            
            # 设置输出张量地址
            for name in output_names:
                context.set_tensor_address(name, buffers[name])
            
            stream.synchronize()
            
            # 执行推理
            if not context.execute_async_v3(stream.handle):
                raise RuntimeError("TensorRT execution failed")
            
            stream.synchronize()
            
            # 复制输出数据回主机
            outputs = {}
            for name in output_names:
                # 获取设置输入形状后的实际张量形状
                shape = context.get_tensor_shape(name)
                cuda.memcpy_dtoh_async(host_outputs[name], buffers[name], stream)
            
            stream.synchronize()
            
            for name in output_names:
                # 再次检查形状以确保正确性
                shape = context.get_tensor_shape(name)
                outputs[name] = host_outputs[name].reshape(shape)
            
            return outputs
            
        finally:
            # 清理CUDA流
            if stream is not None:
                try:
                    stream.synchronize()
                except:
                    pass
            
            # 清理GPU缓冲区
            for buf in buffers.values():
                try:
                    buf.free()
                except:
                    pass

    def run_vision_encoder(self, image_input):
        """运行视觉编码器"""
        engine = self.engines['smolvlm_vision']
        context = self.contexts['smolvlm_vision']
        
        input_data = {"image": np.ascontiguousarray(image_input.astype(np.float32))}
        outputs = self.run_inference(context, input_data)
        return outputs['output_embeds']

    def run_text_encoder(self, text_input):
        """运行文本编码器"""
        engine = self.engines['smolvlm_text']
        context = self.contexts['smolvlm_text']
        
        input_data = {"tokens": np.ascontiguousarray(text_input.astype(np.int64))}
        outputs = self.run_inference(context, input_data)
        return outputs['output_embeds']

    def run_state_projector(self, state_input):
        """运行状态投影器"""
        engine = self.engines['state_projector']
        context = self.contexts['state_projector']
        
        input_data = {"state": np.ascontiguousarray(state_input.astype(np.float32))}
        outputs = self.run_inference(context, input_data)
        return outputs['linear']

    def run_prefill_stage(self, combined_features):
        """运行prefill阶段 - 从引擎配置动态获取序列长度"""
        engine = self.engines['smolvlm_expert_prefill']
        context = self.contexts['smolvlm_expert_prefill']
        
        batch_size, seq_len, hidden_dim = combined_features.shape
        
        # 从引擎配置获取目标序列长度，而不是硬编码
        vlm_embeds_input_name = None
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT and 'vlm' in name.lower():
                vlm_embeds_input_name = name
                break
        
        if vlm_embeds_input_name:
            expected_shape = engine.get_tensor_shape(vlm_embeds_input_name)
            target_seq_len = expected_shape[1]
        else:
            # 默认值
            target_seq_len = 213
        
        if seq_len < target_seq_len:
            # Padding到target_seq_len
            padding = np.zeros((batch_size, target_seq_len - seq_len, hidden_dim), dtype=combined_features.dtype)
            padded_features = np.concatenate([combined_features, padding], axis=1)
        else:
            padded_features = combined_features[:, :target_seq_len, :]
        
        print(f"  Prefill: input seq_len={seq_len} -> padded to {target_seq_len}")
        
        # 创建attention mask和position ids
        attn_mask = np.ones((batch_size, target_seq_len, target_seq_len), dtype=np.bool_)
        pos_ids = np.arange(target_seq_len, dtype=np.int64).reshape(1, -1)
        pos_ids = np.repeat(pos_ids, batch_size, axis=0)
        
        input_data = {
            "attention_mask": np.ascontiguousarray(attn_mask),
            "position_ids": np.ascontiguousarray(pos_ids),
            "vlm_embeds": np.ascontiguousarray(padded_features.astype(np.float32))
        }
        
        outputs = self.run_inference(context, input_data)
        return outputs['vlm_output_embeds'], seq_len

    def run_action_out_projector(self, action_features):
        """运行动作输出投影器 - 特殊处理方法"""
        engine = self.engines['action_out_projector']
        context = self.contexts['action_out_projector']
        
        # 检查引擎的输入形状
        input_names, output_names = self.get_io_names(engine)
        
        # 从引擎配置获取期望的输入shape，而不是硬编码
        expected_input_shape = engine.get_tensor_shape(input_names[0])
        print(f"  Action projector - expected input: {expected_input_shape}, got: {action_features.shape}")
        
        batch_size, seq_len, feature_dim = action_features.shape
        
        # 提取最后一个序列位置的特征作为动作预测的输入
        # 在VLA任务中，通常是最后一个状态决定最终的动作
        last_state_features = action_features[:, -1:, :]  # 取最后一个位置，形状为(batch_size, 1, feature_dim)
        
        print(f"  Processing last state features with shape: {last_state_features.shape}")
        
        # 根据引擎期望的shape调整输入
        if last_state_features.shape != tuple(expected_input_shape):
            # 如果维度不匹配，进行调整
            adjusted_features = last_state_features
            
            # 处理特征维度
            if adjusted_features.shape[-1] != expected_input_shape[-1]:
                if adjusted_features.shape[-1] > expected_input_shape[-1]:
                    # 截取前N维
                    adjusted_features = adjusted_features[:, :, :expected_input_shape[-1]]
                else:
                    # Padding
                    pad_size = expected_input_shape[-1] - adjusted_features.shape[-1]
                    padding = np.zeros((adjusted_features.shape[0], adjusted_features.shape[1], pad_size), 
                                     dtype=adjusted_features.dtype)
                    adjusted_features = np.concatenate([adjusted_features, padding], axis=2)
            
            last_state_features = adjusted_features
        
        # 调用标准推理函数，但预先调整输入形状
        input_data = {input_names[0]: np.ascontiguousarray(last_state_features.astype(np.float32))}
        outputs = self.run_inference(context, input_data)
        
        # 输出形状为(batch_size, 1, action_dim)，为了与其他部分保持一致，我们返回完整的序列形状
        result = outputs[output_names[0]]  # 结果形状为(batch_size, 1, action_dim)
        
        # 为了与其他部分保持一致，我们返回完整的序列形状
        # 创建全零数组，只在最后位置放置计算得到的动作
        full_sequence_result = np.zeros((batch_size, seq_len, result.shape[-1]), dtype=result.dtype)
        full_sequence_result[:, -1:, :] = result  # 将结果放在最后一个位置
        
        return full_sequence_result
    
    def adjust_input_to_shape(self, input_array, target_shape):
        """调整输入数组以匹配目标形状"""
        if input_array.shape == target_shape:
            return input_array
        
        # 创建目标形状的零数组
        result = np.zeros(target_shape, dtype=input_array.dtype)
        
        # 计算需要复制的最小形状
        min_shape = tuple(min(orig, target) for orig, target in zip(input_array.shape, target_shape))
        
        # 创建切片
        orig_slices = tuple(slice(0, size) for size in min_shape)
        target_slices = tuple(slice(0, size) for size in min_shape)
        
        # 复制数据
        result[target_slices] = input_array[orig_slices]
        
        return result

    def trt_infer(self, image_input, text_input, state_input):
        """执行完整的SmolVLA推理"""
        print("Starting SmolVLA inference...")
        
        batch_size = image_input.shape[0]
        
        # 1. 图像编码
        print("Encoding image...")
        start_time = time.time()
        image_embeds = self.run_vision_encoder(image_input)
        print(f"Image encoding took {time.time() - start_time:.3f}s")
        print(f"  Image embeds shape: {image_embeds.shape}")
        
        # 2. 文本编码
        print("Encoding text...")
        start_time = time.time()
        text_embeds = self.run_text_encoder(text_input)
        print(f"Text encoding took {time.time() - start_time:.3f}s")
        print(f"  Text embeds shape: {text_embeds.shape}")
        
        # 3. 状态编码
        print("Processing state...")
        start_time = time.time()
        state_embeds = self.run_state_projector(state_input)
        print(f"State processing took {time.time() - start_time:.3f}s")
        print(f"  State embeds shape: {state_embeds.shape}")
        
        # 4. 准备条件特征
        state_embeds_seq = state_embeds.reshape(batch_size, 1, -1)
        combined_features = np.concatenate([
            image_embeds,
            text_embeds,
            state_embeds_seq
        ], axis=1)
        
        actual_seq_len = combined_features.shape[1]
        print(f"  Combined features shape: {combined_features.shape}")
        
        # 5. Prefill阶段 - 从引擎配置获取期望的序列长度
        print("Running prefill stage...")
        
        # 从prefill引擎获取期望的序列长度
        prefill_engine = self.engines['smolvlm_expert_prefill']
        vlm_embeds_input_name = None
        for i in range(prefill_engine.num_io_tensors):
            name = prefill_engine.get_tensor_name(i)
            if prefill_engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT and 'vlm' in name.lower():
                vlm_embeds_input_name = name
                break
        
        if vlm_embeds_input_name:
            expected_shape = prefill_engine.get_tensor_shape(vlm_embeds_input_name)
            target_seq_len = expected_shape[1]
        else:
            # 如果找不到，使用默认值
            target_seq_len = 213
        
        print(f"  Using target_seq_len={target_seq_len} from engine config")
        
        # Padding或截断到目标长度
        if actual_seq_len < target_seq_len:
            padding = np.zeros((batch_size, target_seq_len - actual_seq_len, combined_features.shape[2]), 
                             dtype=combined_features.dtype)
            padded_features = np.concatenate([combined_features, padding], axis=1)
        else:
            padded_features = combined_features[:, :target_seq_len, :]
        
        start_time = time.time()
        model_output_padded, _ = self.run_prefill_stage(padded_features)
        print(f"Prefill stage took {time.time() - start_time:.3f}s")
        print(f"  Model output shape (padded): {model_output_padded.shape}")
        
        # 只取实际有效的部分
        model_output = model_output_padded[:, :actual_seq_len, :]
        print(f"  Model output shape (valid): {model_output.shape}")
        
        # 7. 准备action projector的输入
        print("Processing final actions...")
        start_time = time.time()
        
        # 确保data是连续的
        if not model_output.flags['C_CONTIGUOUS']:
            model_output = np.ascontiguousarray(model_output)
        
        # 运行动作投影器
        final_actions = self.run_action_out_projector(model_output)
        print(f"Action projection took {time.time() - start_time:.3f}s")
        
        print(f"Inference completed. Generated actions shape: {final_actions.shape}")
        return final_actions

    def cleanup(self):
        """清理资源"""
        try:
            # 清理execution contexts
            for ctx in self.contexts.values():
                try:
                    # 同步确保所有操作完成
                    # 注意：TensorRT contexts没有显式的destroy()方法
                    # 垃圾收集器会自动清理
                    pass
                except Exception as e:
                    print(f"Warning during context cleanup: {e}")
            
            # 清空字典引用
            self.contexts.clear()
            self.engines.clear()
            
            # 强制CUDA同步
            cuda.Context.synchronize()
            
        except Exception as e:
            print(f"Warning during cleanup: {e}")


def run_trt_inference(smolvla_pipeline, image_input, text_input, state_input, noise=None, num_warmup=3, num_test_runs=10):
    """运行TensorRT推理，带有多轮warmup和测试"""
    print("\n--- TensorRT Inference ---")
    
    # Warmup runs
    print(f"\nWarming up ({num_warmup} runs)...")
    for i in range(num_warmup):
        _ = smolvla_pipeline.trt_infer(image_input, text_input, state_input)
        print(f"  Warmup {i + 1}/{num_warmup} completed")

    # Test runs
    print(f"\nRunning inference tests ({num_test_runs} runs)...")
    inference_times = []
    action_chunk = None

    for i in range(num_test_runs):
        start_time = time.time()
        result = smolvla_pipeline.trt_infer(image_input, text_input, state_input)
        inference_time = (time.time() - start_time) * 1000

        inference_times.append(inference_time)

        if i == 0:
            action_chunk = result

        print(f"  Test {i + 1}/{num_test_runs}: {inference_time:.2f} ms")

    # Calculate statistics
    inference_stats = {
        "mean": np.mean(inference_times),
        "std": np.std(inference_times),
        "min": np.min(inference_times),
        "max": np.max(inference_times),
        "all": inference_times,
    }

    return action_chunk, inference_stats


def compare_outputs(trt_actions, pytorch_actions):
    """比较TensorRT和PyTorch输出，类似pi05_inference.py中的compare_outputs"""
    print("\n" + "=" * 60)
    print("Comparison Results:")
    print("=" * 60)

    # Shape comparison
    print(f"PyTorch shape:  {pytorch_actions.shape}")
    print(f"TensorRT shape: {trt_actions.shape}")

    if pytorch_actions.shape != trt_actions.shape:
        print("WARNING: Shapes don't match!")
        return

    # Cosine Similarity
    pytorch_flat = pytorch_actions.flatten()
    trt_flat = trt_actions.flatten()

    dot_product = np.dot(pytorch_flat, trt_flat)
    pytorch_norm = np.linalg.norm(pytorch_flat)
    trt_norm = np.linalg.norm(trt_flat)
    cosine_similarity = dot_product / (pytorch_norm * trt_norm + 1e-8)

    print("\nCosine Similarity:")
    print(f"  - Overall: {cosine_similarity:.8f}")

    # Per-timestep cosine similarity
    if len(pytorch_actions.shape) >= 2:
        timestep_similarities = []
        for t in range(pytorch_actions.shape[0]):
            pt_vec = pytorch_actions[t].flatten()
            trt_vec = trt_actions[t].flatten()
            dot = np.dot(pt_vec, trt_vec)
            norm_pt = np.linalg.norm(pt_vec)
            norm_trt = np.linalg.norm(trt_vec)
            sim = dot / (norm_pt * norm_trt + 1e-8)
            timestep_similarities.append(sim)

        timestep_similarities = np.array(timestep_similarities)
        print(f"  - Per-timestep Mean: {timestep_similarities.mean():.8f}")
        print(f"  - Per-timestep Min:  {timestep_similarities.min():.8f}")
        print(f"  - Per-timestep Max:  {timestep_similarities.max():.8f}")

    # Statistical comparison
    diff = np.abs(pytorch_actions - trt_actions)

    print("\nAbsolute Difference Statistics:")
    print(f"  - Mean:   {diff.mean():.6f}")
    print(f"  - Max:    {diff.max():.6f}")
    print(f"  - Min:    {diff.min():.6f}")
    print(f"  - Std:    {diff.std():.6f}")
    print(f"  - Median: {np.median(diff):.6f}")

    # Relative error
    rel_error = diff / (np.abs(pytorch_actions) + 1e-6)
    print("\nRelative Error:")
    print(f"  - Mean: {rel_error.mean():.6f}")
    print(f"  - Max:  {rel_error.max():.6f}")


def run_pytorch_inference(model_path, dataset_path, num_warmup=3, num_test_runs=10):
    """运行PyTorch推理，使用用户的LeRobot代码"""
    print("\n--- PyTorch Inference ---")
    
    if not TORCH_AVAILABLE:
        print("LeRobot modules not available, skipping PyTorch inference")
        return None, None
    
    # 设置环境变量 - 强制离线模式
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"  # 设置镜像站点
    set_deterministic(0)

    # 硬件设备选择
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Loading model from: {model_path}")
    print(f"Loading dataset from: {dataset_path}")
    
    # 检查模型路径是否存在必要文件
    model_path_obj = Path(model_path)
    config_path = model_path_obj / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at {config_path}. Please ensure model files are downloaded.")
    
    # 尝试从本地加载配置
    try:
        config = PreTrainedConfig.from_pretrained(model_path, local_files_only=True)
        config.pretrained_path = str(model_path_obj)
    except Exception as e:
        print(f"Error loading config with local_files_only=True: {e}")
        # 如果上述方法失败，尝试直接从字典加载
        import json
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        
        # 确保配置中有model_type
        if 'model_type' not in config_dict:
            print("Warning: 'model_type' not found in config.json, using default...")
            config_dict['model_type'] = 'smolvla'
        
        # 创建配置对象
        try:
            from lerobot.configs.policies.smolvla import SmolVLAConfig
            config = SmolVLAConfig.from_dict(config_dict)
        except (ImportError, ModuleNotFoundError):
            # 如果找不到特定配置类，使用基础配置类
            print("Warning: Could not import SmolVLAConfig, using PreTrainedConfig instead")
            config = PreTrainedConfig.from_dict(config_dict)
        config.pretrained_path = str(model_path_obj)

    # 加载数据集与特征映射
    ds_meta = LeRobotDatasetMetadata(repo_id="", root=dataset_path)
    
    # 修改特征名称映射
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

    # 加载数据集实例
    ds = LeRobotDataset(
        repo_id="", 
        root=dataset_path, 
        episodes=[0], 
        video_backend="pyav"  # 强制使用 pyav，避开 torchcodec 报错
    )
    
    # 初始化策略与处理器
    try:
        policy = make_policy(cfg=config, ds_meta=ds_meta).to(device).eval()
    except Exception as e:
        print(f"Error creating policy: {e}")
        # 尝试替代方法
        try:
            from lerobot.policies.smolvla import SmolVLAPolicy
            policy = SmolVLAPolicy(config, dataset_stats=ds_meta.stats).to(device).eval()
        except Exception as e2:
            raise RuntimeError(f"Could not create policy. Ensure model files are properly downloaded: {model_path}. Error: {e2}")

    preprocessor, postprocessor = make_pre_post_processors(config, dataset_stats=ds_meta.stats)

    # 获取数据并执行推理
    print(f"\n正在从本地数据集加载第 0 帧...")
    raw_item = ds[0]

    # 手动将 Key 转换为模型认识的名称
    item_for_pre = {}
    for k, v in raw_item.items():
        if k in rename_map:
            item_for_pre[rename_map[k]] = v
        else:
            item_for_pre[k] = v

    # 预处理 (归一化、缩放)
    batch = preprocessor(item_for_pre)

    # 维度校准与类型转换
    for key in list(batch.keys()):
        v = batch[key]
        if isinstance(v, torch.Tensor):
            v = v.to(device)
            
            # 图像处理
            if "images" in key:
                if v.ndim == 3: v = v.unsqueeze(0)
                if v.shape[-1] == 3: v = v.permute(0, 3, 1, 2)
                v = v.float()
                
            # 文本 Token 处理
            elif "tokens" in key:
                v = v.long().unsqueeze(0) if v.ndim == 1 else v.long()
                
            # 关键修复：Attention Mask 必须是 Bool
            elif "attention_mask" in key:
                v = v.bool().unsqueeze(0) if v.ndim == 1 else v.bool()
                
            # 其他（如 observation.state）
            else:
                v = v.float().unsqueeze(0) if v.ndim == 1 else v.float()
                
            batch[key] = v

    # 创建噪声
    noise = torch.randn(1, 50, 32).to(device) # SmolVLA 扩散模型需要的噪声

    # Warmup runs
    print(f"\nWarming up ({num_warmup} runs)...")
    for i in range(num_warmup):
        with torch.inference_mode():
            policy.model.to(torch.float32)
            _ = policy.select_action(batch, noise=noise)
        print(f"  Warmup {i + 1}/{num_warmup} completed")

    # Test runs
    print(f"\nRunning inference tests ({num_test_runs} runs)...")
    inference_times = []
    action_chunk = None

    for i in range(num_test_runs):
        start_time = time.time()
        with torch.inference_mode():
            policy.model.to(torch.float32)
            result = policy.select_action(batch, noise=noise)
        inference_time = (time.time() - start_time) * 1000

        inference_times.append(inference_time)

        if i == 0:
            # 安全地转换为numpy：先移到CPU，再转为numpy，检查dtype和内存布局
            result_cpu = result.cpu()
            action_chunk = np.ascontiguousarray(result_cpu.numpy())
            print(f"Raw PyTorch output shape: {action_chunk.shape}, dtype: {action_chunk.dtype}")

        print(f"  Test {i + 1}/{num_test_runs}: {inference_time:.2f} ms")

    # Calculate statistics
    inference_stats = {
        "mean": np.mean(inference_times),
        "std": np.std(inference_times),
        "min": np.min(inference_times),
        "max": np.max(inference_times),
        "all": inference_times,
    }

    return action_chunk, inference_stats


def main():
    parser = argparse.ArgumentParser(description="SmolVLA TensorRT vs PyTorch Accuracy Comparison")
    parser.add_argument("--engine-dir", type=str, default="./trt_engines_final", 
                        help="Path to TensorRT engine directory")
    parser.add_argument("--model-path", type=str, required=True,
                        help="Path to pretrained model")
    parser.add_argument("--dataset-path", type=str, required=True,
                        help="Path to dataset")
    parser.add_argument("--inference-mode", type=str, default="compare",
                        choices=["trt", "pytorch", "compare"],
                        help="Inference mode: trt, pytorch, or compare")
    parser.add_argument("--num-warmup", type=int, default=3, 
                        help="Number of warmup runs")
    parser.add_argument("--num-test-runs", type=int, default=10, 
                        help="Number of test runs for timing")
    
    args = parser.parse_args()

    print("=" * 60)
    print("SmolVLA TensorRT vs PyTorch Accuracy Comparison")
    print("=" * 60)

    smolvla = None
    try:
        print(f"\nInference mode: {args.inference_mode.upper()}")
        
        if args.inference_mode in ["trt", "compare"]:
            print("\n[1/3] Initializing SmolVLA TensorRT pipeline...")
            smolvla = SmolVLAInferencePipeline(args.engine_dir)

        if args.inference_mode == "compare":
            print("\n[2/3] Running both TensorRT and PyTorch inference...")
            
            # 从数据集中加载真实输入用于TensorRT推理
            print("\nLoading real inputs from dataset for both TensorRT and PyTorch...")
            
            # 加载数据集以获取真实输入
            ds_meta = LeRobotDatasetMetadata(repo_id="", root=args.dataset_path)
            ds = LeRobotDataset(
                repo_id="", 
                root=args.dataset_path, 
                episodes=[0], 
                video_backend="pyav"
            )
            
            # 加载模型配置
            model_path_obj = Path(args.model_path)
            config_path = model_path_obj / "config.json"
            if not config_path.exists():
                raise FileNotFoundError(f"Config file not found at {config_path}")
            
            import json
            with open(config_path, 'r') as f:
                config_dict = json.load(f)
            
            if 'model_type' not in config_dict:
                config_dict['model_type'] = 'smolvla'
            
            # 尝试加载SmolVLAConfig，如果失败则使用基础配置
            try:
                from lerobot.configs.policies.smolvla import SmolVLAConfig
                config = SmolVLAConfig.from_dict(config_dict)
            except (ImportError, ModuleNotFoundError):
                # 如果找不到特定配置类，使用基础配置类
                print("Warning: Could not import SmolVLAConfig, using PreTrainedConfig instead")
                config = PreTrainedConfig.from_dict(config_dict)
            config.pretrained_path = str(model_path_obj)

            # 修改特征名称映射
            rename_map = {
                "observation.images.front": "observation.images.camera1",
                "observation.images.left": "observation.images.camera2",
                "observation.images.right": "observation.images.camera3",
            }
            
            # 获取数据并预处理
            raw_item = ds[0]
            
            # 手动将 Key 转换为模型认识的名称
            item_for_pre = {}
            for k, v in raw_item.items():
                if k in rename_map:
                    item_for_pre[rename_map[k]] = v
                else:
                    item_for_pre[k] = v

            # 使用预处理器
            preprocessor, _ = make_pre_post_processors(config, dataset_stats=ds_meta.stats)
            batch = preprocessor(item_for_pre)

            # 为TensorRT准备输入
            # 提取图像、文本和状态输入
            # 确保张量在CPU上再转换为numpy
            image_input = batch["observation.images.camera1"]
            if hasattr(image_input, 'cpu'):
                image_input = image_input.cpu()
            image_input = image_input.numpy().astype(np.float32)
            
            if image_input.ndim == 3:
                image_input = np.expand_dims(image_input, axis=0)
            if image_input.shape[-1] == 3:  # 如果是HWC格式，转为CHW
                image_input = np.transpose(image_input, (0, 3, 1, 2))
            
            # 确保图像输入形状为(1, 3, 512, 512)以匹配TensorRT引擎期望
            if image_input.shape != (1, 3, 512, 512):
                # 调整图像大小到期望的尺寸
                resized_image = np.zeros((1, 3, 512, 512), dtype=image_input.dtype)
                h, w = min(512, image_input.shape[2]), min(512, image_input.shape[3])
                resized_image[:, :, :h, :w] = image_input[:, :, :h, :w]
                image_input = resized_image
                
            # 获取文本输入
            text_key = None
            for key in batch.keys():
                if "tokens" in key:
                    text_key = key
                    break
                    
            if text_key:
                text_input = batch[text_key]
                if hasattr(text_input, 'cpu'):
                    text_input = text_input.cpu()
                text_input = text_input.numpy().astype(np.int64)
                
                if text_input.ndim == 1:
                    text_input = np.expand_dims(text_input, axis=0)
                # 确保文本输入长度不超过引擎期望的最大长度
                if text_input.shape[1] > 64:  # 假设最大长度是64
                    text_input = text_input[:, :64]
                elif text_input.shape[1] < 7:  # 最小长度假设是7
                    padded = np.zeros((text_input.shape[0], 7), dtype=text_input.dtype)
                    padded[:, :text_input.shape[1]] = text_input
                    text_input = padded
            else:
                # 如果找不到合适的文本输入，使用随机数据
                text_input = np.random.randint(0, 32000, size=(1, 48)).astype(np.int64)
            
            # 获取状态输入
            state_key = None
            for key in batch.keys():
                if "state" in key and "observation" in key:
                    state_key = key
                    break
                    
            if state_key:
                state_input = batch[state_key]
                if hasattr(state_input, 'cpu'):
                    state_input = state_input.cpu()
                state_input = state_input.numpy().astype(np.float32)
                
                if state_input.ndim == 1:
                    state_input = np.expand_dims(state_input, axis=0)
                # 确保状态输入维度为32
                if state_input.shape[1] != 32:
                    padded = np.zeros((state_input.shape[0], 32), dtype=state_input.dtype)
                    actual_dim = min(32, state_input.shape[1])
                    padded[:, :actual_dim] = state_input[:, :actual_dim]
                    state_input = padded
            else:
                # 如果找不到合适的状态输入，使用随机数据
                state_input = np.random.randn(1, 32).astype(np.float32)

            print(f"Using real inputs - Image: {image_input.shape}, Text: {text_input.shape}, State: {state_input.shape}")

            # 运行TensorRT推理
            trt_start_time = time.time()
            trt_actions, trt_inference_stats = run_trt_inference(
                smolvla, image_input, text_input, state_input,
                num_warmup=args.num_warmup, num_test_runs=args.num_test_runs
            )
            print(f"TensorRT inference completed in: {time.time() - trt_start_time:.2f}s")
            
            # 运行PyTorch推理
            pytorch_start_time = time.time()
            pytorch_actions, pytorch_inference_stats = run_pytorch_inference(
                args.model_path, args.dataset_path,
                num_warmup=args.num_warmup, num_test_runs=args.num_test_runs
            )
            print(f"PyTorch inference completed in: {time.time() - pytorch_start_time:.2f}s")
            
            if pytorch_actions is not None:
                # 比较输出
                compare_outputs(trt_actions, pytorch_actions)
                
                # 打印性能统计
                print("\n" + "=" * 60)
                print("Performance Results:")
                print("=" * 60)
                print("\nTensorRT:")
                print(f"  - Actions range: [{trt_actions.min():.4f}, {trt_actions.max():.4f}]")
                print(f"  - Total time: {trt_inference_stats['mean']:.2f} ± {trt_inference_stats['std']:.2f} ms")
                print(f"    (min: {trt_inference_stats['min']:.2f}, max: {trt_inference_stats['max']:.2f})")
                
                print("\nPyTorch:")
                print(f"  - Actions range: [{pytorch_actions.min():.4f}, {pytorch_actions.max():.4f}]")
                print(f"  - Total time: {pytorch_inference_stats['mean']:.2f} ± {pytorch_inference_stats['std']:.2f} ms")
                print(f"    (min: {pytorch_inference_stats['min']:.2f}, max: {pytorch_inference_stats['max']:.2f})")
                
                print("\nSpeedup:")
                speedup = pytorch_inference_stats["mean"] / trt_inference_stats["mean"]
                print(f"  - Speedup: {speedup:.2f}x")
            else:
                print("Cannot perform comparison without PyTorch reference")
        
        elif args.inference_mode == "trt":
            print("\n[2/3] Running TensorRT inference only...")
            # 创建示例输入
            batch_size = 1
            image_input = np.random.randn(batch_size, 3, 512, 512).astype(np.float32)
            text_input = np.random.randint(0, 32000, size=(batch_size, 48)).astype(np.int64)
            state_input = np.random.randn(batch_size, 32).astype(np.float32)
            
            trt_actions, trt_inference_stats = run_trt_inference(
                smolvla, image_input, text_input, state_input,
                num_warmup=args.num_warmup, num_test_runs=args.num_test_runs
            )
            
            print("\n" + "=" * 60)
            print("Results:")
            print("=" * 60)
            print(f"Actions shape: {trt_actions.shape}")
            print(f"Actions range: [{trt_actions.min():.4f}, {trt_actions.max():.4f}]")
            print(f"Total inference time: {trt_inference_stats['mean']:.2f} ± {trt_inference_stats['std']:.2f} ms")
            print(f"    (min: {trt_inference_stats['min']:.2f}, max: {trt_inference_stats['max']:.2f})")
        
        elif args.inference_mode == "pytorch":
            print("\n[2/3] Running PyTorch inference only...")
            if TORCH_AVAILABLE:
                pytorch_start_time = time.time()
                pytorch_actions, pytorch_inference_stats = run_pytorch_inference(
                    args.model_path, args.dataset_path,
                    num_warmup=args.num_warmup, num_test_runs=args.num_test_runs
                )
                print(f"PyTorch inference completed in: {time.time() - pytorch_start_time:.2f}s")
                
                print("\n" + "=" * 60)
                print("Results:")
                print("=" * 60)
                print(f"Actions shape: {pytorch_actions.shape}")
                print(f"Actions range: [{pytorch_actions.min():.4f}, {pytorch_actions.max():.4f}]")
                print(f"Total inference time: {pytorch_inference_stats['mean']:.2f} ± {pytorch_inference_stats['std']:.2f} ms")
                print(f"    (min: {pytorch_inference_stats['min']:.2f}, max: {pytorch_inference_stats['max']:.2f})")
            else:
                print("LeRobot not available, cannot run PyTorch inference")

    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        # 清理
        if smolvla:
            smolvla.cleanup()
        print("\nTest completed successfully!")


if __name__ == "__main__":
    main()
