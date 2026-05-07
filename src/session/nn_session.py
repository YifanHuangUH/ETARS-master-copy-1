import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import numpy as np
import os
from typing import Dict, List, Union, Optional, Literal
from pathlib import Path
import logging

# 移除不存在的导入
# from ..utils.decomposer import decompose, recompose


class NnSession:
    def __init__(self, modules: Dict[str, 'NnModule'], ctx: 'Ctx'):
        self.modules = modules
        self.ctx = ctx

    def __getattr__(self, name):
        if name in self.modules:
            return self.modules[name]
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

    def __contains__(self, name):
        return name in self.modules


class Ctx:
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        # Initialize CUDA once
        self.cuda_initialized = True


class NnModule:
    def __init__(self):
        pass

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class OnnxModule(NnModule):
    def __init__(self, onnx_path: str, provider: str, provider_options: dict = None):
        super().__init__()
        import onnxruntime as ort
        
        # Load ONNX model
        if provider_options:
            self.sess = ort.InferenceSession(onnx_path, providers=[(provider, provider_options)])
        else:
            self.sess = ort.InferenceSession(onnx_path, providers=[provider])
        
        self.input_names = [inp.name for inp in self.sess.get_inputs()]
        self.output_names = [out.name for out in self.sess.get_outputs()]

    def forward(self, *args, **kwargs):
        # Prepare inputs
        inputs = {}
        if args:
            for i, arg in enumerate(args):
                inputs[self.input_names[i]] = arg
        inputs.update(kwargs)
        
        # Run inference
        outputs = self.sess.run(self.output_names, inputs)
        
        # Return outputs
        if len(outputs) == 1:
            return outputs[0]
        return tuple(outputs)


class TensorRTModule(NnModule):
    def __init__(self,
                 model_path: Optional[Path] = None,
                 provider: Literal["TRT"] = "TRT",
                 fix_dimensions: bool = False,
                 input_names: list = [],
                 output_names: list = [],
                 rundir: str = "sessionrundir",
                 use_provider_options: bool = False,
                 max_workspace_size: int = 1 << 30,  # 1GB 默认值
                 # --- Hugging Face options ---
                 hf_repo: Optional[str] = None,
                 hf_filename: str = "model.engine",  # 修改默认值为.engine
                 hf_revision: Optional[str] = None,
                 hf_token: Optional[str] = None,
                 hf_cache: Optional[str] = None):
        super().__init__()
        self.logger = trt.Logger(trt.Logger.WARNING)
        
        # 保存参数
        self.input_names = input_names
        self.output_names = output_names
        self.rundir = rundir
        self.max_workspace_size = max_workspace_size

        # 解析模型路径
        resolved_model_path = self.__resolve_model_path(
            model_path=model_path,
            hf_repo=hf_repo,
            hf_filename=hf_filename,
            hf_revision=hf_revision,
            hf_token=hf_token,
            hf_cache=hf_cache,
        )
        
        # 检查文件扩展名，决定是直接加载engine还是从onnx构建
        if str(resolved_model_path).endswith('.engine'):
            # 直接加载预构建的engine文件
            self.engine = self.__load_engine(resolved_model_path)
        else:
            # 从ONNX文件构建engine
            self.engine = self.__build_engine_from_onnx(resolved_model_path)
        
        # 获取输入输出信息
        if not self.input_names:
            self.input_names = []
            self.output_names = []
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    self.input_names.append(name)
                else:
                    self.output_names.append(name)
        
        # 初始化运行时状态
        self.current_batch_size = -1
        self.context = self.engine.create_execution_context()
        self.cuda_inputs = []
        self.cuda_outputs = []
        self.bindings = []
        
        print(f"Loaded TensorRT engine for {resolved_model_path.__str__().split('/')[-1]}")

    def __resolve_model_path(self,
                                 model_path: Optional[Path],
                                 hf_repo: Optional[str],
                                 hf_filename: str,
                                 hf_revision: Optional[str],
                                 hf_token: Optional[str],
                                 hf_cache: Optional[str]) -> Path:
        if hf_repo:
            try:
                from huggingface_hub import hf_hub_download
            except Exception as e:
                raise RuntimeError(
                    "huggingface_hub is required to load from Hugging Face. "
                    "Install with: pip install huggingface_hub"
                ) from e

            downloaded = hf_hub_download(
                repo_id=hf_repo,
                filename=hf_filename,
                revision=hf_revision,
                token=hf_token,
                cache_dir=hf_cache,
                local_files_only=False,
            )
            return Path(downloaded).expanduser()
        
        if model_path is None:
            raise ValueError("Provide either a local model_path or hf_repo + hf_filename.")
        return Path(model_path).expanduser()  # 确保路径展开波浪号
    
    def __load_engine(self, engine_path):
        """直接加载预构建的engine文件"""
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(self.logger)
            engine = runtime.deserialize_cuda_engine(f.read())
        return engine
    
    def __build_engine_from_onnx(self, onnx_path):
        """从ONNX文件构建engine"""
        # 创建builder和network
        builder = trt.Builder(self.logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        config = builder.create_builder_config()
        
        # 设置工作空间限制
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self.max_workspace_size)
        
        # 解析ONNX文件
        parser = trt.OnnxParser(network, self.logger)
        
        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                for error_idx in range(parser.num_errors):
                    print(parser.get_error(error_idx))
                raise RuntimeError(f"Failed to parse ONNX file {onnx_path}")
        
        # 构建engine
        serialized_engine = builder.build_serialized_network(network, config)
        if serialized_engine is None:
            raise RuntimeError(f"Failed to build TensorRT engine from {onnx_path}")
        
        runtime = trt.Runtime(self.logger)
        engine = runtime.deserialize_cuda_engine(serialized_engine)
        
        return engine

    def forward(self, *args, **kwargs):
        import ctypes
        from pycuda import gpuarray
        
        # Prepare inputs
        inputs = {}
        if args:
            for i, arg in enumerate(args):
                if i < len(self.input_names):
                    inputs[self.input_names[i]] = arg
        inputs.update(kwargs)

        # Allocate buffers based on actual input shapes
        num_bindings = self.engine.num_bindings if not hasattr(self.engine, 'num_io_tensors') else len(self.input_names) + len(self.output_names)
        bindings = [None] * num_bindings
        
        # Create a new context for each inference to handle dynamic shapes
        context = self.engine.create_execution_context()
        
        if hasattr(self.engine, 'num_io_tensors'):
            # New API: bind by name
            for name, data in inputs.items():
                if isinstance(data, np.ndarray):
                    data_t = data
                elif isinstance(data, list):
                    data_t = np.array(data)
                else:
                    data_t = data.cpu().numpy() if hasattr(data, 'cpu') else np.array(data)
                
                # Validate input shape before setting
                if any(dim < 0 for dim in data_t.shape):
                    raise ValueError(f"Negative dimension in input shape: {data_t.shape}")
                
                # Get the expected input shape from the engine
                engine_input_shape = self.engine.get_tensor_shape(name)
                
                # Special handling for empty tensor (shape ())
                if data_t.shape == () and len(engine_input_shape) > 0:
                    # Create a new array with the expected shape, filled with the scalar value
                    resolved_shape = []
                    for dim in engine_input_shape:
                        if dim == -1:
                            # For dynamic dimensions, use a default size of 1
                            resolved_shape.append(1)
                        else:
                            resolved_shape.append(dim)
                    # Now we can safely create an array with the resolved shape
                    data_t = np.full(resolved_shape, data_t.item() if data_t.ndim == 0 else data_t.flat[0], dtype=data_t.dtype)
                
                # Check if the input shape matches the expected number of dimensions
                if len(data_t.shape) != len(engine_input_shape):
                    print(f"Warning: Input shape mismatch for {name}. Expected {engine_input_shape}, got {data_t.shape}")
                    
                    # Handle different dimensional mismatches
                    if name == "image" and len(data_t.shape) == 5 and len(engine_input_shape) == 4:
                        # Special case for image: squeeze batch dimension if it's 1
                        if data_t.shape[0] == 1:
                            data_t = np.squeeze(data_t, axis=0)
                        else:
                            # Take the first item if batch size > 1
                            data_t = data_t[0]
                    elif name == "state" and len(data_t.shape) == 3 and len(engine_input_shape) == 2:
                        # Special case for state: squeeze first dimension if it's 1
                        if data_t.shape[0] == 1:
                            data_t = np.squeeze(data_t, axis=0)
                        else:
                            # Take the first item if batch size > 1
                            data_t = data_t[0]
                    elif name == "tokens" and len(data_t.shape) == 0:  # scalar
                        # For tokens, expand to proper shape with default sequence length
                        data_t = np.expand_dims(data_t, axis=0)  # Add sequence dim
                        data_t = np.expand_dims(data_t, axis=0)  # Add batch dim
                        # Then pad to minimum sequence length if needed
                        if data_t.shape[1] < 7:  # Minimum from error: [1,7]..[1,64]
                            pad_width = 7 - data_t.shape[1]
                            data_t = np.pad(data_t, ((0,0), (0, pad_width)), mode='constant', constant_values=0)
                    elif len(data_t.shape) < len(engine_input_shape):
                        # Expand dimensions to match
                        while len(data_t.shape) < len(engine_input_shape):
                            data_t = np.expand_dims(data_t, axis=0)
                    elif len(data_t.shape) > len(engine_input_shape):
                        # Try to remove singleton dimensions if they exist
                        # Only remove if they match the expected shape after removal
                        while len(data_t.shape) > len(engine_input_shape):
                            # Find and remove leading singleton dimensions
                            if data_t.shape[0] == 1:
                                data_t = np.squeeze(data_t, axis=0)
                            else:
                                # If we can't squeeze leading dims, try trailing dims
                                if data_t.shape[-1] == 1:
                                    data_t = np.squeeze(data_t, axis=-1)
                                else:
                                    break
                
                # Special handling for tokens to ensure minimum sequence length
                if name in ["tokens", "input_ids", "attention_mask"] and len(data_t.shape) >= 2:
                    # Ensure sequence length meets minimum requirement (at least 7 based on error)
                    if data_t.shape[1] < 7:
                        pad_width = 7 - data_t.shape[1]
                        data_t = np.pad(data_t, ((0,0), (0, pad_width)), mode='constant', constant_values=0)
                
                # Set input shape
                try:
                    context.set_input_shape(name, data_t.shape)
                except Exception as e:
                    print(f"Error setting input shape for {name} with shape {data_t.shape}: {e}")
                    print(f"Expected tensor shape: {engine_input_shape}")
                    
                    # Handle specific error conditions
                    if "satisfyProfile" in str(e) or "not satisfy any optimization profiles" in str(e):
                        # Extract the valid range from the error message
                        import re
                        range_match = re.search(r'Valid range for profile \d+: \[(\d+),(\d+)\]\.\.\[(\d+),(\d+)\]', str(e))
                        if range_match:
                            min_batch, min_seq, max_batch, max_seq = map(int, range_match.groups())
                            
                            # Adjust data_t to fit within profile bounds
                            target_shape = list(engine_input_shape)
                            
                            # Adjust batch dimension
                            if len(target_shape) > 0:
                                target_shape[0] = max(min_batch, min(max_batch, data_t.shape[0]))
                            
                            # Adjust sequence dimension
                            if len(target_shape) > 1:
                                target_shape[1] = max(min_seq, min(max_seq, data_t.shape[1] if len(data_t.shape) > 1 else 1))
                            
                            # Resize data_t to match target shape
                            if name in ["tokens", "input_ids", "attention_mask"]:
                                # Handle sequence data specially
                                if len(data_t.shape) == 1:
                                    # Add batch dimension if missing
                                    data_t = np.expand_dims(data_t, axis=0)
                                
                                # Ensure batch dimension is correct
                                if data_t.shape[0] != target_shape[0]:
                                    # Replicate the first sequence if needed
                                    if target_shape[0] > data_t.shape[0]:
                                        reps = target_shape[0] // data_t.shape[0] + (1 if target_shape[0] % data_t.shape[0] > 0 else 0)
                                        data_t = np.tile(data_t, (reps, 1))[:target_shape[0]]
                                    else:
                                        data_t = data_t[:target_shape[0]]
                                
                                # Handle sequence dimension
                                if len(target_shape) > 1 and len(data_t.shape) > 1:
                                    if data_t.shape[1] < target_shape[1]:
                                        # Pad with zeros
                                        pad_width = target_shape[1] - data_t.shape[1]
                                        data_t = np.pad(data_t, ((0,0), (0, pad_width)), mode='constant', constant_values=0)
                                    elif data_t.shape[1] > target_shape[1]:
                                        # Truncate
                                        data_t = data_t[:, :target_shape[1]]
                            
                            # Try to set the corrected shape
                            try:
                                context.set_input_shape(name, data_t.shape)
                            except Exception as e2:
                                print(f"Still unable to set shape after profile adjustment: {e2}")
                                raise
                        else:
                            # If we can't extract the range, use a default approach
                            print("Could not extract profile range from error message")
                            # Revert to a simple approach: set a standard shape
                            if name in ["tokens", "input_ids", "attention_mask"]:
                                # Ensure proper shape for tokens
                                if len(data_t.shape) == 1:
                                    data_t = np.expand_dims(data_t, axis=0)
                                # Ensure at least 7 tokens as per the error message
                                if data_t.shape[1] < 7:
                                    pad_width = 7 - data_t.shape[1]
                                    data_t = np.pad(data_t, ((0,0), (0, pad_width)), mode='constant', constant_values=0)
                                # Ensure we don't exceed 64 tokens
                                if data_t.shape[1] > 64:
                                    data_t = data_t[:, :64]
                                context.set_input_shape(name, data_t.shape)
                            else:
                                raise
                    elif "engineDims.nbDims" in str(e):
                        # Dimension count mismatch - try to reshape to match expected dimensions
                        expected_ndim = len(engine_input_shape)
                        current_ndim = len(data_t.shape)
                        
                        if current_ndim < expected_ndim:
                            # Add dimensions at the beginning
                            for _ in range(expected_ndim - current_ndim):
                                data_t = np.expand_dims(data_t, axis=0)
                        elif current_ndim > expected_ndim:
                            # Try to squeeze singleton dimensions
                            while len(data_t.shape) > expected_ndim:
                                squeezed = False
                                for i in range(len(data_t.shape)):
                                    if data_t.shape[i] == 1:
                                        data_t = np.squeeze(data_t, axis=i)
                                        squeezed = True
                                        break
                                if not squeezed:
                                    # If no singleton dimensions, take first slice along last axis
                                    data_t = data_t.take(indices=0, axis=-1)
                                    if len(data_t.shape) <= expected_ndim:
                                        break
                        
                        # Now try to set the adjusted shape
                        context.set_input_shape(name, data_t.shape)
                    else:
                        raise
                
                # Allocate buffer
                size = int(data_t.size)  # 确保是Python int类型
                dtype = data_t.dtype
                dtype_size = np.dtype(dtype).itemsize
                
                # Ensure positive buffer size
                buffer_size = max(1, int(size * dtype_size))  # 确保是Python int类型和正值
                d_input = cuda.mem_alloc(buffer_size)
                
                # Copy data to GPU
                cuda.memcpy_htod(d_input, data_t)
                
                # Get binding index
                binding_idx = self.engine.get_tensor_location(name)
                # Convert tensor location enum to int for indexing
                bindings_idx = int(binding_idx) if isinstance(binding_idx, trt.TensorLocation) else binding_idx
                if bindings_idx < len(bindings):
                    bindings[bindings_idx] = d_input
                
            # Allocate output buffers
            outputs_gpu = {}
            output_arrays = {}
            for name in self.output_names:
                # Get output shape from context
                out_shape = context.get_tensor_shape(name)
                
                # Handle dynamic dimensions if any remain
                # Replace any -1 values with reasonable defaults
                final_shape = []
                for dim in out_shape:
                    if dim == -1:
                        # For dynamic dimensions, use 1 as a fallback or derive from input if possible
                        final_shape.append(1)
                    else:
                        final_shape.append(dim)
                
                out_shape = tuple(final_shape)

                # Calculate size and allocate buffer
                size = int(np.prod(out_shape))  # 确保是Python int类型
                dtype = np.float32  # Assuming float32 output, adjust as needed
                dtype_size = np.dtype(dtype).itemsize
                
                # Ensure positive buffer size
                buffer_size = max(1, int(size * dtype_size))  # 确保是Python int类型和正值
                d_output = cuda.mem_alloc(buffer_size)
                
                binding_idx = self.engine.get_tensor_location(name)
                bindings_idx = int(binding_idx) if isinstance(binding_idx, trt.TensorLocation) else binding_idx
                if bindings_idx < len(bindings):
                    bindings[bindings_idx] = d_output
                
                outputs_gpu[name] = d_output
                output_arrays[name] = np.empty(out_shape, dtype=dtype)
            
            # Set input/output tensors
            for name in self.input_names + self.output_names:
                loc = self.engine.get_tensor_location(name)
                # The location is an enum, not an integer index for bindings array
                # In the new API, we set addresses using the tensor name directly
                bindings_idx = int(loc) if isinstance(loc, trt.TensorLocation) else loc
                if bindings_idx < len(bindings) and bindings[bindings_idx] is not None:
                    context.set_tensor_address(name, bindings[bindings_idx])
            
            # Execute
            success = context.execute_async_v3(0)  # 0 is the CUDA stream handle
            if not success:
                raise RuntimeError("TensorRT execution failed")
                
            # Synchronize
            cuda.Context.synchronize()
            
            # Copy outputs back to CPU
            for name, gpu_buffer in outputs_gpu.items():
                out_shape = output_arrays[name].shape
                size = int(output_arrays[name].size)  # 确保是Python int类型
                dtype = output_arrays[name].dtype
                
                cuda.memcpy_dtoh(output_arrays[name], gpu_buffer)
                
                # Free GPU memory
                gpu_buffer.free()
            
            # Return outputs - 确保正确返回值并转换为NumPy数组
            outputs_list = []
            for name in self.output_names:
                output_array = output_arrays[name]
                # 确保输出是NumPy数组
                if not isinstance(output_array, np.ndarray):
                    output_array = np.asarray(output_array)
                outputs_list.append(output_array)
            
            if len(outputs_list) == 1:
                return outputs_list[0]  # 返回单个数组而不是长度为1的列表
            return tuple(outputs_list)
        else:
            # Legacy API: bind by index
            for i, name in enumerate(self.input_names):
                if name in inputs:
                    data = inputs[name]
                    if isinstance(data, np.ndarray):
                        data_t = data
                    elif isinstance(data, list):
                        data_t = np.array(data)
                    else:
                        data_t = data.cpu().numpy() if hasattr(data, 'cpu') else np.array(data)
                    
                    # Allocate buffer
                    size = int(data_t.size)  # 确保是Python int类型
                    dtype = data_t.dtype
                    dtype_size = np.dtype(dtype).itemsize
                    
                    # Calculate buffer size
                    buffer_size = max(1, int(size * dtype_size))  # 确保是Python int类型和正值
                    d_input = cuda.mem_alloc(buffer_size)
                    
                    # Copy data to GPU
                    cuda.memcpy_htod(d_input, data_t)
                    
                    # Bind to context
                    binding_idx = self.engine.get_binding_index(name)
                    if binding_idx >= 0 and binding_idx < len(bindings):
                        context.set_binding_shape(binding_idx, data_t.shape)
                        bindings[binding_idx] = int(d_input)
            
            # Allocate output buffers
            outputs_gpu = {}
            output_arrays = {}
            for i, name in enumerate(self.output_names):
                # Get output binding dimensions
                binding_idx = self.engine.get_binding_index(name)
                dtype = trt.nptype(self.engine.get_binding_dtype(binding_idx))
                
                # Calculate size and allocate buffer
                out_shape = context.get_binding_shape(binding_idx)
                size = int(np.prod(out_shape))  # 确保是Python int类型
                dtype_size = np.dtype(dtype).itemsize
                
                buffer_size = max(1, int(size * dtype_size))  # 确保是Python int类型和正值
                d_output = cuda.mem_alloc(buffer_size)
                
                if binding_idx >= 0 and binding_idx < len(bindings):
                    bindings[binding_idx] = int(d_output)
                outputs_gpu[name] = d_output
                output_arrays[name] = np.empty(out_shape, dtype=dtype)
            
            # Set all bindings
            for i, binding in enumerate(bindings):
                if binding is not None:
                    if i < len(context.bindings):
                        context.bindings[i] = binding
            
            # Execute
            if self.engine.has_implicit_batch_dimension:
                success = context.execute_async_v2(bindings=context.bindings, stream_handle=0)
            else:
                success = context.execute_async_v3(0)
                
            if not success:
                raise RuntimeError("TensorRT execution failed")
                
            # Synchronize
            cuda.Context.synchronize()
            
            # Copy outputs back to CPU
            for name, gpu_buffer in outputs_gpu.items():
                binding_idx = self.engine.get_binding_index(name)
                dtype = trt.nptype(self.engine.get_binding_dtype(binding_idx))
                
                # Get actual output shape
                out_shape = context.get_binding_shape(binding_idx)
                actual_output = np.empty(out_shape, dtype=dtype)
                
                cuda.memcpy_dtoh(actual_output, gpu_buffer)
                output_arrays[name] = actual_output
            
            # Clean up GPU memory
            for i, binding in enumerate(bindings):
                if binding is not None:
                    # Skip unbinding for inputs since they are GPU pointers
                    pass
            
            # Return outputs - 确保正确返回值并转换为NumPy数组
            outputs_list = []
            for name in self.output_names:
                output_array = output_arrays[name]
                # 确保输出是NumPy数组
                if not isinstance(output_array, np.ndarray):
                    output_array = np.asarray(output_array)
                outputs_list.append(output_array)
            
            if len(outputs_list) == 1:
                return outputs_list[0]  # 返回单个数组而不是长度为1的列表
            return tuple(outputs_list)

    def cleanup(self):
        """Clean up resources to prevent segfaults"""
        try:
            if hasattr(self, 'stream') and self.stream:
                self.stream.synchronize()
        except:
            pass  # Ignore errors during cleanup


def decompose_recompose_factory(base_class):
    """
    A factory that creates a decorator to wrap a function with decompose/recompose logic.
    Since the decomposer module doesn't exist, this function does nothing.
    """
    def decorator(func):
        def wrapper(self, *args, **kwargs):
            # Just call the original function without decompose/recompose
            return func(self, *args, **kwargs)
        return wrapper
    return decorator