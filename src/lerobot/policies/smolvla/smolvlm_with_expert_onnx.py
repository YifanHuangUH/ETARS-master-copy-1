import numpy as np
from pathlib import Path
from src.session.nn_session import OnnxModule, TensorRTModule
from typing import Union, Optional

from transformers import AutoProcessor

try:
    import tensorrt as trt
except ImportError:
    trt = None


class SmolVLMWithExpertModelOnnx:
    def __init__(self, hf_repo: Optional[str] = None):
        self.model_id = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
        self.hf_repo = hf_repo

        self.processor = AutoProcessor.from_pretrained(self.model_id)

        # Outputs are (vlm_emb, exp_emb, kv_cache...)
        # super.__init__()

    def get_vlme_module(self, device, repo):
        if device == "TRT":
            from src.session.nn_session import TensorRTModule
            self.vlm_module_prefill = TensorRTModule(
                model_path=f"{repo}/smolvlm_expert_prefill.engine"
            )
            self.vlm_module_decode = TensorRTModule(
                model_path=f"{repo}/smolvlm_expert_decode.engine"
            )
        else:  # For CPU and ET devices
            from src.session.nn_session import OnnxModule
            # 直接使用传入的路径，假设用户提供了正确的文件扩展名
            ext = ".onnx" if device == "CPU" else ".etg"
            self.vlm_module_prefill = OnnxModule(
                onnx_path=f"{repo}/smolvlm_vision{ext}",
                provider="CPUExecutionProvider" if device == "CPU" else "ETGlowExecutionProvider",
                provider_options=None
            )
            self.vlm_module_decode = OnnxModule(
                onnx_path=f"{repo}/smolvlm_vision{ext}",
                provider="CPUExecutionProvider" if device == "CPU" else "ETGlowExecutionProvider",
                provider_options=None
            )
        return self

    def get_text_encoder_module(self, model_path, provider):
        if provider == "TRT":
            from src.session.nn_session import TensorRTModule
            module = TensorRTModule(
                model_path=model_path,
                hf_repo=self.hf_repo,
                hf_filename="smolvlm_text.engine",  # 使用engine文件
                provider=provider,
                fix_dimensions=False,
                input_names=[],
                output_names=[],
            )
        else:
            from src.session.nn_session import OnnxModule
            # 根据传入路径构建正确的ONNX文件路径
            # 如果model_path是目录，则添加正确的文件名
            from pathlib import Path
            path_obj = Path(model_path)
            if path_obj.is_dir():
                # 如果传入的是目录路径，添加正确的文件名
                onnx_path = str(path_obj / "smolvlm_text.onnx")
            elif isinstance(model_path, str) and model_path.endswith('.onnx'):
                # 如果已经是.onnx文件，直接使用
                onnx_path = model_path
            else:
                # 否则添加.onnx后缀
                onnx_path = str(path_obj.with_suffix('.onnx'))

            module = OnnxModule(
                onnx_path=onnx_path,
                provider="CPUExecutionProvider" if provider == "CPU" else "ETGlowExecutionProvider",
                provider_options=None
            )
        # Place to fill onnx_symbols
        return module

    def get_visual_module(self, model_path: Optional[Path] = None, provider="CPU") -> Union[OnnxModule, TensorRTModule]:
        if provider == "TRT":
            from src.session.nn_session import TensorRTModule
            # 返回TensorRTModule实例
            module = TensorRTModule(
                model_path=model_path,
                hf_repo=self.hf_repo,
                hf_filename="smolvlm_vision.engine",  # 使用engine文件
                provider=provider,
                fix_dimensions=False,
                input_names=[],
                output_names=[],
            )
            # 不设置onnx_symbols和num_layers，因为这是TensorRTModule
        else:
            from src.session.nn_session import OnnxModule
            # 根据传入路径构建正确的ONNX文件路径
            # 如果model_path是目录，则添加正确的文件名
            from pathlib import Path
            if model_path and Path(model_path).is_dir():
                # 如果传入的是目录路径，添加正确的文件名
                onnx_path = str(Path(model_path) / "smolvlm_vision.onnx")
            elif model_path and isinstance(model_path, str) and model_path.endswith('.onnx'):
                # 如果已经是.onnx文件，直接使用
                onnx_path = model_path
            elif model_path:
                # 否则添加.onnx后缀
                path_obj = Path(model_path)
                onnx_path = str(path_obj.with_suffix('.onnx'))
            else:
                onnx_path = ""

            module = OnnxModule(
                onnx_path=onnx_path,
                provider="CPUExecutionProvider" if provider == "CPU" else "ETGlowExecutionProvider",
                provider_options=None
            )
            module.onnx_symbols = {}
            module.num_layers = 12

        return module

    def forward(
        self,
        vlm_embeds,
        expert_embeds,
        attention_mask,
        position_ids,
        fill_kv_cache=True,  # Don't know what to do with that yet
        past_key_values=None,
    ):
        # 检查当前是否为TensorRT模式
        is_trt_mode = hasattr(self, 'vlm_module_prefill') and type(self.vlm_module_prefill).__name__ == 'TensorRTModule'

        if is_trt_mode:
            # TRT模式下，需要获取正确的输入张量名称
            input_feed = {}

            # 获取实际的输入张量名称
            if hasattr(self.vlm_module_prefill, 'engine'):
                for idx in range(self.vlm_module_prefill.engine.num_io_tensors):
                    tensor_name = self.vlm_module_prefill.engine.get_tensor_name(idx)
                    if self.vlm_module_prefill.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
                        if 'vlm_embeds' in tensor_name.lower() or 'input' in tensor_name.lower():
                            input_feed[tensor_name] = vlm_embeds
                        elif 'expert_embeds' in tensor_name.lower() or 'expert' in tensor_name.lower():
                            input_feed[tensor_name] = expert_embeds
                        elif 'attention_mask' in tensor_name.lower() or 'mask' in tensor_name.lower():
                            input_feed[tensor_name] = attention_mask
                        elif 'position_ids' in tensor_name.lower() or 'pos' in tensor_name.lower():
                            input_feed[tensor_name] = position_ids
            else:
                # 如果无法获取引擎信息，使用默认名称
                input_feed = {
                    "vlm_embeds": vlm_embeds,
                    "expert_embeds": expert_embeds,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                }
        else:
            # 非TRT模式，使用原来的逻辑
            input_feed = {
                "vlm_embeds": vlm_embeds,
                "expert_embeds": expert_embeds,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
            }

        if past_key_values is not None:
            # Check if the number of provided KV tensors matches what the model expects
            # Subtract the 4 main inputs (in case of onnx module it's 3)
            decode_input_names = self.vlm_module_decode.input_names
            num_expected_kv_inputs = len(decode_input_names) - 3 if hasattr(self.vlm_module_decode, 'input_names') else 0
            
            # 对于TRT模式，需要单独处理
            if is_trt_mode and hasattr(self.vlm_module_decode, 'engine'):
                num_total_inputs = self.vlm_module_decode.engine.num_io_tensors
                num_regular_inputs = 4  # vlm_embeds, expert_embeds, attention_mask, position_ids
                num_expected_kv_inputs = max(0, num_total_inputs - num_regular_inputs)
            
            if len(past_key_values) != num_expected_kv_inputs:
                # 修正计算逻辑
                expected_count = max(0, num_expected_kv_inputs) if num_expected_kv_inputs > 0 else len(past_key_values)
                if len(past_key_values) != expected_count:
                    raise ValueError(
                        f"Incorrect number of past_key_values provided. "
                        f"Expected {expected_count}, but got {len(past_key_values)}."
                    )

            for i in range(0, len(past_key_values), 2):
                layer_idx = i // 2
                if is_trt_mode:
                    # TRT模式下需要查找实际的KV张量名称
                    key_tensor_name = f"past_key_{layer_idx}" if f"past_key_{layer_idx}" in decode_input_names else None
                    val_tensor_name = f"past_value_{layer_idx}" if f"past_value_{layer_idx}" in decode_input_names else None
                    
                    # 如果没找到特定命名的张量，尝试查找KV相关的张量名
                    if not key_tensor_name or not val_tensor_name:
                        all_input_names = []
                        if hasattr(self.vlm_module_decode, 'engine'):
                            for idx in range(self.vlm_module_decode.engine.num_io_tensors):
                                tensor_name = self.vlm_module_decode.engine.get_tensor_name(idx)
                                if self.vlm_module_decode.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
                                    all_input_names.append(tensor_name)
                        
                        for name in all_input_names:
                            if f"key_{layer_idx}" in name or f"_k_{layer_idx}" in name or f"k_{layer_idx}" in name:
                                key_tensor_name = name
                            elif f"value_{layer_idx}" in name or f"_v_{layer_idx}" in name or f"v_{layer_idx}" in name:
                                val_tensor_name = name
                        
                    if key_tensor_name:
                        input_feed[key_tensor_name] = past_key_values[i]
                    if val_tensor_name:
                        input_feed[val_tensor_name] = past_key_values[i + 1]
                else:
                    input_feed[f"past_key_{layer_idx}"] = past_key_values[i]
                    input_feed[f"past_value_{layer_idx}"] = past_key_values[i + 1]

            if is_trt_mode:
                # TRT模式下可能不需要移除vlm_embeds，取决于具体模型结构
                pass
            else:
                input_feed.pop(
                    "vlm_embeds"
                )  # because onnx exporter prunes node that have None as input

            if is_trt_mode:
                outputs_embeds, *past_key_values = self.vlm_module_decode(**input_feed)
            else:
                outputs_embeds, *past_key_values = self.vlm_module_decode(**input_feed)
        else:
            if is_trt_mode:
                outputs_embeds, *past_key_values = self.vlm_module_prefill(**input_feed)
            else:
                outputs_embeds, *past_key_values = self.vlm_module_prefill(**input_feed)

        return outputs_embeds, past_key_values
