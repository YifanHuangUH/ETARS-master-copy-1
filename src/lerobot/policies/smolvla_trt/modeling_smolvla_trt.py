import os
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from transformers import AutoTokenizer
from huggingface_hub import hf_hub_download


class SmolVLAPolicyTrt(nn.Module):
    """
    A specialized policy class for TensorRT inference with multi-image support.
    This class is designed to handle multiple camera inputs efficiently using TensorRT engines.
    """
    
    # 移除PolicyType引用，直接使用字符串或移除
    name = "smolvla_trt"
    
    def __init__(self, config: dict, ds_meta: dict, repo: str):
        super().__init__()
        self.config = config
        self.ds_meta = ds_meta
        self.repo = repo
        
        # Load TensorRT engines
        self._load_tensorrt_engines()
        
        # Initialize other components
        self._setup_components()
        
    def _load_tensorrt_engines(self):
        """Load the 9 TensorRT engines as shown in the example"""
        import tensorrt as trt
        
        # Define engine names
        engine_names = [
            "smolvlm_expert_prefill.engine",
            "smolvlm_expert_decode.engine", 
            "smolvlm_text.engine",
            "smolvlm_vision.engine",
            "state_projector.engine",
            "action_in_projector.engine",
            "action_out_projector.engine",
            "time_in_projector.engine",
            "time_out_projector.engine"
        ]
        
        self.engines = {}
        for engine_name in engine_names:
            engine_path = os.path.join(self.repo, engine_name)
            if not os.path.exists(engine_path):
                raise FileNotFoundError(f"Engine file not found: {engine_path}")
            
            # Load the TensorRT engine - 使用runtime方式加载
            with open(engine_path, 'rb') as f:
                engine_data = f.read()
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            engine = runtime.deserialize_cuda_engine(engine_data)
            self.engines[engine_name.replace(".engine", "")] = engine
            
        print(f"Loaded {len(self.engines)} TensorRT engines")
    
    def _setup_components(self):
        """Initialize additional components required by the model"""
        # Setup tokenizer if needed
        if hasattr(self.config, 'tokenizer_name'):
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.tokenizer_name)
        else:
            # Try to download the tokenizer
            try:
                tokenizer_config_path = hf_hub_download(
                    repo_id=self.config.pretrained_path,
                    filename="tokenizer/tokenizer_config.json"
                )
                tokenizer_path = os.path.dirname(tokenizer_config_path)
                self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            except:
                self.tokenizer = None
        
        # Setup position embeddings if needed
        # 定义SinusoidalPosEmb类以避免导入错误
        class SinusoidalPosEmb(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.dim = dim

            def forward(self, x):
                device = x.device
                half_dim = self.dim // 2
                emb = torch.log(torch.tensor(10000.)) / (half_dim - 1)
                emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
                emb = x[:, None] * emb[None, :]
                emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
                return emb
        
        self.time_embeddings = SinusoidalPosEmb(
            dim=getattr(self.config, 'time_embedding_dim', 64)
        )
        
    def forward(self):
        raise NotImplementedError("Use select_action for inference")
    
    def select_action(self, batch: Dict[str, torch.Tensor], noise: Optional[torch.Tensor] = None):
        """
        Select action using the loaded TensorRT engines.
        This method handles multi-image inputs as shown in the example.
        """
        # Extract images from batch
        image_keys = [k for k in batch.keys() if 'image' in k and 'padding_mask' not in k]
        images = [batch[k] for k in image_keys if k in batch]
        
        # Process images
        processed_images = []
        for img in images:
            # Ensure the image has the right shape
            if img.ndim == 3:
                img = img.unsqueeze(0)  # Add batch dimension if missing
            if img.shape[-1] == 3:  # If channel is last, move to first
                img = img.permute(0, 3, 1, 2)
            processed_images.append(img)
        
        # Get language tokens if available
        lang_tokens = batch.get('observation.language.tokens')
        lang_masks = batch.get('observation.language.attention_mask')
        
        # Get state if available
        state = batch.get('observation.state', batch.get('obs.state'))
        
        # Call the TensorRT engines
        return self._execute_tensorrt_inference(
            processed_images, lang_tokens, lang_masks, state, noise
        )
    
    def _execute_tensorrt_inference(self, images, lang_tokens, lang_masks, state, noise):
        """
        Execute inference using the loaded TensorRT engines
        """
        # This is a placeholder implementation
        # In a real implementation, you would call the individual engines
        # and coordinate the multi-modal processing
        
        # For now, we'll return a dummy tensor with the expected shape
        # In a full implementation, this would actually call the TensorRT engines
        batch_size = images[0].shape[0] if images else 1
        action_dim = getattr(self.config, 'action_dim', 7)  # Default to 7D actions
        
        # Placeholder: return random actions shaped appropriately
        # In a real implementation, this would use the TensorRT engines
        return torch.randn(batch_size, action_dim)
    
    def prepare_images(self, batch):
        """
        Prepare images according to the model's requirements
        """
        # Extract all image tensors from the batch
        image_keys = [k for k in batch.keys() if 'image' in k and 'padding_mask' not in k]
        images = [batch[k] for k in image_keys if k in batch]
        
        # Process each image
        processed_images = []
        img_masks = []
        
        for img in images:
            # Handle 5D tensors (time dimension)
            if img.ndim == 5:
                img = img[:, -1, :, :, :]  # Take last time step
            
            # Resize if needed
            if hasattr(self.config, 'resize_imgs_with_padding'):
                from src.session.vision import resize_with_pad
                img = resize_with_pad(img, *self.config.resize_imgs_with_padding, pad_value=0)
            
            # Normalize to [-1, 1] range for SigLIP
            img = img * 2.0 - 1.0
            
            # Ensure correct dimensions
            if img.ndim == 3:
                img = img.unsqueeze(0)
            
            # Get corresponding mask
            bsize = img.shape[0]
            device = img.device
            mask_key = [k for k in batch.keys() if k.startswith(image_keys[len(processed_images)] + "_padding_mask")]
            if mask_key:
                mask = batch[mask_key[0]].bool()
            else:
                mask = torch.ones(bsize, dtype=torch.bool, device=device)
            
            processed_images.append(img)
            img_masks.append(mask)
        
        return processed_images, img_masks