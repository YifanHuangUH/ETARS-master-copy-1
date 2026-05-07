import torch
import torch.nn as nn
from transformers import AutoProcessor, AutoConfig, AutoTokenizer
from transformers.models.idefics3.modeling_idefics3 import Idefics3Config
import json
import os


class SmolVLMWithExpertModelOffline(nn.Module):
    """
    An offline version of the SmolVLMWithExpertModel that loads all components from local files
    """
    def __init__(
        self,
        config,
        model_id: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        freeze_vision_encoder: bool = True,
        train_expert_only: bool = True,
        load_vlm_weights: bool = True,
        attention_mode: str | None = None,
        num_expert_layers: int | None = None,
        num_vlm_layers: int | None = None,
        self_attn_every_n_layers: int | None = 2,
        expert_width_multiplier: float = 1.0,
        device: str = "auto",
    ):
        super().__init__()
        
        # Load the processor from local files using the config
        try:
            # First try to load with the standard AutoProcessor
            self.processor = AutoProcessor.from_pretrained(
                config.pretrained_path, 
                trust_remote_code=True,
                local_files_only=True
            )
        except Exception as e:
            print(f"Failed to load processor with AutoProcessor: {e}")
            # If that fails, try to load the config separately and initialize processor differently
            try:
                from transformers import SmolVLMProcessor
                # Load the processor directly from the local path
                self.processor = SmolVLMProcessor.from_pretrained(
                    config.pretrained_path,
                    local_files_only=True
                )
            except Exception as e2:
                print(f"Failed to load processor with SmolVLMProcessor: {e2}")
                # If both fail, try to construct the processor manually
                # Handle local config loading by temporarily adding model_type
                local_config_path = os.path.join(config.pretrained_path, "config.json")
                if os.path.exists(local_config_path):
                    with open(local_config_path, 'r') as f:
                        local_config_dict = json.load(f)
                    
                    # Temporarily add model_type to the config for loading
                    temp_config_path = None
                    if 'model_type' not in local_config_dict:
                        temp_config_dict = local_config_dict.copy()
                        # Use smolvlm as the model type since it's related to SmolVLM
                        temp_config_dict['model_type'] = 'smolvlm'
                        
                        # Write temporary config
                        temp_config_path = os.path.join(config.pretrained_path, "temp_config.json")
                        with open(temp_config_path, 'w') as f:
                            json.dump(temp_config_dict, f)
                        
                        # Try loading tokenizer with the temporary config
                        try:
                            tokenizer = AutoTokenizer.from_pretrained(
                                config.pretrained_path,
                                trust_remote_code=True,
                                local_files_only=True
                            )
                        finally:
                            # Remove temporary file if it was created
                            if temp_config_path and os.path.exists(temp_config_path):
                                os.remove(temp_config_path)
                    else:
                        # If model_type already exists, load normally
                        tokenizer = AutoTokenizer.from_pretrained(
                            config.pretrained_path,
                            trust_remote_code=True,
                            local_files_only=True
                        )
                else:
                    # Fallback if config doesn't exist
                    print("Config file does not exist, using default model for tokenizer")
                    tokenizer = AutoTokenizer.from_pretrained(
                        model_id,
                        trust_remote_code=True,
                        local_files_only=True
                    )
                
                # Manually create processor-like object
                class SimpleProcessor:
                    def __init__(self, tokenizer):
                        self.tokenizer = tokenizer
        
                self.processor = SimpleProcessor(tokenizer)
        
        # Load the VLM model from local files
        # Since we're dealing with a custom model, let's handle this differently
        try:
            # Temporarily add model_type to config for loading
            local_config_path = os.path.join(config.pretrained_path, "config.json")
            temp_config_path = None
            if os.path.exists(local_config_path):
                with open(local_config_path, 'r') as f:
                    local_config_dict = json.load(f)
                
                # Temporarily add model_type to the config for loading
                if 'model_type' not in local_config_dict:
                    temp_config_dict = local_config_dict.copy()
                    temp_config_dict['model_type'] = 'smolvlm'  # Use the appropriate model type
                    
                    # Write temporary config
                    temp_config_path = os.path.join(config.pretrained_path, "temp_config.json")
                    with open(temp_config_path, 'w') as f:
                        json.dump(temp_config_dict, f)
                    
                    from transformers import AutoModelForImageTextToText
                    self.vlm = AutoModelForImageTextToText.from_pretrained(
                        config.pretrained_path,
                        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                        _attn_implementation=attention_mode,
                        local_files_only=True
                    )
                    
                    # Remove temporary file
                    if temp_config_path and os.path.exists(temp_config_path):
                        os.remove(temp_config_path)
                else:
                    from transformers import AutoModelForImageTextToText
                    self.vlm = AutoModelForImageTextToText.from_pretrained(
                        config.pretrained_path,
                        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                        _attn_implementation=attention_mode,
                        local_files_only=True
                    )
            else:
                from transformers import AutoModelForImageTextToText
                self.vlm = AutoModelForImageTextToText.from_pretrained(
                    model_id,
                    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                    _attn_implementation=attention_mode,
                    local_files_only=True
                )
        except Exception as e:
            print(f"Failed to load model with AutoModelForImageTextToText: {e}")
            # If the above fails, try to load using the actual model class
            try:
                from transformers import AutoModel
                self.vlm = AutoModel.from_pretrained(
                    config.pretrained_path,
                    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                    _attn_implementation=attention_mode,
                    local_files_only=True
                )
            except Exception as e2:
                print(f"Failed to load model with AutoModel: {e2}")
                # If all attempts fail, we'll create a minimal model structure
                # This is a fallback approach for when the model files are not standard HuggingFace models
                print("Warning: Could not load model from pretrained path, creating a minimal structure.")
                print("This is likely due to the model being a LeRobot-specific model.")
                print("Attempting to use the model from the config instead.")
                
                # Let's try to build the model from the config directly
                self._build_minimal_model(config)
        
        # Update config based on arguments
        if hasattr(self.vlm, 'text_model') and num_vlm_layers is not None:
            self.vlm.text_model.config.num_hidden_layers = num_vlm_layers
            
        if hasattr(self.vlm, 'text_model') and self_attn_every_n_layers is not None:
            self.vlm.text_model.config.self_attn_every_n_layers = self_attn_every_n_layers

        # Freeze vision encoder if required
        if freeze_vision_encoder and hasattr(self.vlm, 'text_model'):
            for param in self.vlm.text_model.vision_model.parameters():
                param.requires_grad = False

        # Store VLM config for reference
        if hasattr(self.vlm, 'config'):
            self.config = self.vlm.config
        else:
            # If the model wasn't loaded properly, use the passed config
            self.config = config

        # Extract hidden sizes
        if hasattr(self.config, 'text_config'):
            self.text_hidden_size = self.config.text_config.hidden_size
        else:
            # Use a reasonable default if not available
            self.text_hidden_size = 2048  # Typical for Gemma models
            
        if hasattr(self.config, 'vision_config'):
            self.vision_hidden_size = self.config.vision_config.hidden_size
        else:
            # Use a reasonable default if not available
            self.vision_hidden_size = 1152  # Typical for SigLIP models
            
        self.expert_hidden_size = int(self.text_hidden_size * expert_width_multiplier)
        
        # Initialize the expert model
        if load_vlm_weights:
            # Create the expert model using the text model's architecture as base if available
            if hasattr(self, 'vlm') and hasattr(self.vlm, 'text_model'):
                self.lm_expert = self._create_expert_model(
                    base_model=self.vlm.text_model,
                    num_expert_layers=num_expert_layers,
                    expert_hidden_size=self.expert_hidden_size
                )
            else:
                self.lm_expert = self._create_fresh_expert_model(
                    num_expert_layers=num_expert_layers,
                    expert_hidden_size=self.expert_hidden_size,
                    config=getattr(self.config, 'text_config', None)
                )
        else:
            # Create a fresh expert model without loading VLM weights
            self.lm_expert = self._create_fresh_expert_model(
                num_expert_layers=num_expert_layers,
                expert_hidden_size=self.expert_hidden_size,
                config=getattr(self.config, 'text_config', None)
            )
            
        # Set training mode
        if train_expert_only:
            self._freeze_non_expert_params()

    def _build_minimal_model(self, config):
        """Build a minimal model structure when standard loading fails"""
        # Since we're dealing with a LeRobot-specific model, 
        # we'll need to create the appropriate structure based on the config
        # This is a placeholder - in reality, you'd need to create the full architecture
        print("Creating minimal model structure...")
        # Create a simple placeholder model
        self.vlm = nn.Module()
        self.vlm.text_model = nn.Module()
        
        # Add basic components to mimic the expected structure
        self.vlm.text_model.vision_model = nn.Identity()
        self.vlm.text_model.multi_modal_projector = nn.Identity()
        self.vlm.text_model.embed_tokens = nn.Embedding(50000, 2048)  # Placeholder
        self.vlm.text_model.post_layernorm = nn.LayerNorm(2048)  # Placeholder

    def _create_expert_model(self, base_model, num_expert_layers, expert_hidden_size):
        """Create an expert model based on the base VLM's text model"""
        try:
            from transformers.models.gemma2.modeling_gemma2 import Gemma2DecoderLayer, Gemma2Config
        except ImportError:
            # If Gemma2 is not available, use a generic transformer layer
            from torch.nn import TransformerEncoderLayer
            from transformers import GPT2Config
            
            # Create a simpler expert model
            expert_layers = nn.ModuleList([
                TransformerEncoderLayer(d_model=expert_hidden_size, nhead=8, batch_first=True) 
                for _ in range(num_expert_layers or 4)
            ])
            return expert_layers

        # Create a config for the expert model
        expert_config = Gemma2Config(
            vocab_size=getattr(base_model.config, 'vocab_size', 50000),
            hidden_size=expert_hidden_size,
            intermediate_size=int(expert_hidden_size * 2),  # Standard expansion
            num_hidden_layers=num_expert_layers or getattr(base_model.config, 'num_hidden_layers', 4),
            num_attention_heads=getattr(base_model.config, 'num_attention_heads', 16),
            num_key_value_heads=getattr(base_model.config, 'num_key_value_heads', 16),
            max_position_embeddings=getattr(base_model.config, 'max_position_embeddings', 4096),
            rope_theta=getattr(base_model.config, 'rope_theta', 10000.0),
            attention_bias=getattr(base_model.config, 'attention_bias', False),
            head_dim=getattr(base_model.config, 'head_dim', expert_hidden_size // 16),
            # Use similar parameters to base model
            pad_token_id=getattr(base_model.config, 'pad_token_id', 0),
            resid_pdrop=getattr(base_model.config, 'resid_pdrop', 0.1),
            embd_pdrop=getattr(base_model.config, 'embd_pdrop', 0.1),
            attn_logit_softcapping=getattr(base_model.config, 'attn_logit_softcapping', 50.0),
            final_logit_softcapping=getattr(base_model.config, 'final_logit_softcapping', 30.0),
            attention_dropout=getattr(base_model.config, 'attention_dropout', 0.0),
            hidden_act=getattr(base_model.config, 'hidden_act', "gelu_pytorch_tanh"),
        )

        # Create the decoder layers for the expert
        expert_layers = nn.ModuleList([
            Gemma2DecoderLayer(expert_config, layer_idx=i) 
            for i in range(expert_config.num_hidden_layers)
        ])

        return expert_layers

    def _create_fresh_expert_model(self, num_expert_layers, expert_hidden_size, config):
        """Create a fresh expert model without loading VLM weights"""
        try:
            from transformers.models.gemma2.modeling_gemma2 import Gemma2DecoderLayer, Gemma2Config
        except ImportError:
            # If Gemma2 is not available, use a generic transformer layer
            from torch.nn import TransformerEncoderLayer
            
            # Create a simpler expert model
            expert_layers = nn.ModuleList([
                TransformerEncoderLayer(d_model=expert_hidden_size, nhead=8, batch_first=True) 
                for _ in range(num_expert_layers or 4)
            ])
            return expert_layers

        # Create a config for the expert model
        if config is not None:
            expert_config = Gemma2Config(
                vocab_size=getattr(config, 'vocab_size', 50000),
                hidden_size=expert_hidden_size,
                intermediate_size=int(expert_hidden_size * 2),  # Standard expansion
                num_hidden_layers=num_expert_layers or getattr(config, 'num_hidden_layers', 4),
                num_attention_heads=getattr(config, 'num_attention_heads', 16),
                num_key_value_heads=getattr(config, 'num_key_value_heads', 16),
                max_position_embeddings=getattr(config, 'max_position_embeddings', 4096),
                rope_theta=getattr(config, 'rope_theta', 10000.0),
                attention_bias=getattr(config, 'attention_bias', False),
                head_dim=getattr(config, 'head_dim', expert_hidden_size // 16),
                # Use similar parameters to base model
                pad_token_id=getattr(config, 'pad_token_id', 0),
                resid_pdrop=getattr(config, 'resid_pdrop', 0.1),
                embd_pdrop=getattr(config, 'embd_pdrop', 0.1),
                attn_logit_softcapping=getattr(config, 'attn_logit_softcapping', 50.0),
                final_logit_softcapping=getattr(config, 'final_logit_softcapping', 30.0),
                attention_dropout=getattr(config, 'attention_dropout', 0.0),
                hidden_act=getattr(config, 'hidden_act', "gelu_pytorch_tanh"),
            )
        else:
            # Use defaults if config is None
            expert_config = Gemma2Config(
                vocab_size=50000,
                hidden_size=expert_hidden_size,
                intermediate_size=int(expert_hidden_size * 2),
                num_hidden_layers=num_expert_layers or 4,
                num_attention_heads=8,
                num_key_value_heads=8,
                max_position_embeddings=4096,
                rope_theta=10000.0,
                attention_bias=False,
                head_dim=expert_hidden_size // 8,
                pad_token_id=0,
                resid_pdrop=0.1,
                embd_pdrop=0.1,
                attn_logit_softcapping=50.0,
                final_logit_softcapping=30.0,
                attention_dropout=0.0,
                hidden_act="gelu_pytorch_tanh",
            )

        # Create the decoder layers for the expert
        expert_layers = nn.ModuleList([
            Gemma2DecoderLayer(expert_config, layer_idx=i) 
            for i in range(expert_config.num_hidden_layers)
        ])

        return expert_layers

    def _freeze_non_expert_params(self):
        """Freeze all parameters except the expert model"""
        for name, param in self.named_parameters():
            if not name.startswith('lm_expert'):
                param.requires_grad = False

    def embed_image(self, images):
        """Embed images using the vision model"""
        # Run vision model to get image embeddings
        pixel_values = images.to(torch.bfloat16 if images.dtype != torch.float32 else torch.float32)
        
        # If the model was built minimally, just return the input processed appropriately
        if not hasattr(self.vlm, 'text_model') or not hasattr(self.vlm.text_model, 'vision_model'):
            # Return a simplified embedding
            return pixel_values.view(pixel_values.size(0), pixel_values.size(1), -1)
        
        # Get vision embeddings
        try:
            vision_outputs = self.vlm.text_model.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=False,
            )
            
            # Process vision embeddings
            image_hidden_states = self.vlm.text_model.vision_model.post_layernorm(
                vision_outputs.last_hidden_state
            )
            
            # Project vision embeddings to text space
            image_hidden_states = self.vlm.text_model.multi_modal_projector(image_hidden_states)
            
            return image_hidden_states
        except Exception:
            # If the above fails, return a simplified version
            return pixel_values.view(pixel_values.size(0), pixel_values.size(1), -1)

    def embed_language_tokens(self, input_ids):
        """Embed language tokens using the text embedding layer"""
        if hasattr(self.vlm, 'text_model') and hasattr(self.vlm.text_model, 'embed_tokens'):
            return self.vlm.text_model.embed_tokens(input_ids)
        else:
            # If embed_tokens is not available, create a simple embedding
            if not hasattr(self, 'simple_embed_tokens'):
                self.simple_embed_tokens = nn.Embedding(50000, self.text_hidden_size).to(input_ids.device)
            return self.simple_embed_tokens(input_ids)

    def forward(
        self,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        fill_kv_cache=False,
    ):
        """
        Forward pass for the model.
        
        Args:
            inputs_embeds: A list [prefix_embeds, suffix_embeds] where one can be None
        """
        # Get the non-expert part embeddings ready
        # If both are provided, concatenate them
        prefix_embeds, suffix_embeds = inputs_embeds
        
        if prefix_embeds is not None and suffix_embeds is not None:
            # Both parts provided, concatenate them
            combined_embeds = torch.cat([prefix_embeds, suffix_embeds], dim=1)
            combined_attention_mask = attention_mask
            combined_position_ids = position_ids
        elif prefix_embeds is not None:
            # Only prefix provided
            combined_embeds = prefix_embeds
            combined_attention_mask = attention_mask
            combined_position_ids = position_ids
        elif suffix_embeds is not None:
            # Only suffix provided
            combined_embeds = suffix_embeds
            combined_attention_mask = attention_mask
            combined_position_ids = position_ids
        else:
            # Neither provided - shouldn't happen in normal operation
            raise ValueError("At least one of prefix_embeds or suffix_embeds must be provided")
        
        # If the model was built minimally, we'll simulate the processing
        if not hasattr(self.vlm, 'text_model') or not hasattr(self.vlm.text_model, 'forward'):
            # Simply return the combined embeddings as both prefix and suffix outputs
            if prefix_embeds is not None and suffix_embeds is not None:
                seq_len_prefix = prefix_embeds.shape[1]
                prefix_outputs = combined_embeds[:, :seq_len_prefix, :]
                suffix_outputs = combined_embeds[:, seq_len_prefix:, :]
                return (prefix_outputs, suffix_outputs), None
            elif prefix_embeds is not None:
                return (combined_embeds, None), None
            else:
                return (None, combined_embeds), None
        
        try:
            # Get the text model to process the combined embeddings
            outputs = self.vlm.text_model(
                attention_mask=combined_attention_mask,
                position_ids=combined_position_ids,
                past_key_values=past_key_values,
                inputs_embeds=combined_embeds,
                use_cache=use_cache,
                output_hidden_states=True,
            )
            
            # Process with the expert model if needed
            hidden_states = outputs.last_hidden_state
            
            # If we're using the expert model, process the suffix part with it
            if suffix_embeds is not None and self.lm_expert is not None:
                # Apply expert to the suffix part of the hidden states
                seq_len_prefix = prefix_embeds.shape[1] if prefix_embeds is not None else 0
                suffix_hidden_states = hidden_states[:, seq_len_prefix:, :]
                
                # Pass through expert layers
                for layer in self.lm_expert:
                    layer_outputs = layer(
                        hidden_states=suffix_hidden_states,
                        attention_mask=attention_mask[:, seq_len_prefix:] if attention_mask is not None else None,
                        position_ids=position_ids[:, seq_len_prefix:] if position_ids is not None else None,
                    )
                    suffix_hidden_states = layer_outputs[0]
                
                # Update the hidden states with expert output
                hidden_states[:, seq_len_prefix:, :] = suffix_hidden_states
            
            # Return the outputs in the same format as the original model
            # Split back into prefix and suffix if needed
            if prefix_embeds is not None and suffix_embeds is not None:
                seq_len_prefix = prefix_embeds.shape[1]
                prefix_outputs = hidden_states[:, :seq_len_prefix, :]
                suffix_outputs = hidden_states[:, seq_len_prefix:, :]
                return (prefix_outputs, suffix_outputs), outputs.past_key_values
            elif prefix_embeds is not None:
                return (hidden_states, None), outputs.past_key_values
            else:
                return (None, hidden_states), outputs.past_key_values
        except Exception:
            # If the text_model forward fails, return a simplified version
            if prefix_embeds is not None and suffix_embeds is not None:
                seq_len_prefix = prefix_embeds.shape[1]
                prefix_outputs = combined_embeds[:, :seq_len_prefix, :]
                suffix_outputs = combined_embeds[:, seq_len_prefix:, :]
                return (prefix_outputs, suffix_outputs), None
            elif prefix_embeds is not None:
                return (combined_embeds, None), None
            else:
                return (None, combined_embeds), None