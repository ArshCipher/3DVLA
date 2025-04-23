# models/backbone/vla_backbone.py
import torch
import torch.nn as nn
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from peft import LoraConfig, get_peft_model

torch._dynamo.config.suppress_errors = True

class VLABackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Initialize BLIP-2 components with correct model ID
        self.processor = Blip2Processor.from_pretrained(
            "Salesforce/blip2-flan-t5-xl", 
            legacy=False  # Critical fix
        )
        self.vision_model = Blip2ForConditionalGeneration.from_pretrained(
            "Salesforce/blip2-flan-t5-xl"
        ).vision_model
        self.qformer = Blip2ForConditionalGeneration.from_pretrained(
            "Salesforce/blip2-flan-t5-xl"
        ).qformer
        
        # Initialize language model with LoRA
        self.language_model = self._prepare_lora_model()
        
        # Simplified interaction tokens
        self.initialize_interaction_tokens()
        
        # Freeze components for CALVIN debug
        self.freeze_components()

    def _prepare_lora_model(self):
        """Prepare LoRA-adapted language model"""
        model = Blip2ForConditionalGeneration.from_pretrained(
            "Salesforce/blip2-flan-t5-xl"
        ).language_model
        
        lora_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            target_modules=["q", "v"],
            lora_dropout=self.config.lora_dropout,
            bias="none",
            task_type="SEQ_2_SEQ_LM"
        )
        return get_peft_model(model, lora_config)

    def initialize_interaction_tokens(self):
        """CALVIN-specific action tokens"""
        vocab_size = self.language_model.config.vocab_size
        self.language_model.resize_token_embeddings(vocab_size + 4)
        
        self.special_token_ids = {
            "act_sep": vocab_size,
            "gripper0": vocab_size + 1,
            "gripper1": vocab_size + 2,
            "scene_sep": vocab_size + 3
        }

    def freeze_components(self):
        """Freeze non-essential components for action prediction"""
        # Freeze vision components
        for param in self.vision_model.parameters():
            param.requires_grad = False
        for param in self.qformer.parameters():
            param.requires_grad = False
            
        # Freeze base language model except LoRA
        for param in self.language_model.parameters():
            param.requires_grad = False
        for param in self.language_model.get_output_embeddings().parameters():
            param.requires_grad = True

    def process_image(self, pixel_values):
        """Optimized image processing for CALVIN"""
        with torch.no_grad():
            vision_outputs = self.vision_model(pixel_values)
            query_tokens = self.qformer.query_tokens.expand(pixel_values.shape[0], -1, -1)
            qformer_outputs = self.qformer(
                query_embeds=query_tokens,
                encoder_hidden_states=vision_outputs.last_hidden_state
            )
        return qformer_outputs.last_hidden_state

    def forward(self, inputs):
        """Streamlined forward pass for action prediction"""
        # Process image
        qformer_embeds = self.process_image(inputs["pixel_values"])
        
        # Prepare language inputs
        lang_inputs = {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "encoder_outputs": qformer_embeds
        }
        
        # Mixed precision for CALVIN debug
        with torch.cuda.amp.autocast(enabled=self.config.fp16):
            outputs = self.language_model(**lang_inputs)
            
        return outputs
