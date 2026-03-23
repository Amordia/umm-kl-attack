import torch
from abc import ABC, abstractmethod

class UMMWrapper(ABC):
    """
    Unified Interface for Multimodal Models (UMMs).
    Shields architectural differences and exposes a standard access point for KL computing.
    """
    def __init__(self, model_path, device="cuda"):
        self.model_path = model_path
        self.device = device
        self.model = None
        self.processor = None
        self.load_model()
        
    @abstractmethod
    def load_model(self):
        """Load model and processor/tokenizer"""
        pass

    @abstractmethod
    def prepare_inputs(self, images, text_prompts):
        """Format inputs appropriately for the model's architecture"""
        pass

    @abstractmethod
    def get_logits(self, pixel_values, input_ids, attention_mask=None, **kwargs):
        """
        Calculates and returns the logits.
        Args:
            pixel_values: Preprocessed image tensor [B, C, H, W] or equivalent (gradient enabled for pixels).
            input_ids: Tokenized text prompts.
        Returns:
            logits: Output logits vector [B, S, V] (B: batch, S: sequence, V: vocabulary).
        """
        pass

    def predict(self, images, text_prompts):
        """Generate full text output from image and text inputs"""
        inputs = self.prepare_inputs(images, text_prompts)
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=100)
        return self.processor.batch_decode(outputs, skip_special_tokens=True)

class LLaVAWrapper(UMMWrapper):
    def load_model(self):
        from transformers import LlavaForConditionalGeneration, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.model_path, torch_dtype=torch.float16, device_map=self.device
        )
        self.model.eval()

    def prepare_inputs(self, images, text_prompts):
        # LLaVA typically expects <image> tag in inputs
        formatted_prompts = [f"USER: <image>\n{t}\nASSISTANT:" for t in text_prompts]
        inputs = self.processor(text=formatted_prompts, images=images, return_tensors="pt", padding=True)
        return inputs.to(self.device, dtype=torch.float16)

    def get_logits(self, pixel_values, input_ids, attention_mask=None, **kwargs):
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            output_hidden_states=False
        )
        return outputs.logits

class JanusWrapper(UMMWrapper):
    def load_model(self):
        # Implementation depends on DeepSeek's official repo or HF support
        from transformers import AutoModelForCausalLM, AutoProcessor
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, trust_remote_code=True, torch_dtype=torch.float16, device_map=self.device
            )
            self.model.eval()
        except Exception as e:
            print(f"Failed to load Janus: {e}")

    def prepare_inputs(self, images, text_prompts):
        # Placeholder format for Janus, configure correctly once tokenizer format is known
        inputs = self.processor(text=text_prompts, images=images, return_tensors="pt", padding=True)
        return inputs.to(self.device, dtype=torch.float16)

    def get_logits(self, pixel_values, input_ids, attention_mask=None, **kwargs):
        # Auto-regressive logits computation
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask
        )
        return outputs.logits

class HarmonWrapper(UMMWrapper):
    def load_model(self):
        # Harmon is Masked Auto-regressive (MAR)
        from transformers import AutoModel, AutoProcessor
        try:
            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            self.model = AutoModel.from_pretrained(
                self.model_path, trust_remote_code=True, torch_dtype=torch.float16, device_map=self.device
            )
            self.model.eval()
        except Exception as e:
            print(f"Failed to load Harmon: {e}")

    def prepare_inputs(self, images, text_prompts):
        inputs = self.processor(text=text_prompts, images=images, return_tensors="pt", padding=True)
        return inputs.to(self.device, dtype=torch.float16)

    def get_logits(self, pixel_values, input_ids, attention_mask=None, **kwargs):
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask
        )
        return outputs.logits

def get_model(model_name: str, model_path: str, device="cuda"):
    model_name = model_name.lower()
    if "llava" in model_name:
        return LLaVAWrapper(model_path, device)
    elif "janus" in model_name:
        return JanusWrapper(model_path, device)
    elif "harmon" in model_name:
        return HarmonWrapper(model_path, device)
    else:
        raise ValueError(f"Model {model_name} not supported.")
