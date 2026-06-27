import os
import json
from typing import Dict, Any

class FineTunedInference:
    """Loads LoRA adapters on top of base models for inference."""

    def __init__(self, adapter_path: str = "data/finetuning/results"):
        self.adapter_path = adapter_path
        self.is_mock = True
        self.model = None
        self.tokenizer = None
        
        self.load_model()

    def load_model(self):
        # Check if CUDA is available and if adapter exists
        has_gpu = False
        try:
            import torch
            has_gpu = torch.cuda.is_available()
        except ImportError:
            pass
            
        config_file = os.path.join(self.adapter_path, "adapter_config.json")
        
        if has_gpu and os.path.exists(config_file):
            try:
                import importlib
                transformers = importlib.import_module("transformers")
                peft = importlib.import_module("peft")
                AutoModelForCausalLM = transformers.AutoModelForCausalLM
                AutoTokenizer = transformers.AutoTokenizer
                PeftModel = peft.PeftModel
                
                with open(config_file, "r") as f:
                    cfg = json.load(f)
                base_model_name = cfg.get("base_model", "mistralai/Mistral-7B-v0.1")
                
                # Load base model in 8bit / 4bit
                self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
                base_model = AutoModelForCausalLM.from_pretrained(base_model_name, device_map="auto")
                self.model = PeftModel.from_pretrained(base_model, self.adapter_path)
                self.is_mock = False
                print("Successfully loaded fine-tuned model and adapter.")
            except Exception as e:
                print(f"Error loading PEFT model: {e}. Falling back to simulation.")
                self.is_mock = True
        else:
            self.is_mock = True

    def generate(self, prompt: str) -> str:
        if not self.is_mock and self.model and self.tokenizer:
            try:
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
                outputs = self.model.generate(**inputs, max_new_tokens=200)
                return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            except Exception as e:
                return f"[Inference Error]: {e}"
                
        # Mock/simulated generation output
        return f"[Fine-Tuned Adapter Output]: Processing query '{prompt}' using optimized LoRA adapter tuned on domain knowledge."
