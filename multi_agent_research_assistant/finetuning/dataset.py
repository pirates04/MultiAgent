import os
import json
from typing import List, Dict, Any

class SyntheticDatasetGenerator:
    """Generates instruction-tuning datasets from parsed document texts."""

    @staticmethod
    def generate_qa_pairs(text: str, num_pairs: int = 5) -> List[Dict[str, str]]:
        # Splitting paragraph groups to generate synthetic samples
        paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 100]
        
        qa_pairs = []
        for i, para in enumerate(paragraphs[:num_pairs]):
            # Create synthetic instruction-following pairs
            first_sentence = para.split(".")[0]
            qa_pairs.append({
                "instruction": f"Explain or detail the following concept: '{first_sentence}' based on the document source.",
                "input": "",
                "output": para
            })
            
        return qa_pairs

    @staticmethod
    def save_sft_dataset(qa_pairs: List[Dict[str, str]], output_path: str):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(qa_pairs, f, indent=2)
