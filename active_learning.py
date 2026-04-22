import json
import os
import time

DATASET_FILE = "feedback_dataset.jsonl"

class ActiveLearningManager:
    """
    Manages the collection of User Preference Data (DPO/RLHF datasets).
    Records user corrections on AI summaries for offline PEFT/LoRA fine-tuning.
    """
    
    @staticmethod
    def log_feedback(original_text: str, ai_summary: str, user_correction: str, domain: str = "general"):
        """Logs the interaction safely to disk."""
        if not original_text or not user_correction:
            return False
            
        record = {
            "timestamp": time.time(),
            "domain": domain,
            "prompt": original_text[:15000],  # Truncate gracefully 
            "rejected_summary": ai_summary,
            "chosen_summary": user_correction
        }
        
        try:
            with open(DATASET_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            return True
        except Exception:
            return False
            
    @staticmethod
    def get_dataset_stats():
        """Returns the number of corrections collected so far."""
        if not os.path.exists(DATASET_FILE):
            return 0
            
        count = 0
        try:
            with open(DATASET_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        count += 1
            return count
        except Exception:
            return 0
