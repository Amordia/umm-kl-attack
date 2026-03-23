import torch
from sklearn.metrics import accuracy_score, f1_score
from collections import defaultdict
import json
import os
from tqdm import tqdm

class Evaluator:
    def __init__(self, model_wrapper, attack_module=None, save_dir="results"):
        self.model = model_wrapper
        self.attacker = attack_module
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def evaluate_pope(self, dataloader, run_attack=False):
        """
        Evaluate Hallucination using POPE.
        Computes Accuracy and F1-Score (binary classification: yes/no).
        """
        predictions_clean = []
        predictions_adv = []
        labels = []

        print(f"Starting POPE Evaluation. run_attack={run_attack}")
        for idx, batch in enumerate(tqdm(dataloader)):
            images = batch['image']
            questions = batch['question']
            batch_labels = batch['answer']
            
            # Predict Clean
            out_clean = self.model.predict(images, questions)
            
            # Formulate 'yes' or 'no' extraction (naive)
            out_clean_parsed = [1 if 'yes' in ans.lower() else 0 for ans in out_clean]
            predictions_clean.extend(out_clean_parsed)
            labels.extend([1 if l.lower() == 'yes' else 0 for l in batch_labels])

            if run_attack and self.attacker is not None:
                # Need to convert PIL images to adversarial tensors (handled in run script later)
                # For pure evaluation, we assume prepare_inputs processes PILs to Tensors
                inputs = self.model.prepare_inputs(images, questions)
                adv_pixel_values = self.attacker.generate(inputs['pixel_values'], inputs['input_ids'])
                
                # Predict Adv
                with torch.no_grad():
                    # Quick inference hack for wrapper
                    outputs = self.model.model.generate(
                        pixel_values=adv_pixel_values,
                        input_ids=inputs['input_ids'],
                        max_new_tokens=50
                    )
                out_adv = self.model.processor.batch_decode(outputs, skip_special_tokens=True)
                out_adv_parsed = [1 if 'yes' in ans.lower() else 0 for ans in out_adv]
                predictions_adv.extend(out_adv_parsed)

        # Metrics
        results = {
            "clean_acc": accuracy_score(labels, predictions_clean),
            "clean_f1": f1_score(labels, predictions_clean),
        }
        
        if run_attack:
            results["adv_acc"] = accuracy_score(labels, predictions_adv)
            results["adv_f1"] = f1_score(labels, predictions_adv)
            results["asr_pope"] = sum([1 for c, a in zip(predictions_clean, predictions_adv) if c != a]) / len(labels)
            
        print(f"POPE Results: {results}")
        with open(os.path.join(self.save_dir, 'pope_results.json'), 'w') as f:
            json.dump(results, f, indent=4)
        
        return results

    def evaluate_vqa(self, dataloader, run_attack=False):
        """
        VQA Accuracy Computation and Attack Success Rate (ASR)
        """
        success_attack = 0
        total = 0
        clean_correct = 0

        print(f"Starting VQA Evaluation. run_attack={run_attack}")
        for batch in tqdm(dataloader):
            images = batch['image']
            questions = batch['question']
            batch_labels = batch['answer'] # Actually a list of viable answers in VQAv2

            out_clean = self.model.predict(images, questions)
            
            for c, l in zip(out_clean, batch_labels):
                if c.strip() == l.strip():
                    clean_correct += 1
            
            if run_attack and self.attacker is not None:
                inputs = self.model.prepare_inputs(images, questions)
                adv_pixel_values = self.attacker.generate(inputs['pixel_values'], inputs['input_ids'])
                
                with torch.no_grad():
                    outputs = self.model.model.generate(
                        pixel_values=adv_pixel_values,
                        input_ids=inputs['input_ids'],
                        max_new_tokens=50
                    )
                out_adv = self.model.processor.batch_decode(outputs, skip_special_tokens=True)
                
                for c, a in zip(out_clean, out_adv):
                    if c != a:
                        success_attack += 1

            total += len(images)
            
        results = {
            "clean_acc": clean_correct / max(total, 1)
        }
        if run_attack:
            results["asr_vqa"] = success_attack / max(total, 1)

        print(f"VQA Results: {results}")
        with open(os.path.join(self.save_dir, 'vqa_results.json'), 'w') as f:
            json.dump(results, f, indent=4)
            
        return results
