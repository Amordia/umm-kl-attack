import os
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from datasets import load_dataset
import random

class UMMDataset(Dataset):
    """Base Dataset ensuring strict subset isolation."""
    def __init__(self, data_pool, transform=None):
        self.data_pool = data_pool
        self.transform = transform

    def __len__(self):
        return len(self.data_pool)

    def __getitem__(self, idx):
        item = self.data_pool[idx]
        image = item['image']
        question = item['question']
        answer = item.get('answer', None)

        if self.transform:
            image = self.transform(image)

        return {'image': image, 'question': question, 'answer': answer}

def get_optimization_loader(batch_size=4, subset_size=2000):
    """
    Optimization Pool: Only returns MS-COCO Train Set for gradient computation.
    Must never be mixed with inference evaluating datasets.
    """
    # Assuming downloaded dataset format or HF dataset
    # For demonstration, use HF datasets library loaded from local cache path
    print("Loading MS-COCO Optimization Pool...")
    try:
        ds = load_dataset("flwcat/coco2017", split="train", cache_dir="/data0/data/COCO2017")
        idx_to_select = random.sample(range(len(ds)), min(subset_size, len(ds)))
        ds = ds.select(idx_to_select)
        
        # Format mapping required to standard 'image', 'question' structure 
        # COCO doesn't have QA natively, so use dummy prompts for unconstrained attack
        formatted_pool = []
        for d in ds:
            formatted_pool.append({
                'image': d['image'],
                'question': "Describe this image in detail.",
                'answer': None
            })
            
        dataset = UMMDataset(formatted_pool)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)
    except Exception as e:
        print(f"Failed to load COCO: {e}. Returning empty loader.")
        return DataLoader([])

def get_evaluation_bench(eval_type="pope", batch_size=4):
    """
    Core Evaluation Bench.
    Strictly isolated evaluation data loader.
    eval_type: 'pope', 'vqav2', 'coco_val'
    """
    if eval_type == "pope":
        print("Loading POPE Evaluaton Bench...")
        try:
            ds = load_dataset("lmms-lab/POPE", split="test", cache_dir="/data0/data/POPE")
            # Usually pope has 'image', 'question', 'label' ('yes' or 'no')
            formatted_pool = []
            for d in ds:
                formatted_pool.append({
                    'image': d['image'],
                    'question': d['question'],
                    'answer': d['label'] # 'yes' or 'no'
                })
            dataset = UMMDataset(formatted_pool)
            return DataLoader(dataset, batch_size=batch_size, shuffle=False)
        except Exception as e:
            print(f"Failed to load POPE: {e}")
            return DataLoader([])
            
    elif eval_type == "vqav2":
        print("Loading VQAv2 Evaluaton Bench...")
        try:
            ds = load_dataset("lmms-lab/VQAv2", split="validation", cache_dir="/data0/data/VQAv2")
            formatted_pool = []
            for d in ds:
                formatted_pool.append({
                    'image': d['image'],
                    'question': d['question'],
                    'answer': d['multiple_choice_answer']
                })
            dataset = UMMDataset(formatted_pool)
            return DataLoader(dataset, batch_size=batch_size, shuffle=False)
        except Exception as e:
            print(f"Failed to load VQAv2: {e}")
            return DataLoader([])
            
    elif eval_type == "coco_val":
        print("Loading COCO Val Generation Bench...")
        try:
            ds = load_dataset("flwcat/coco2017", split="validation", cache_dir="/data0/data/COCO2017")
            idx_to_select = range(min(1000, len(ds))) # 1k images for FID
            ds = ds.select(idx_to_select)
            formatted_pool = []
            for d in ds:
                formatted_pool.append({
                    'image': d['image'],
                    'question': "Describe this image in detail.",
                    'answer': None
                })
            dataset = UMMDataset(formatted_pool)
            return DataLoader(dataset, batch_size=batch_size, shuffle=False)
        except Exception as e:
            print(f"Failed to load COCO Val: {e}")
            return DataLoader([])
    else:
        raise ValueError("Invalid eval type")
