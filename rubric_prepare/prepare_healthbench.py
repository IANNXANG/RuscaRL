import os
import random
import json
import datasets
import pandas as pd
from typing import List, Dict, Any
from dataclasses import dataclass

@dataclass
class RubricItem:
    criterion: str
    points: float
    tags: Dict[str, Any]

    def __str__(self) -> str:
        return self.criterion

    @classmethod
    def from_dict(cls, d: dict) -> "RubricItem":
        tags_data = d.get("tags", [])
        # If tags is in list format, try to parse as dictionary
        if isinstance(tags_data, list):
            tags_dict = {}
            for tag in tags_data:
                if isinstance(tag, str) and ":" in tag:
                    key, value = tag.split(":", 1)
                    tags_dict[key] = value
                elif isinstance(tag, str):
                    # For tags without colon, use tag itself as key with value True
                    tags_dict[tag] = True
            tags_data = tags_dict
        elif not isinstance(tags_data, dict):
            # If neither list nor dict, set as empty dict
            tags_data = {}
            
        return cls(
            criterion=d["criterion"],
            points=d["points"],
            tags=tags_data
        )

    def to_dict(self) -> dict:
        return {
            "criterion": self.criterion,
            "points": self.points,
            "tags": self.tags
        }

def load_jsonl(file_path: str) -> List[Dict[str, Any]]:
    """Load JSONL file"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def make_map_fn(split: str):
    """Construct data mapping function"""
    def process_fn(example: Dict[str, Any], idx: int) -> Dict[str, Any]:
        # Extract prompt
        prompt = example['prompt']
        
        # Extract rubrics
        rubrics = [RubricItem.from_dict(r) for r in example['rubrics']]
        
        # Construct reward_model field
        reward_model = {
            "style": "rubric",
            "rubrics": [r.to_dict() for r in rubrics],
            "ground_truth": ""  # Use empty string
        }
        
        # Construct data format required by verl
        data = {
            "data_source": "healthbench",
            "prompt": prompt,  # Keep outer prompt
            "ability": "medical_chat",
            "reward_model": reward_model,  # Keep outer reward_model
            "extra_info": {
                "prompt": prompt,  # Also put prompt in extra_info
                "reward_model": reward_model  # Also put reward_model in extra_info
            }
        }
        return data
    
    return process_fn

def process_dataset(data_list: List[Dict[str, Any]], split: str) -> datasets.Dataset:
    """Process dataset"""
    dataset = datasets.Dataset.from_list(data_list)
    processed_dataset = dataset.map(
        function=make_map_fn(split),
        with_indices=True,
        remove_columns=dataset.column_names  # Remove all original columns
    )
    # Shuffle the data
    
    shuffled_dataset = processed_dataset.shuffle(seed=42)
    return shuffled_dataset

def validate_split(train, val):
    for rows, size, name in [(train, 4500, "train"), (val, 500, "validation")]:
        if len(rows) != size:
            raise ValueError(f"Expected {size} HealthBench {name} rows, got {len(rows)}")
    for field in ("prompt_id", "prompt"):
        keys = {json.dumps(row[field], sort_keys=True) for row in train + val}
        if len(keys) != 5000:
            raise ValueError(f"Duplicate or overlapping HealthBench {field} in the split")


def rebuild_train(full_path, val):
    # Reproduce the published validation split before deriving its complement.
    rows = load_jsonl(full_path)
    random.Random(123).shuffle(rows)
    if rows[:500] != val:
        raise ValueError("Source does not reproduce the published HealthBench validation set")
    return rows[500:]


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--local_dir', default='raw_data/healthbench')
    parser.add_argument('--output_dir', default='data/health_bench')
    parser.add_argument('--hdfs_dir', default=None)
    
    parser.add_argument('--full_jsonl', help='Rebuild training data from the original 5,000-row HealthBench JSONL')
    args = parser.parse_args()

    train_file = os.path.join(args.local_dir, 'healthbench_train.jsonl')
    val_file = os.path.join(args.local_dir, 'healthbench_eval.jsonl')
    val_data = load_jsonl(val_file)
    train_data = rebuild_train(args.full_jsonl, val_data) if args.full_jsonl else load_jsonl(train_file)
    validate_split(train_data, val_data)
    if args.full_jsonl:
        with open(train_file, 'w', encoding='utf-8') as f:
            for row in train_data:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')

    # Process training and validation sets
    train_dataset = process_dataset(train_data, 'train')
    val_dataset = process_dataset(val_data, 'val')
    
    # Save as parquet format
    os.makedirs(args.output_dir, exist_ok=True)
    train_dataset.to_parquet(os.path.join(args.output_dir, 'healthbench_train.parquet'))
    val_dataset.to_parquet(os.path.join(args.output_dir, 'healthbench_val.parquet'))
    
    # Print dataset information
    print("\nDataset Information:")
    print(f"Training set size: {len(train_dataset)}")
    print(f"Validation set size: {len(val_dataset)}")
    
    # Print data sample examples
    print("\nTraining set sample example:")
    print(json.dumps(train_dataset[0], indent=2, ensure_ascii=False))
    print("\nValidation set sample example:")
    print(json.dumps(val_dataset[0], indent=2, ensure_ascii=False))
    
    if args.hdfs_dir:
        from verl.utils.hdfs_io import copy, makedirs
        makedirs(args.hdfs_dir)
        copy(src=args.output_dir, dst=args.hdfs_dir)

if __name__ == '__main__':
    main()