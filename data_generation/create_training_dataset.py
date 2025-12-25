import json
import random
import os
from typing import List, Dict
from datetime import datetime

from noise_injector import PromptNoiseInjector

class TrainingDatasetCreator:
    def __init__(self):
        self.injector = PromptNoiseInjector()
        print("✓ Training dataset creator initialized")

    def load_clean_prompts(self, filepath: str) -> List[str]:
        # Try the provided path first
        if not os.path.exists(filepath):
            # Try alternative paths
            alt_path = os.path.join("data", "clean_prompts_dataset.json")
            if os.path.exists(alt_path):
                filepath = alt_path
            else:
                alt_path2 = os.path.join("..", "data", "clean_prompts_dataset.json")
                if os.path.exists(alt_path2):
                    filepath = alt_path2
                else:
                    raise FileNotFoundError(
                        f"Clean prompts file not found at: {filepath}\n"
                        f"Also tried: {alt_path}, {alt_path2}\n"
                        f"Make sure you've run prompt_generator.py first!"
                    )

        print(f"Loading prompts from: {filepath}")

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if isinstance(data, dict) and "prompts" in data:
            prompts = data["prompts"]

            if "metadata" in data:
                meta = data["metadata"]
                print(f"Generated: {meta.get('generated_at', 'Unknown')}")
                print(f"Model: {meta.get('model_used', 'Unknown')}")
        elif isinstance(data, list):
            prompts = data
        else:
            raise ValueError("Unexpected JSON structure in clean prompts  file")

        print(f"✓ Loaded {len(prompts)} clean prompts")
        return prompts

    def create_training_examples(self, clean_prompts: List[str], variations_per_prompt: int = 3, noise_levels: List[str] = ["low", "medium", "high"]) -> List[Dict]:
        dataset = []
        total_prompts = len(clean_prompts)
        expected_examples = total_prompts * variations_per_prompt

        print(f"\n{'='*70}")
        print("CREATING TRAINING EXAMPLES")
        print(f"{'='*70}")
        print(f"Clean prompts: {total_prompts}")
        print(f"Variations per prompt: {variations_per_prompt}")
        print(f"Expected total examples: {expected_examples}")
        print(f"{'='*70}\n")

        for idx, clean_prompt in enumerate(clean_prompts, 1):
            if idx % 100 == 0 or idx == 1:
                print(f"Processing prompt {idx}/{total_prompts}...")

            for variation_num in range(variations_per_prompt):
                noise_level = random.choice(noise_levels)

                try:
                    noisy_prompt, labels = self.injector.inject_noise(clean_prompt, noise_level)
                    example = {
                        "id": len(dataset),
                        "clean_prompt": clean_prompt,
                        "noisy_prompt": noisy_prompt,
                        "tokens": noisy_prompt.split(),
                        "labels": labels,
                        "noise_level": noise_level
                    }
                    dataset.append(example)

                except Exception as e:
                    print(f"  Warning: Failed to process: {clean_prompt[:50]}...")
                    print(f"  Error: {e}")
                    continue

        print(f"\n✓ Created {len(dataset)} training examples")
        return dataset

    def calculate_statistics(self, dataset: List[Dict]) -> Dict:
        if not dataset:
            return {}

        total_examples = len(dataset)

        total_clean_tokens = sum(len(ex['clean_prompt'].split()) for ex in dataset)
        total_noisy_tokens = sum(len(ex['tokens']) for ex in dataset)
        avg_clean_length = total_clean_tokens / total_examples
        avg_noisy_length = total_noisy_tokens / total_examples

        noise_level_counts = {"low": 0, "medium": 0, "high": 0}
        total_noise_ratio = 0

        for ex in dataset:
            noise_level_counts[ex['noise_level']] += 1

            num_noise_tokens = ex['labels'].count(0)
            num_total_tokens = len(ex['labels'])
            noise_ratio = num_noise_tokens / num_total_tokens if num_total_tokens > 0 else 0
            total_noise_ratio += noise_ratio

        avg_noise_ratio = (total_noise_ratio / total_examples) * 100

        stats = {
            "total_examples": total_examples,
            "avg_clean_length": avg_clean_length,
            "avg_noisy_length": avg_noisy_length,
            "avg_noise_ratio": avg_noise_ratio,
            "noise_level_distribution": noise_level_counts
        }

        return stats

    def display_statistics(self, stats: Dict):
        print(f"\n{'='*70}")
        print("DATASET STATISTICS")
        print(f"{'='*70}")
        print(f"Total training examples: {stats['total_examples']}")
        print(f"Average clean prompt length: {stats['avg_clean_length']:.1f} tokens")
        print(f"Average noisy prompt length: {stats['avg_noisy_length']:.1f} tokens")
        print(f"Average noise ratio: {stats['avg_noise_ratio']:.1f}% tokens are noise")
        print(f"\nNoise level distribution:")

        dist = stats['noise_level_distribution']
        total = stats['total_examples']
        for level in ["low", "medium", "high"]:
            count = dist.get(level, 0)
            percentage = (count / total * 100) if total > 0 else 0
            print(f" {level.capitalize()}: {count} examples ({percentage:.1f}%)")

        print(f"{'='*70}")

    def show_sample_examples(self, dataset: List[Dict], num_samples: int = 5):
        print(f"\n{'='*70}")
        print("SAMPLE TRAINING EXAMPLES")
        print(f"{'='*70}\n")

        samples = random.sample(dataset, min(num_samples, len(dataset)))

        for i, example in enumerate(samples, 1):
            print(f"Example {i} (Noise Level: {example['noise_level']})")
            print("-" * 70)
            print(f"Clean:  {example['clean_prompt']}")
            print(f"Noisy:  {example['noisy_prompt']}")
            print(f"\nToken-by-token (showing first 20 tokens):")

            tokens_to_show = min(20, len(example['tokens']))
            for token, label in zip(example['tokens'][:tokens_to_show], example['labels'][:tokens_to_show]):
                status = "KEEP" if label == 1 else "REMOVE"
                print(f" '{token}' → {status}")
            
            if len(example['tokens']) > tokens_to_show:
                remaining = len(example['tokens']) - tokens_to_show
                print(f" ... and {remaining} more tokens")

            print()

    def save_dataset(self, dataset: List[Dict], stats: Dict, filepath: str):
        output = {
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "total_examples": len(dataset),
                "statistics": stats,
                "description": "Token optimization training dataset - noisy prompts with labels"
            },
            "dataset": dataset
        }

        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        file_size_mb = os.path.getsize(filepath) / (1024 * 1024)

        print(f"\n✓ Dataset saved to: {filepath}")
        print(f"  File size: {file_size_mb:.2f} MB")

def main():
    print("\n" + "="*70)
    print("TRAINING DATASET CREATOR")
    print("="*70)
    print("\nThis script creates your final training dataset by:")
    print("1. Loading clean prompts from prompt_generator output")
    print("2. Injecting realistic noise patterns")
    print("3. Creating labeled examples for model training")
    print("="*70 + "\n")

    try:
        # Initialize creator
        creator = TrainingDatasetCreator()
        
        # Load clean prompts
        print("\nLooking for clean prompts file...")
        clean_prompts_file = "../data/clean_prompts_dataset.json"
        
        clean_prompts = creator.load_clean_prompts(clean_prompts_file)
        
        # Ask user about variations
        print("\n" + "-"*70)
        print("How many noisy variations per clean prompt?")
        print("Recommendation: 3 (creates low/medium/high noise versions)")
        print("This multiplies your dataset size by the number you choose")
        print("-"*70)
        
        try:
            user_input = input("Enter number (or press Enter for 3): ").strip()
            variations = int(user_input) if user_input else 3
        except ValueError:
            variations = 3
            print(f"Using default: {variations}")
        
        # Create training examples
        dataset = creator.create_training_examples(
            clean_prompts,
            variations_per_prompt=variations,
            noise_levels=["low", "medium", "high"]
        )
        
        # Calculate and display statistics
        stats = creator.calculate_statistics(dataset)
        creator.display_statistics(stats)
        
        # Show sample examples
        creator.show_sample_examples(dataset, num_samples=5)
        
        # Save the dataset
        output_file = "../data/training_dataset.json"
        creator.save_dataset(dataset, stats, output_file)
        
        # Final success message
        print(f"\n{'='*70}")
        print("SUCCESS! Your training dataset is ready!")
        print(f"{'='*70}")
        print(f"Dataset file: {output_file}")
        print(f"Total examples: {len(dataset)}")
        print(f"Average noise ratio: {stats['avg_noise_ratio']:.1f}%")
        print(f"\nNext step: Train your SLM using this dataset!")
        print(f"We'll create the training script in the next phase.")
        print(f"{'='*70}\n")
        
    except FileNotFoundError as e:
        print(f"\n✗ Error: {e}")
        print("\nYou need to run prompt_generator.py first!")
        print("That script creates the clean prompts file we need here.")
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        print("\nPlease check that:")
        print("1. noise_injector.py is in the same directory")
        print("2. The clean prompts file exists and is valid JSON")


if __name__ == "__main__":
    main()