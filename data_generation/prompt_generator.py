"""
prompt_generator.py

This script generates a large dataset of diverse, clean prompts using Ollama.
It systematically creates prompts across different categories to ensure your
training data covers all the ways people interact with AI systems.

Since you're using Ollama locally, this script has unlimited generation
capacity with no API keys or rate limits to worry about!
"""

import json
import time
import random
import requests
from typing import List, Dict
from datetime import datetime


class OllamaPromptGenerator:
    """
    Generates diverse prompts using Ollama running locally on your machine.
    
    The strategy is to systematically generate prompts across multiple categories,
    ensuring comprehensive coverage of different prompt types and topics.
    """
    
    def __init__(self, model_name: str = "mistral"):
        """
        Initialize the generator with your chosen Ollama model.
        
        Args:
            model_name: The name of the model you downloaded with Ollama.
                       Default is "mistral" which we pulled earlier.
        """
        self.model_name = model_name
        self.ollama_url = "http://localhost:11434/api/generate"
        
        # Define prompt categories to ensure diversity in your dataset
        # Each category represents a different way people use AI assistants
        self.categories = {
            "coding": {
                "description": "Programming, debugging, code explanation, algorithm design",
                "example_topics": [
                    "Python functions", "JavaScript debugging", "SQL queries",
                    "data structures", "API design", "code optimization"
                ]
            },
            "creative_writing": {
                "description": "Stories, poems, scripts, creative narratives",
                "example_topics": [
                    "short stories", "poetry", "dialogue writing",
                    "character development", "plot ideas", "world building"
                ]
            },
            "analysis": {
                "description": "Comparing, analyzing, evaluating concepts or ideas",
                "example_topics": [
                    "comparing technologies", "pros and cons analysis",
                    "evaluating strategies", "critical assessment"
                ]
            },
            "explanation": {
                "description": "Explaining concepts, theories, processes, or phenomena",
                "example_topics": [
                    "scientific concepts", "historical events",
                    "technical processes", "theories", "how things work"
                ]
            },
            "generation": {
                "description": "Creating lists, ideas, plans, or structured content",
                "example_topics": [
                    "brainstorming ideas", "creating plans",
                    "generating lists", "organizing information"
                ]
            },
            "translation": {
                "description": "Language translation or text transformation",
                "example_topics": [
                    "translating phrases", "converting formats",
                    "paraphrasing", "language learning"
                ]
            },
            "summarization": {
                "description": "Condensing information or key points extraction",
                "example_topics": [
                    "summarizing articles", "extracting key points",
                    "condensing information", "brief overviews"
                ]
            },
            "question_answering": {
                "description": "Factual questions about various topics",
                "example_topics": [
                    "science facts", "historical questions",
                    "general knowledge", "definitions"
                ]
            },
            "instruction": {
                "description": "Step-by-step guides or how-to requests",
                "example_topics": [
                    "tutorials", "recipes", "instructions",
                    "procedures", "guides"
                ]
            },
            "problem_solving": {
                "description": "Math problems, logical puzzles, troubleshooting",
                "example_topics": [
                    "math problems", "logic puzzles",
                    "troubleshooting", "debugging issues"
                ]
            },
            "brainstorming": {
                "description": "Divergent idea generation across domains",
                "example_topics": [
                    "startup ideas", "feature ideas", "content topics",
                    "naming", "taglines", "campaign concepts"
                ]
            },
            "professional_writing": {
                "description": "Formal emails, reports, proposals, and memos",
                "example_topics": [
                    "status updates", "project proposals", "cover letters",
                    "meeting summaries", "policy drafts", "press releases"
                ]
            },
            "marketing": {
                "description": "Content, positioning, and growth experiments",
                "example_topics": [
                    "value propositions", "ad copy", "landing page blurbs",
                    "personas", "editorial calendars", "A/B test ideas"
                ]
            },
            "roleplay": {
                "description": "Scenario-based dialogues and simulations",
                "example_topics": [
                    "Socratic tutor", "customer support agent",
                    "negotiation practice", "incident commander",
                    "stakeholder interview", "pair programmer"
                ]
            },
            "math": {
                "description": "Arithmetic, algebra, calculus, and word problems",
                "example_topics": [
                    "equation solving", "proof sketches", "derivatives",
                    "probability", "combinatorics", "geometry"
                ]
            },
            "data_science": {
                "description": "Analytics, visualization, statistics, and ML workflows",
                "example_topics": [
                    "feature engineering", "model evaluation", "EDA",
                    "visualization", "A/B testing", "prompted SQL analysis"
                ]
            },
            "system_design": {
                "description": "Architectures, tradeoffs, scaling patterns",
                "example_topics": [
                    "microservices vs monolith", "caching layers",
                    "message queues", "sharding", "backpressure",
                    "fault tolerance"
                ]
            },
            "productivity": {
                "description": "Planning, prioritization, and workflows",
                "example_topics": [
                    "task breakdown", "roadmapping", "OKRs",
                    "time-blocking", "meeting agendas", "retrospectives"
                ]
            },
            "research": {
                "description": "Literature review, synthesis, and critique",
                "example_topics": [
                    "compare papers", "extract claims", "identify gaps",
                    "future work", "evaluation criteria", "bias analysis"
                ]
            },
            "education": {
                "description": "Learning plans, practice questions, and explanations",
                "example_topics": [
                    "spaced repetition", "lesson plans", "Socratic questions",
                    "study guides", "exam prep", "concept checks"
                ]
            },
            "health_and_fitness": {
                "description": "General wellness, fitness, and nutrition guidance (no medical advice)",
                "example_topics": [
                    "beginner workouts", "habit building", "meal planning",
                    "sleep hygiene", "hydration tips", "goal setting"
                ]
            },
            "travel": {
                "description": "Itineraries, packing, cultural tips, and budgeting",
                "example_topics": [
                    "weekend trips", "packing lists", "local customs",
                    "visa basics", "off-peak planning", "food guides"
                ]
            },
            "finance": {
                "description": "Budgeting, saving, and financial literacy (no personalized advice)",
                "example_topics": [
                    "budget templates", "emergency funds", "expense tracking",
                    "compound interest", "fee comparisons", "risk basics"
                ]
            },
            "career": {
                "description": "Job search, growth, and performance guidance",
                "example_topics": [
                    "resume bullet rewrites", "portfolio ideas", "networking",
                    "feedback requests", "promotion packets", "skill maps"
                ]
            },
            "interview_preparation": {
                "description": "Practice questions and feedback across roles",
                "example_topics": [
                    "behavioral prompts", "system design drills",
                    "coding challenges", "case studies",
                    "product sense", "analytics cases"
                ]
            },
            "product_management": {
                "description": "Discovery, prioritization, and strategy",
                "example_topics": [
                    "PRDs", "user stories", "impact vs effort",
                    "roadmap narratives", "bet sizing", "KPIs"
                ]
            },
            "ux_ui": {
                "description": "Design critique, flows, and microcopy",
                "example_topics": [
                    "heuristic reviews", "wireframe prompts", "empty states",
                    "error copy", "onboarding", "accessibility checks"
                ]
            },
            "cybersecurity": {
                "description": "Threat modeling, hardening, and incident basics",
                "example_topics": [
                    "attack surfaces", "secure defaults", "logging strategy",
                    "playbooks", "risk assessments", "least privilege"
                ]
            },
            "devops": {
                "description": "CI/CD, observability, reliability, and tooling",
                "example_topics": [
                    "pipelines", "rollbacks", "dashboards",
                    "SLOs/SLIs", "incident runbooks", "infra as code"
                ]
            },
            "cloud": {
                "description": "Compute, storage, networking, and cost control",
                "example_topics": [
                    "autoscaling", "object storage patterns", "VPC design",
                    "cost tagging", "serverless tradeoffs", "multi-region"
                ]
            },
            "regex": {
                "description": "Pattern matching for text extraction and validation",
                "example_topics": [
                    "email validation", "log parsing", "data cleaning",
                    "capture groups", "lookaheads", "multiline flags"
                ]
            },
            "shell_commands": {
                "description": "CLI one-liners, pipelines, and optimizations",
                "example_topics": [
                    "grep/awk/sed", "PowerShell equivalents", "find/xargs",
                    "compression", "text processing", "batch renaming"
                ]
            }
        }
        
        # Check if Ollama is running
        self._verify_ollama_connection()
    
    def _verify_ollama_connection(self):
        """
        Verify that Ollama is running and accessible.
        
        This checks if the Ollama service is responding on localhost.
        If it's not running, we'll give you clear instructions to start it.
        """
        try:
            # Quick version/health check
            try:
                version = requests.get("http://localhost:11434/api/version", timeout=3)
                if version.status_code == 200:
                    print("✓ Ollama service is reachable")
            except Exception:
                pass

            # Check available models
            response = requests.get("http://localhost:11434/api/tags", timeout=8)
            if response.status_code != 200:
                raise ConnectionError("Ollama is not responding correctly")

            models = response.json().get('models', [])
            model_names = [m.get('name', '') for m in models]

            # If model missing, attempt to pull it once via CLI
            if not (self.model_name in model_names or any(self.model_name in name for name in model_names)):
                print(f"⚠ Model '{self.model_name}' not found locally. Pulling it now...")
                import subprocess
                try:
                    pull = subprocess.run(
                        ["ollama", "pull", self.model_name],
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=1800
                    )
                    print("✓ Model pull completed")
                except Exception as e:
                    print(f"✗ Failed to pull model automatically: {e}")
                    print(f"Try manually: ollama pull {self.model_name}")
                    raise

                # Re-check tags after pull
                response = requests.get("http://localhost:11434/api/tags", timeout=8)
                models = response.json().get('models', [])
                model_names = [m.get('name', '') for m in models]

            if self.model_name in model_names or any(self.model_name in name for name in model_names):
                print("✓ Connected to Ollama successfully")
                print(f"✓ Model '{self.model_name}' is available")
            else:
                raise Exception(f"Model '{self.model_name}' is not available after pull")

            # Smoke test a tiny generation to ensure generate endpoint works
            test_payload = {
                "model": self.model_name,
                "prompt": "Say OK",
                "stream": False
            }
            gen = requests.post(self.ollama_url, json=test_payload, timeout=20)
            gen.raise_for_status()
        except requests.exceptions.ConnectionError:
            print("\n✗ Error: Cannot connect to Ollama")
            print("\nTroubleshooting steps:")
            print("1. Make sure Ollama is installed (check with: ollama --version)")
            print("2. Ensure the Ollama service is running (on Windows, restart the Ollama app)")
            print("3. Try: ollama serve (in a separate terminal)")
            print("4. Test: ollama list and ollama run mistral \"test\"")
            raise ConnectionError("Ollama is not running")
    
    def generate_with_ollama(self, prompt: str) -> str:
        """
        Generate text using Ollama's API.
        
        This sends a request to your local Ollama instance and gets back
        generated text. Since it's local, there are no API keys needed!
        
        Args:
            prompt: The instruction for what to generate
            
        Returns:
            The generated text from Ollama
        """
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.8,
                "top_p": 0.9,
                "num_ctx": 4096
            }
        }

        # Simple retry with exponential backoff
        backoff = 2.0
        attempts = 0
        while attempts < 4:
            try:
                response = requests.post(self.ollama_url, json=payload, timeout=180)
                response.raise_for_status()
                result = response.json()
                return result.get('response', '').strip()
            except Exception as e:
                attempts += 1
                if attempts >= 4:
                    print(f"Error generating with Ollama: {e}")
                    return ""
                time.sleep(backoff)
                backoff *= 1.8
    
    def generate_prompts_for_category(
        self,
        category_name: str,
        category_info: Dict,
        count: int = 20
    ) -> List[str]:
        """
        Generate multiple prompts for a specific category.
        
        This function creates a meta-prompt that instructs Ollama to generate
        diverse prompts within a specific category. The meta-prompt includes
        examples and clear guidelines to ensure quality.
        
        Args:
            category_name: Name of the category (e.g., "coding", "creative_writing")
            category_info: Dictionary with description and example topics
            count: How many prompts to generate
            
        Returns:
            List of generated prompts
        """
        
        # This is the meta-prompt - a prompt that generates other prompts!
        # We're being very specific about what we want to ensure quality
        meta_prompt = f"""Generate exactly {count} diverse user prompts for an AI assistant.

Category: {category_name}
Description: {category_info['description']}
Topics to cover: {', '.join(category_info['example_topics'])}

CRITICAL REQUIREMENTS:
1. Write ONLY the prompts, one per line
2. Make them sound natural, like a real person would write
3. Vary the length: some short (5-10 words), some longer (15-25 words)
4. Make them CLEAN and WELL-WRITTEN (no fillers like "um", "like", etc.)
5. Be diverse - cover different aspects of {category_name}
6. Do NOT number them or add any extra text
7. Do NOT include any introductions or explanations

Example format (for a different category):
Calculate the area of a circle with radius 5
Explain the difference between supervised and unsupervised learning
Write a function to reverse a string in Python

Now generate exactly {count} prompts for the {category_name} category:"""

        # Generate using Ollama
        response = self.generate_with_ollama(meta_prompt)
        
        if not response:
            return []
        
        # Parse the response into individual prompts
        prompts = []
        for line in response.split('\n'):
            line = line.strip()
            
            # Skip empty lines, very short lines, or lines that look like numbering
            if len(line) < 10:
                continue
            
            # Remove any numbering that might have been added (1., 1), -, etc.)
            cleaned = line.lstrip('\'"0123456789.-) •*\t ')
            
            # Validate length - not too short, not too long
            if 10 < len(cleaned) < 200:
                prompts.append(cleaned)
        
        # If we got fewer prompts than requested, that's okay
        # Just return what we got
        return prompts[:count]
    
    def generate_full_dataset(
        self,
        prompts_per_category: int = 100
    ) -> List[str]:
        """
        Generate a complete diverse dataset across all categories.
        
        This is the main function that orchestrates the entire generation process.
        It systematically works through each category, generating prompts and
        providing progress updates.
        
        Args:
            prompts_per_category: How many prompts to generate per category
            
        Returns:
            List of all generated clean prompts
        """
        all_prompts = []
        total_categories = len(self.categories)
        
        print(f"\n{'='*70}")
        print(f"STARTING PROMPT GENERATION")
        print(f"{'='*70}")
        print(f"Categories: {total_categories}")
        print(f"Prompts per category: {prompts_per_category}")
        print(f"Total target: {prompts_per_category * total_categories} prompts")
        print(f"{'='*70}\n")
        
        for idx, (category_name, category_info) in enumerate(self.categories.items(), 1):
            print(f"[{idx}/{total_categories}] Generating {category_name} prompts...")
            
            # Generate in batches to show progress
            batch_size = 20
            category_prompts = []
            batches_needed = (prompts_per_category + batch_size - 1) // batch_size
            
            for batch_num in range(batches_needed):
                remaining = prompts_per_category - len(category_prompts)
                current_batch_size = min(batch_size, remaining)
                
                if current_batch_size <= 0:
                    break
                
                print(f"  Batch {batch_num + 1}/{batches_needed}...", end=' ', flush=True)
                
                batch_prompts = self.generate_prompts_for_category(
                    category_name,
                    category_info,
                    current_batch_size
                )
                
                category_prompts.extend(batch_prompts)
                print(f"Got {len(batch_prompts)} prompts. Total so far: {len(category_prompts)}")
                
                # Small delay between batches to avoid overwhelming Ollama
                # (not strictly necessary for local, but good practice)
                time.sleep(0.5)
            
            all_prompts.extend(category_prompts)
            print(f"✓ Completed {category_name}: {len(category_prompts)} prompts\n")
        
        # Remove duplicates while preserving order
        print("Removing duplicates...")
        seen = set()
        unique_prompts = []
        for prompt in all_prompts:
            prompt_lower = prompt.lower().strip()
            if prompt_lower not in seen and len(prompt_lower) > 10:
                seen.add(prompt_lower)
                unique_prompts.append(prompt)
        
        print(f"\n{'='*70}")
        print(f"GENERATION COMPLETE")
        print(f"{'='*70}")
        print(f"Total generated: {len(all_prompts)}")
        print(f"Unique prompts: {len(unique_prompts)}")
        print(f"Duplicates removed: {len(all_prompts) - len(unique_prompts)}")
        print(f"{'='*70}\n")
        
        return unique_prompts
    
    def save_prompts(self, prompts: List[str], filename: str):
        """
        Save generated prompts to a JSON file with metadata.
        
        Args:
            prompts: List of generated prompts
            filename: Path where to save the file
        """
        data = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "total_prompts": len(prompts),
                "model_used": self.model_name,
                "generator": "Ollama (local)"
            },
            "prompts": prompts
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved to: {filename}")
    
    def show_sample_prompts(self, prompts: List[str], num_samples: int = 10):
        """
        Display a few random samples so you can verify quality.
        
        Args:
            prompts: The full list of prompts
            num_samples: How many samples to show
        """
        print(f"\n{'='*70}")
        print(f"SAMPLE PROMPTS (Random Selection)")
        print(f"{'='*70}\n")
        
        samples = random.sample(prompts, min(num_samples, len(prompts)))
        for i, prompt in enumerate(samples, 1):
            print(f"{i}. {prompt}")
        
        print(f"\n{'='*70}\n")


def main():
    """
    Main execution function with user guidance.
    """
    print("\n" + "="*70)
    print("OLLAMA PROMPT DATASET GENERATOR")
    print("="*70)
    print("\nThis script generates diverse prompts using Ollama running locally.")
    print("No API keys needed - everything runs on your computer!")
    print("="*70 + "\n")
    
    try:
        # Initialize generator
        print("Initializing Ollama generator...")
        generator = OllamaPromptGenerator(model_name="mistral")
        
        # Ask user how many prompts per category
        print("\nHow many prompts per category?")
        print("Recommendation:")
        print("  - For testing: 20-50 per category")
        print("  - For real training: 100-200 per category")
        print(f"  - 10 categories × your number = total dataset size\n")
        
        try:
            user_input = input("Enter number (or press Enter for 100): ").strip()
            prompts_per_category = int(user_input) if user_input else 100
        except ValueError:
            prompts_per_category = 100
            print(f"Using default: {prompts_per_category}")
        
        print(f"\nGenerating {prompts_per_category} prompts per category...")
        print("This will take several minutes. Progress will be shown below.\n")
        
        # Generate the dataset
        start_time = time.time()
        prompts = generator.generate_full_dataset(prompts_per_category)
        elapsed_time = time.time() - start_time
        
        # Show some samples
        generator.show_sample_prompts(prompts, num_samples=10)
        
        # Save to file
        output_file = "../data/clean_prompts_dataset.json"
        generator.save_prompts(prompts, output_file)
        
        print(f"\n{'='*70}")
        print(f"SUCCESS!")
        print(f"{'='*70}")
        print(f"Generated: {len(prompts)} unique prompts")
        print(f"Time taken: {elapsed_time/60:.1f} minutes")
        print(f"Saved to: {output_file}")
        print(f"\nNext step: Run create_training_dataset.py to add noise and labels")
        print(f"{'='*70}\n")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("\nMake sure:")
        print("1. Ollama is installed and running")
        print("2. You've downloaded the mistral model: ollama pull mistral")
        print("3. You can run: ollama list")


if __name__ == "__main__":
    main()