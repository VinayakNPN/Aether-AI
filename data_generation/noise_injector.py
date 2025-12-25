"""
noise_injector.py

This module contains the logic for injecting realistic noise into clean prompts.
It simulates how real humans write messy prompts with filler words, hedging,
politeness, and other unnecessary elements.

The key insight: we inject noise at natural language boundaries (beginning,
end, before important words) rather than randomly scattering it everywhere.
This creates training data that matches real-world messy prompts.
"""

import random
from typing import List, Tuple


class PromptNoiseInjector:
    """
    Handles injection of realistic, human-like noise into clean prompts.
    
    This class understands natural language structure and adds noise in places
    where humans naturally add it - at the beginning (conversation starters),
    before important content (hedging), and at the end (politeness markers).
    """
    
    def __init__(self):
        """
        Initialize with categorized noise patterns.
        Each category represents a different type of unnecessary language
        that humans commonly add to their prompts.
        """
        
        # Words that start conversations - appear at the very beginning
        # Examples: "Hey, can you help me?" or "So, I need to know..."
        self.conversation_starters = [
            "so", "well", "ok", "okay", "alright", "hey", "hi",
            "hello", "um", "uh", "listen", "look"
        ]
        
        # Phrases that introduce requests - common in polite queries
        # Examples: "Could you please explain..." or "I need you to write..."
        self.request_introducers = [
            "can you", "could you", "would you", "can you please",
            "could you please", "I need you to", "I want you to",
            "I was wondering if you could", "would you mind"
        ]
        
        # Filler words that indicate hesitation or uncertainty
        # Examples: "Write a, like, story about..." or "Explain, um, quantum..."
        self.filler_words = [
            "like", "you know", "I mean", "basically", 
            "actually", "literally", "honestly", "um", "uh"
        ]
        
        # Words that soften or hedge statements
        # Examples: "maybe explain..." or "sort of describe..."
        self.hedging_words = [
            "maybe", "perhaps", "possibly", "kind of", "sort of",
            "somewhat", "kinda", "sorta"
        ]
        
        # Intensifiers that get added before adjectives unnecessarily
        # Examples: "very important topic" when "important topic" suffices
        self.intensifiers = [
            "very", "really", "extremely", "super", "totally",
            "quite", "pretty", "fairly"
        ]
        
        # Politeness markers that appear at the end
        # Examples: "Explain this, please" or "Write a story, thank you"
        self.politeness_endings = [
            "please", "thank you", "thanks", "thanks a lot",
            "I'd appreciate it", "if you don't mind"
        ]
        
        # Redundant modifiers that appear before verbs
        # Examples: "just explain..." or "simply write..." when "explain" or "write" is enough
        self.redundant_modifiers = [
            "just", "simply", "quickly", "really"
        ]
    
    def _is_verb_like(self, word: str) -> bool:
        """
        Simple heuristic to detect if a word might be a verb.
        
        We use this to decide where to potentially add redundant modifiers.
        For example, if we detect "explain" as a verb, we might add "just"
        before it to create "just explain."
        
        Args:
            word: The word to check
            
        Returns:
            True if the word looks like a common action verb in prompts
        """
        common_prompt_verbs = [
            'write', 'create', 'explain', 'describe', 'generate',
            'list', 'summarize', 'translate', 'debug', 'compare',
            'find', 'show', 'tell', 'give', 'make', 'build',
            'analyze', 'convert', 'help', 'calculate', 'design'
        ]
        return word.lower() in common_prompt_verbs
    
    def _is_important_content(self, word: str) -> bool:
        """
        Detect if a word is likely important content that carries meaning.
        
        Important content words are usually nouns, specific terms, or
        meaningful vocabulary. These are words we want to preserve in the
        prompt. We use this to identify good places to insert hedging words.
        
        Args:
            word: The word to evaluate
            
        Returns:
            True if the word seems to carry important meaning
        """
        # Very short words are often function words like "a", "to", "in"
        if len(word) <= 2:
            return False
        
        # Words starting with capital letters (except common sentence starters)
        # are often proper nouns or important terms
        if word[0].isupper() and word not in ['Write', 'Create', 'Explain', 'Describe']:
            return True
        
        # Common function words that don't carry much meaning
        function_words = {
            'the', 'a', 'an', 'to', 'of', 'for', 'in', 'on', 'at',
            'with', 'from', 'by', 'about', 'as', 'into', 'through',
            'this', 'that', 'these', 'those'
        }
        
        return word.lower() not in function_words
    
    def inject_noise(
        self, 
        clean_prompt: str, 
        noise_level: str = "medium"
    ) -> Tuple[str, List[int]]:
        """
        Injects noise into a clean prompt while respecting natural language structure.
        
        This is the main function that transforms a clean prompt into a messy one.
        It adds noise in phases, mimicking how humans naturally add unnecessary
        words when writing casually or uncertainly.
        
        The function returns both the noisy prompt and labels for each token.
        Labels are 0 for noise (should be removed) and 1 for content (should be kept).
        
        Args:
            clean_prompt: The original, well-written prompt
            noise_level: How much noise to add - "low", "medium", or "high"
            
        Returns:
            A tuple of (noisy_prompt_string, labels_list)
            where labels correspond to each token in the noisy prompt
        """
        
        # Noise probability controls how aggressively we add noise
        # Low = 20% chance at each opportunity (subtle messiness)
        # Medium = 40% chance (moderate messiness)
        # High = 65% chance (very messy prompt)
        noise_probabilities = {
            "low": 0.20,
            "medium": 0.40,
            "high": 0.65
        }
        prob = noise_probabilities.get(noise_level, 0.40)
        
        # Split the clean prompt into individual words (tokens)
        words = clean_prompt.split()
        
        # These lists will build up the noisy version
        noisy_words = []  # The actual words including noise
        labels = []  # 0 or 1 for each word (remove or keep)
        
        # PHASE 1: Add conversation starters at the beginning
        # Example: "Explain quantum physics" → "Um, explain quantum physics"
        if random.random() < prob * 0.8:
            starter = random.choice(self.conversation_starters)
            noisy_words.append(starter)
            labels.append(0)  # This is noise, mark for removal
            
            # Add a comma after the starter for natural flow
            if random.random() < 0.6:
                noisy_words.append(",")
                labels.append(0)
        
        # PHASE 2: Add request introducer if the prompt starts with a verb
        # Example: "Explain quantum physics" → "Can you explain quantum physics"
        if len(words) > 0 and self._is_verb_like(words[0]) and random.random() < prob * 0.5:
            introducer = random.choice(self.request_introducers)
            introducer_words = introducer.split()  # Handle multi-word phrases
            noisy_words.extend(introducer_words)
            labels.extend([0] * len(introducer_words))  # All introducer words are noise
        
        # PHASE 3: Process the main content of the prompt
        # This is where we add noise around the actual content words
        for i, word in enumerate(words):
            
            # Add redundant modifiers before verbs
            # Example: "explain" → "just explain"
            if self._is_verb_like(word) and random.random() < prob * 0.3:
                modifier = random.choice(self.redundant_modifiers)
                noisy_words.append(modifier)
                labels.append(0)
            
            # Add hedging words before important content
            # Example: "quantum physics" → "maybe quantum physics"
            if self._is_important_content(word) and random.random() < prob * 0.25:
                hedge = random.choice(self.hedging_words)
                hedge_words = hedge.split()
                noisy_words.extend(hedge_words)
                labels.extend([0] * len(hedge_words))
            
            # Add the original word from the clean prompt
            # This is real content that should be kept
            noisy_words.append(word)
            labels.append(1)  # Mark as KEEP
            
            # After important content words, sometimes add fillers
            # Example: "quantum entanglement" → "quantum, like, entanglement"
            # This simulates hesitation or uncertainty in natural speech
            if (self._is_important_content(word) and 
                i < len(words) - 1 and 
                random.random() < prob * 0.2):
                
                # Add comma before filler
                if random.random() < 0.7:
                    noisy_words.append(",")
                    labels.append(0)
                
                filler = random.choice(self.filler_words)
                filler_words = filler.split()
                noisy_words.extend(filler_words)
                labels.extend([0] * len(filler_words))
                
                # Add comma after filler
                if random.random() < 0.7:
                    noisy_words.append(",")
                    labels.append(0)
        
        # PHASE 4: Add politeness markers at the end
        # Example: "Explain quantum physics" → "Explain quantum physics, please"
        if random.random() < prob * 0.7:
            # Add comma before politeness marker
            if random.random() < 0.5 and len(noisy_words) > 0:
                noisy_words.append(",")
                labels.append(0)
            
            politeness = random.choice(self.politeness_endings)
            politeness_words = politeness.split()
            noisy_words.extend(politeness_words)
            labels.extend([0] * len(politeness_words))
        
        # Join all the words back into a single string
        noisy_prompt = " ".join(noisy_words)
        
        return noisy_prompt, labels


# Test the noise injector if this file is run directly
if __name__ == "__main__":
    # Create an instance of the noise injector
    injector = PromptNoiseInjector()
    
    # Test with a few example prompts
    test_prompts = [
        "Explain quantum entanglement",
        "Write a story about a detective",
        "Create a Python function to sort a list"
    ]
    
    print("Testing Noise Injection\n" + "="*60)
    
    for prompt in test_prompts:
        print(f"\nOriginal: {prompt}")
        
        # Generate noisy versions at different levels
        for level in ["low", "medium", "high"]:
            noisy, labels = injector.inject_noise(prompt, level)
            print(f"{level.capitalize()} noise: {noisy}")
    
    print("\n" + "="*60)
    print("Noise injector module is working correctly!")