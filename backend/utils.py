# from transformers import AutoModelForCausalLM, AutoTokenizer
# import torch

# class LLM:
#     def __init__(self, model_name):
#         self.model_name = model_name
#         print(f"[INFO] Loading model {model_name}...")
#         self.tokenizer = AutoTokenizer.from_pretrained(model_name)
#         self.model = AutoModelForCausalLM.from_pretrained(model_name)
#         self.model.eval()
#         if torch.cuda.is_available():
#             self.model.to("cuda")
#         print(f"[INFO] Model {model_name} loaded on {'cuda' if torch.cuda.is_available() else 'cpu'}.")

#     # Mid-word completion
#     def complete_word(self, partial_word, top_k=5):
#         try:
#             input_ids = self.tokenizer.encode(partial_word, return_tensors="pt")
#             if torch.cuda.is_available():
#                 input_ids = input_ids.to("cuda")

#             with torch.no_grad():
#                 outputs = self.model.generate(
#                     input_ids,
#                     max_new_tokens=5,
#                     do_sample=True,
#                     top_k=top_k,
#                     num_return_sequences=top_k,
#                     pad_token_id=self.tokenizer.eos_token_id,
#                     eos_token_id=self.tokenizer.eos_token_id
#                 )

#             suggestions = []
#             for out in outputs:
#                 text = self.tokenizer.decode(out, skip_special_tokens=True)
#                 if text.startswith(partial_word):
#                     completion = text[len(partial_word):].split()[0] if len(text) > len(partial_word) else ""
#                     if completion:
#                         suggestions.append(completion)
#             return suggestions[:top_k] if suggestions else [""]
#         except Exception as e:
#             print(f"[ERROR] complete_word failed: {e}")
#             return [""]

#     # Next-word prediction
#     def predict_next_word(self, text, top_k=5):
#         try:
#             input_ids = self.tokenizer.encode(text, return_tensors="pt")
#             if torch.cuda.is_available():
#                 input_ids = input_ids.to("cuda")

#             with torch.no_grad():
#                 outputs = self.model.generate(
#                     input_ids,
#                     max_new_tokens=5,
#                     do_sample=True,
#                     top_k=top_k,
#                     num_return_sequences=top_k,
#                     pad_token_id=self.tokenizer.eos_token_id,
#                     eos_token_id=self.tokenizer.eos_token_id
#                 )

#             suggestions = []
#             for out in outputs:
#                 decoded = self.tokenizer.decode(out, skip_special_tokens=True)
#                 next_word = decoded[len(text):].split()[0] if len(decoded) > len(text) else ""
#                 if next_word:
#                     suggestions.append(next_word)
#             return suggestions[:top_k] if suggestions else [""]
#         except Exception as e:
#             print(f"[ERROR] predict_next_word failed: {e}")
#             return [""]



# from transformers import AutoModelForCausalLM, AutoTokenizer
# import torch
# import re

# class LLM:
#     def __init__(self, model_name):
#         self.model_name = model_name
#         print(f"[INFO] Loading model {model_name}...")
#         self.tokenizer = AutoTokenizer.from_pretrained(model_name)
#         self.model = AutoModelForCausalLM.from_pretrained(model_name)
#         self.model.eval()
#         # device
#         self.device = "cuda" if torch.cuda.is_available() else "cpu"
#         self.model.to(self.device)
#         print(f"[INFO] Model {model_name} loaded on {self.device}.")

#     # helper: keep only letters
#     def _clean_token(self, tok: str) -> str:
#         return re.sub(r'[^A-Za-z]', '', tok)

#     # Mid-word completion
#     def complete_word(self, partial_word, top_k=6):
#         """
#         Returns up to `top_k` alphabetic completions for the partial_word.
#         Each returned item is the completed full word (partial_word + suffix).
#         """
#         try:
#             # tokenize with attention mask
#             inputs = self.tokenizer(partial_word, return_tensors="pt")
#             for k, v in inputs.items():
#                 inputs[k] = v.to(self.device)

#             # generate more candidates than needed so we can filter
#             num_return = max(8, top_k * 3)
#             with torch.no_grad():
#                 outputs = self.model.generate(
#                     **inputs,
#                     max_new_tokens=8,
#                     do_sample=True,
#                     top_k=50,
#                     top_p=0.95,
#                     temperature=0.9,
#                     num_return_sequences=num_return,
#                     pad_token_id=self.tokenizer.eos_token_id,
#                     eos_token_id=self.tokenizer.eos_token_id,
#                     early_stopping=True
#                 )

#             seen = []
#             for out in outputs:
#                 text = self.tokenizer.decode(out, skip_special_tokens=True)
#                 # suffix after the partial_word
#                 suffix = text[len(partial_word):].strip()
#                 if not suffix:
#                     continue
#                 # take first token after partial
#                 candidate = suffix.split()[0]
#                 candidate_clean = self._clean_token(candidate)
#                 if not candidate_clean:
#                     continue

#                 # form full word
#                 # if candidate_clean already includes the partial_word at start, use it
#                 if candidate_clean.lower().startswith(partial_word.lower()):
#                     full = candidate_clean
#                 else:
#                     full = partial_word + candidate_clean

#                 # normalized uniqueness (keep original case returned)
#                 if full.lower() not in [s.lower() for s in seen]:
#                     seen.append(full)
#                 if len(seen) >= top_k:
#                     break

#             return seen if seen else [""]
#         except Exception as e:
#             print(f"[ERROR] complete_word failed: {e}")
#             return [""]

#     # Next-word prediction
#     def predict_next_word(self, text, top_k=6):
#         """
#         Returns up to `top_k` alphabetic next-word suggestions for the given text.
#         """
#         try:
#             inputs = self.tokenizer(text, return_tensors="pt")
#             for k, v in inputs.items():
#                 inputs[k] = v.to(self.device)

#             num_return = max(8, top_k * 3)
#             with torch.no_grad():
#                 outputs = self.model.generate(
#                     **inputs,
#                     max_new_tokens=8,
#                     do_sample=True,
#                     top_k=50,
#                     top_p=0.95,
#                     temperature=0.9,
#                     num_return_sequences=num_return,
#                     pad_token_id=self.tokenizer.eos_token_id,
#                     eos_token_id=self.tokenizer.eos_token_id,
#                     early_stopping=True
#                 )

#             seen = []
#             for out in outputs:
#                 decoded = self.tokenizer.decode(out, skip_special_tokens=True)
#                 tail = decoded[len(text):].strip()
#                 if not tail:
#                     continue
#                 candidate = tail.split()[0]
#                 candidate_clean = self._clean_token(candidate)
#                 if not candidate_clean:
#                     continue

#                 if candidate_clean.lower() not in [s.lower() for s in seen]:
#                     seen.append(candidate_clean)
#                 if len(seen) >= top_k:
#                     break

#             return seen if seen else [""]
#         except Exception as e:
#             print(f"[ERROR] predict_next_word failed: {e}")
#             return [""]


from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import torch.nn.functional as F
import re
import logging
from typing import List, Dict, Optional, Tuple
from functools import lru_cache
import numpy as np
from collections import defaultdict
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LLM:
    def __init__(self, model_name: str, max_length: int = 512, temperature: float = 0.7):
        self.model_name = model_name
        self.max_length = max_length
        self.temperature = temperature
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        logger.info(f"Loading model {model_name} on {self.device}...")
        start_time = time.time()
        
        try:
            # Load tokenizer with better handling
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                padding_side="left",  # Better for generation
                clean_up_tokenization_spaces=True
            )
            
            # Add pad token if it doesn't exist
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model with optimizations
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                low_cpu_mem_usage=True
            )
            
            self.model.eval()
            if self.device == "cpu":
                self.model.to(self.device)
            
            # Model-specific configurations
            self.vocab_size = len(self.tokenizer)
            self.model_type = self._detect_model_type()
            
            # Caching for frequent operations
            self._token_cache = {}
            self._word_boundary_cache = {}
            
            load_time = time.time() - start_time
            logger.info(f"Model {model_name} loaded successfully in {load_time:.2f}s")
            logger.info(f"Vocab size: {self.vocab_size}, Model type: {self.model_type}")
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            raise
    
    def _detect_model_type(self) -> str:
        """Detect model type for specific optimizations"""
        model_name_lower = self.model_name.lower()
        if "gpt" in model_name_lower:
            return "gpt"
        elif "bloom" in model_name_lower:
            return "bloom"
        elif "neo" in model_name_lower:
            return "neo"
        return "unknown"
    
    @lru_cache(maxsize=10000)
    def _clean_and_validate_token(self, token: str, min_length: int = 1) -> Optional[str]:
        """Enhanced token cleaning with caching"""
        if not token:
            return None
        
        # Remove special characters and whitespace
        cleaned = re.sub(r'[^\w\'-]', '', token.strip())
        
        # Validate cleaned token
        if (len(cleaned) >= min_length and 
            not cleaned.isdigit() and  # Skip pure numbers
            not re.match(r'^[^\w]+$', cleaned) and  # Skip pure punctuation
            re.match(r'^[A-Za-z]', cleaned)):  # Must start with letter
            return cleaned
        
        return None
    
    def _get_word_boundary_tokens(self, text: str) -> List[int]:
        """Get tokens that represent complete words"""
        cache_key = hash(text)
        if cache_key in self._word_boundary_cache:
            return self._word_boundary_cache[cache_key]
        
        # Encode text and find word boundaries
        encoded = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        tokens = encoded["input_ids"][0].tolist()
        
        # Cache result
        self._word_boundary_cache[cache_key] = tokens
        return tokens
    
    def _filter_contextual_tokens(
        self, 
        logits: torch.Tensor, 
        context: str, 
        filter_type: str = "next_word"
    ) -> torch.Tensor:
        """Apply contextual filtering to improve relevance"""
        
        # Temperature scaling
        logits = logits / self.temperature
        
        # Model-specific adjustments
        if self.model_type == "gpt":
            # GPT models tend to repeat, so reduce repetition
            if len(context.split()) > 3:
                last_words = set(context.lower().split()[-3:])
                for i, token_id in enumerate(range(len(logits))):
                    token = self.tokenizer.decode([token_id]).strip().lower()
                    if token in last_words:
                        logits[token_id] *= 0.7  # Reduce probability of repetition
        
        # Filter out unwanted tokens based on context
        if filter_type == "completion":
            # For word completion, boost alphabetic continuations
            for i in range(len(logits)):
                token = self.tokenizer.decode([i]).strip()
                if token and not re.match(r'^[A-Za-z]', token):
                    logits[i] *= 0.3  # Reduce non-alphabetic tokens
        
        return logits
    
    def complete_word(self, partial_word: str, top_k: int = 6, context: str = "") -> List[str]:
        """
        Enhanced mid-word completion with better context awareness
        """
        try:
            if not partial_word.strip():
                return []
            
            partial_word = partial_word.strip()
            
            # Use context for better predictions
            input_text = f"{context} {partial_word}".strip() if context else partial_word
            
            # Tokenize input
            inputs = self.tokenizer(
                input_text, 
                return_tensors="pt", 
                max_length=self.max_length,
                truncation=True,
                padding=False
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits[:, -1, :]
                
                # Apply contextual filtering
                logits = self._filter_contextual_tokens(logits, input_text, "completion")
                
                # Get top predictions
                probs = F.softmax(logits, dim=-1)
                top_probs, top_indices = torch.topk(probs, min(top_k * 50, self.vocab_size))
            
            completions = []
            seen_completions = set()
            
            for idx in top_indices[0]:
                token = self.tokenizer.decode(idx, skip_special_tokens=True).strip()
                
                if not token:
                    continue
                
                # Handle subword tokens properly
                full_word = None
                
                # Case 1: Token starts with partial word (direct completion)
                if token.lower().startswith(partial_word.lower()):
                    full_word = token
                # Case 2: Token is a continuation (for subword tokenizers)
                elif len(token) > 0 and token[0].isalpha():
                    # Try combining with partial word
                    combined = partial_word + token
                    if self._clean_and_validate_token(combined, len(partial_word) + 1):
                        full_word = combined
                
                # Validate and add completion
                if full_word:
                    cleaned_word = self._clean_and_validate_token(full_word, len(partial_word) + 1)
                    if (cleaned_word and 
                        cleaned_word.lower() not in seen_completions and
                        len(cleaned_word) > len(partial_word)):
                        
                        completions.append(cleaned_word)
                        seen_completions.add(cleaned_word.lower())
                        
                        if len(completions) >= top_k:
                            break
            
            # Fallback: if no good completions, try a different approach
            if len(completions) < max(2, top_k // 2):
                fallback_completions = self._fallback_word_completion(partial_word, top_k - len(completions))
                for comp in fallback_completions:
                    if comp.lower() not in seen_completions:
                        completions.append(comp)
                        seen_completions.add(comp.lower())
            
            return completions[:top_k]
            
        except Exception as e:
            logger.error(f"complete_word failed for '{partial_word}': {e}")
            return []
    
    def _fallback_word_completion(self, partial_word: str, count: int) -> List[str]:
        """Fallback completion using common word patterns"""
        fallbacks = []
        
        # Common word endings based on partial word characteristics
        if len(partial_word) >= 3:
            common_endings = ['ing', 'ed', 'er', 'ly', 'ion', 'tion', 'ness', 'ment']
            for ending in common_endings:
                candidate = partial_word + ending
                if self._clean_and_validate_token(candidate, len(partial_word) + 2):
                    fallbacks.append(candidate)
                    if len(fallbacks) >= count:
                        break
        
        return fallbacks
    
    def predict_next_word(self, text: str, top_k: int = 6) -> List[str]:
        """
        Enhanced next word prediction with better context handling
        """
        try:
            if not text.strip():
                # Return common starting words for empty input
                return self._get_common_starting_words(top_k)
            
            text = text.strip()
            
            # Limit context length for better performance
            words = text.split()
            if len(words) > 50:  # Keep last 50 words
                text = " ".join(words[-50:])
            
            # Tokenize with proper handling
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                max_length=self.max_length,
                truncation=True,
                padding=False
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits[:, -1, :]
                
                # Apply contextual filtering
                logits = self._filter_contextual_tokens(logits, text, "next_word")
                
                # Get predictions
                probs = F.softmax(logits, dim=-1)
                top_probs, top_indices = torch.topk(probs, min(top_k * 30, self.vocab_size))
            
            suggestions = []
            seen_suggestions = set()
            
            for idx in top_indices[0]:
                token = self.tokenizer.decode(idx, skip_special_tokens=True).strip()
                
                # Clean and validate token
                cleaned_token = self._clean_and_validate_token(token, 2)
                
                if (cleaned_token and 
                    cleaned_token.lower() not in seen_suggestions and
                    self._is_reasonable_next_word(cleaned_token, text)):
                    
                    suggestions.append(cleaned_token)
                    seen_suggestions.add(cleaned_token.lower())
                    
                    if len(suggestions) >= top_k:
                        break
            
            # Ensure we have suggestions
            if len(suggestions) < max(2, top_k // 2):
                fallback_words = self._get_fallback_words(text, top_k - len(suggestions))
                for word in fallback_words:
                    if word.lower() not in seen_suggestions:
                        suggestions.append(word)
                        seen_suggestions.add(word.lower())
            
            return suggestions[:top_k]
            
        except Exception as e:
            logger.error(f"predict_next_word failed for text length {len(text)}: {e}")
            return []
    
    def _is_reasonable_next_word(self, word: str, context: str) -> bool:
        """Check if a word is reasonable given the context"""
        word_lower = word.lower()
        
        # Skip very short words unless they're common
        if len(word) < 2:
            return word_lower in ['a', 'i']
        
        # Skip words that are too long
        if len(word) > 15:
            return False
        
        # Context-based filtering
        context_words = context.lower().split()
        
        # Avoid immediate repetition of the last word
        if len(context_words) > 0 and word_lower == context_words[-1]:
            return False
        
        # Boost common words
        common_words = {
            'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
            'by', 'from', 'about', 'into', 'through', 'during', 'before', 'after',
            'above', 'below', 'up', 'down', 'out', 'off', 'over', 'under', 'again',
            'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
            'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other',
            'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
            'than', 'too', 'very', 'can', 'will', 'just', 'should', 'now'
        }
        
        if word_lower in common_words:
            return True
        
        # Check for reasonable word patterns
        if re.match(r'^[a-zA-Z][a-zA-Z\'-]*[a-zA-Z]$', word) or len(word) <= 3:
            return True
        
        return False
    
    @lru_cache(maxsize=100)
    def _get_common_starting_words(self, count: int) -> List[str]:
        """Get common words for starting sentences"""
        common_starters = [
            "The", "This", "That", "These", "Those", "A", "An", "In", "On", "At",
            "For", "With", "By", "From", "To", "Of", "About", "Through", "During",
            "Before", "After", "While", "When", "Where", "Why", "How", "What",
            "Which", "Who", "Many", "Some", "All", "Most", "Few", "Several",
            "Each", "Every", "Any", "No", "One", "Two", "First", "Last", "Next",
            "Previous", "New", "Old", "Good", "Bad", "Big", "Small", "Long", "Short"
        ]
        return common_starters[:count]
    
    def _get_fallback_words(self, context: str, count: int) -> List[str]:
        """Get fallback words based on context"""
        words = context.lower().split()
        
        if not words:
            return self._get_common_starting_words(count)
        
        last_word = words[-1] if words else ""
        
        # Context-specific fallbacks
        contextual_words = {
            'the': ['best', 'most', 'first', 'last', 'only', 'main', 'next', 'same'],
            'and': ['the', 'then', 'also', 'now', 'here', 'there', 'this', 'that'],
            'is': ['a', 'an', 'the', 'not', 'very', 'quite', 'really', 'still'],
            'was': ['a', 'an', 'the', 'not', 'very', 'quite', 'really', 'still'],
            'will': ['be', 'have', 'not', 'also', 'soon', 'never', 'always', 'probably'],
            'can': ['be', 'have', 'not', 'also', 'help', 'make', 'see', 'do'],
        }
        
        if last_word in contextual_words:
            return contextual_words[last_word][:count]
        
        # General fallbacks
        general_fallbacks = [
            'and', 'the', 'of', 'to', 'in', 'for', 'with', 'on', 'at', 'by',
            'is', 'was', 'are', 'were', 'be', 'been', 'have', 'has', 'had',
            'will', 'would', 'can', 'could', 'should', 'may', 'might', 'must'
        ]
        
        return general_fallbacks[:count]
    
    def get_model_info(self) -> Dict:
        """Get model information for debugging"""
        return {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "device": self.device,
            "vocab_size": self.vocab_size,
            "max_length": self.max_length,
            "temperature": self.temperature,
            "cache_size": len(self._token_cache),
            "word_boundary_cache_size": len(self._word_boundary_cache)
        }
    
    def clear_cache(self):
        """Clear internal caches to free memory"""
        self._token_cache.clear()
        self._word_boundary_cache.clear()
        # Clear LRU caches
        self._clean_and_validate_token.cache_clear()
        self._get_common_starting_words.cache_clear()
        logger.info("Caches cleared")
    
    def __del__(self):
        """Cleanup when object is destroyed"""
        try:
            if hasattr(self, 'model') and self.model is not None:
                del self.model
            if hasattr(self, 'tokenizer') and self.tokenizer is not None:
                del self.tokenizer
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        except:
            pass