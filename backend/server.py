# from fastapi import FastAPI, WebSocket
# import uvicorn
# from utils import LLM
# import traceback

# app = FastAPI()

# # -------------------------------
# # Load all models in memory
# # -------------------------------
# models = {
#     "gpt2-medium": LLM("gpt2-medium"),
#     "gpt-neo-125m": LLM("EleutherAI/gpt-neo-125M"),
#     "bloom-560m": LLM("bigscience/bloom-560m")
# }

# client_models = {}  # track selected model per client

# @app.websocket("/ws")
# async def websocket_endpoint(websocket: WebSocket):
#     await websocket.accept()
#     client_models[websocket] = "gpt2-medium"  # default
#     print(f"[INFO] New client connected. Default model: gpt2-medium")

#     try:
#         while True:
#             try:
#                 data = await websocket.receive_text()
#                 data = data.strip()
#                 if not data:
#                     await websocket.send_text("")
#                     continue

#                 # -------------------------------
#                 # Model switching
#                 # -------------------------------
#                 if data.startswith("MODEL:"):
#                     model_name = data.replace("MODEL:", "").strip()
#                     if model_name in models:
#                         client_models[websocket] = model_name
#                         await websocket.send_text(f"Switched to {model_name}")
#                         print(f"[INFO] Client switched to model: {model_name}")
#                     else:
#                         await websocket.send_text(f"Invalid model: {model_name}")
#                     continue

#                 # -------------------------------
#                 # Generate suggestions
#                 # -------------------------------
#                 selected_model = client_models[websocket]
#                 llm = models[selected_model]

#                 last_char = data[-1]
#                 suggestions = []
#                 if last_char.isalpha():
#                     # mid-word completion
#                     last_word = data.split()[-1]
#                     completions = llm.complete_word(last_word, top_k=5)
#                     suggestions = [last_word + c for c in completions if c]
#                 else:
#                     # next-word prediction
#                     suggestions = llm.predict_next_word(data, top_k=5)

#                 # Always send string
#                 await websocket.send_text(", ".join([s for s in suggestions if s]))

#             except Exception as e:
#                 print(f"[ERROR] WebSocket iteration failed: {e}")
#                 await websocket.send_text("")
#                 continue

#     except Exception as e:
#         print(f"[INFO] Client disconnected: {e}")
#     finally:
#         client_models.pop(websocket, None)
#         print(f"[INFO] Cleaned up client connection.")


# if __name__ == "__main__":
#     print("[INFO] Starting FastAPI WebSocket server on ws://localhost:8000/ws ...")
#     uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True, log_level="info")





# from fastapi import FastAPI, WebSocket
# import uvicorn
# from utils import LLM
# import traceback
# import re

# app = FastAPI()

# # -------------------------------
# # Load all models in memory
# # -------------------------------
# models = {
#     "gpt2-medium": LLM("gpt2-medium"),
#     "gpt-neo-125m": LLM("EleutherAI/gpt-neo-125M"),
#     "bloom-560m": LLM("bigscience/bloom-560m")
# }

# client_models = {}  # track selected model per client

# @app.websocket("/ws")
# async def websocket_endpoint(websocket: WebSocket):
#     await websocket.accept()
#     client_models[websocket] = "gpt2-medium"  # default
#     print(f"[INFO] New client connected. Default model: gpt2-medium")

#     try:
#         while True:
#             try:
#                 data = await websocket.receive_text()
#                 # DO NOT strip trailing spaces here — we need to detect them.
#                 if data is None:
#                     await websocket.send_text("")
#                     continue

#                 # if empty string
#                 if data == "":
#                     await websocket.send_text("")
#                     continue

#                 # -------------------------------
#                 # Model switching (explicit)
#                 # -------------------------------
#                 if data.startswith("MODEL:"):
#                     model_name = data.split(":", 1)[1].strip()
#                     if model_name in models:
#                         client_models[websocket] = model_name
#                         # send explicit model-switched event
#                         await websocket.send_text(f"MODEL_SWITCHED:{model_name}")
#                         print(f"[INFO] Client switched to model: {model_name}")
#                     else:
#                         await websocket.send_text(f"INVALID_MODEL:{model_name}")
#                     continue

#                 # -------------------------------
#                 # Generate suggestions
#                 # -------------------------------
#                 selected_model = client_models.get(websocket, "gpt2-medium")
#                 llm = models[selected_model]

#                 # detect last char
#                 last_char = data[-1] if len(data) > 0 else " "
#                 suggestions = []

#                 # If last char is whitespace -> next-word prediction
#                 if last_char.isspace():
#                     next_words = llm.predict_next_word(data, top_k=6)
#                     # already cleaned in LLM
#                     suggestions = [w for w in next_words if w]
#                 else:
#                     # mid-word completion: extract last alphanumeric fragment
#                     m = re.search(r'([A-Za-z]+)$', data)
#                     last_word = m.group(1) if m else ""
#                     if last_word:
#                         completions = llm.complete_word(last_word, top_k=6)
#                         # completions are full words or suffixes cleaned by LLM; ensure we produce sensible full words
#                         fulls = []
#                         for comp in completions:
#                             if not comp:
#                                 continue
#                             # if comp already includes the partial, use it; else append
#                             if comp.lower().startswith(last_word.lower()):
#                                 full_word = comp
#                             else:
#                                 full_word = last_word + comp
#                             # filter alphabetic
#                             if re.fullmatch(r'[A-Za-z]+', full_word):
#                                 if full_word.lower() not in [s.lower() for s in fulls]:
#                                     fulls.append(full_word)
#                             if len(fulls) >= 6:
#                                 break
#                         suggestions = fulls
#                     else:
#                         # fallback to next-word if cannot find a last word
#                         suggestions = llm.predict_next_word(data, top_k=6)

#                 # send back comma-separated suggestions (or empty)
#                 await websocket.send_text(", ".join(suggestions))

#             except Exception as e:
#                 print(f"[ERROR] WebSocket iteration failed: {e}")
#                 traceback.print_exc()
#                 # do not close; send empty response so frontend can continue
#                 try:
#                     await websocket.send_text("")
#                 except:
#                     pass
#                 continue

#     except Exception as e:
#         print(f"[INFO] Client disconnected: {e}")
#     finally:
#         client_models.pop(websocket, None)
#         print(f"[INFO] Cleaned up client connection.")


# if __name__ == "__main__":
#     print("[INFO] Starting FastAPI WebSocket server on ws://localhost:8000/ws ...")
#     uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True, log_level="info")


from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn
from utils import LLM
import traceback
import re
import asyncio
from typing import Dict, List, Set
import logging
from collections import defaultdict
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

# -------------------------------
# Optimized model loading with caching
# -------------------------------
class ModelManager:
    def __init__(self):
        self.models = {}
        self.model_usage = defaultdict(int)
        self.prediction_cache = {}
        self.cache_max_size = 1000
        self.load_models()
    
    def load_models(self):
        """Load models with better error handling"""
        model_configs = {
            "gpt2-medium": "gpt2-medium",
            "gpt-neo-125m": "EleutherAI/gpt-neo-125M",
            "bloom-560m": "bigscience/bloom-560m"
        }
        
        for name, model_path in model_configs.items():
            try:
                logger.info(f"Loading model: {name}")
                self.models[name] = LLM(model_path)
                logger.info(f"Successfully loaded: {name}")
            except Exception as e:
                logger.error(f"Failed to load {name}: {e}")
    
    def get_model(self, model_name: str) -> LLM:
        """Get model and track usage"""
        if model_name in self.models:
            self.model_usage[model_name] += 1
            return self.models[model_name]
        return self.models.get("gpt2-medium")  # fallback
    
    def get_cached_prediction(self, cache_key: str):
        """Get prediction from cache"""
        return self.prediction_cache.get(cache_key)
    
    def cache_prediction(self, cache_key: str, result):
        """Cache prediction with size limit"""
        if len(self.prediction_cache) >= self.cache_max_size:
            # Remove oldest entries (simple FIFO)
            oldest_keys = list(self.prediction_cache.keys())[:100]
            for key in oldest_keys:
                del self.prediction_cache[key]
        
        self.prediction_cache[cache_key] = result

model_manager = ModelManager()
client_models = {}  # track selected model per client

class TextPredictor:
    """Enhanced text prediction with context awareness"""
    
    @staticmethod
    def extract_context(text: str, max_context_words: int = 10) -> str:
        """Extract relevant context for better predictions"""
        words = text.strip().split()
        if len(words) <= max_context_words:
            return text
        return " ".join(words[-max_context_words:])
    
    @staticmethod
    def is_valid_word(word: str) -> bool:
        """Enhanced word validation"""
        if not word or len(word) < 2:
            return False
        # Allow letters, numbers, hyphens, apostrophes
        return bool(re.match(r"^[A-Za-z][A-Za-z0-9'-]*$", word))
    
    @staticmethod
    def calculate_word_relevance(word: str, context: str) -> float:
        """Calculate relevance score based on context"""
        score = 1.0
        
        # Penalize very short or very long words
        if len(word) < 3:
            score *= 0.7
        elif len(word) > 12:
            score *= 0.8
        
        # Boost common word patterns
        if word.endswith(('ing', 'ed', 'er', 'ly', 'tion')):
            score *= 1.1
        
        # Context-based scoring (simple approach)
        context_words = context.lower().split()
        word_lower = word.lower()
        
        # Boost if similar words exist in context
        for ctx_word in context_words[-5:]:  # Check last 5 words
            if ctx_word and len(ctx_word) > 2:
                if word_lower.startswith(ctx_word[:3]) or ctx_word.startswith(word_lower[:3]):
                    score *= 1.2
        
        return score
    
    @staticmethod
    async def get_next_word_suggestions(
        llm: LLM, 
        text: str, 
        top_k: int = 15
    ) -> List[str]:
        """Get context-aware next word suggestions"""
        context = TextPredictor.extract_context(text)
        
        try:
            # Get predictions with larger top_k for better filtering
            predictions = llm.predict_next_word(context, top_k=top_k * 2)
            
            # Filter and score predictions
            scored_words = []
            seen_words = set()
            
            for word in predictions:
                if not word or word.lower() in seen_words:
                    continue
                    
                if TextPredictor.is_valid_word(word):
                    score = TextPredictor.calculate_word_relevance(word, context)
                    scored_words.append((word, score))
                    seen_words.add(word.lower())
            
            # Sort by relevance score and return top results
            scored_words.sort(key=lambda x: x[1], reverse=True)
            return [word for word, _ in scored_words[:6]]
            
        except Exception as e:
            logger.error(f"Next word prediction failed: {e}")
            return []
    
    @staticmethod
    async def get_word_completions(
        llm: LLM, 
        partial_word: str, 
        context: str, 
        top_k: int = 15
    ) -> List[str]:
        """Get intelligent word completions"""
        if not partial_word:
            return []
        
        try:
            # Get completions from the model
            completions = llm.complete_word(partial_word, top_k=top_k * 2)
            
            valid_completions = []
            seen_words = set()
            
            for completion in completions:
                if not completion:
                    continue
                
                # Handle both prefix completion and full word replacement
                if completion.lower().startswith(partial_word.lower()):
                    full_word = completion
                else:
                    full_word = partial_word + completion
                
                if (TextPredictor.is_valid_word(full_word) and 
                    full_word.lower() not in seen_words and
                    len(full_word) > len(partial_word)):
                    
                    score = TextPredictor.calculate_word_relevance(full_word, context)
                    valid_completions.append((full_word, score))
                    seen_words.add(full_word.lower())
            
            # Sort by relevance and return top results
            valid_completions.sort(key=lambda x: x[1], reverse=True)
            return [word for word, _ in valid_completions[:6]]
            
        except Exception as e:
            logger.error(f"Word completion failed: {e}")
            return []

# Initialize predictor
predictor = TextPredictor()

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    client_id = id(websocket)
    client_models[client_id] = "gpt2-medium"  # default
    logger.info(f"Client {client_id} connected. Default model: gpt2-medium")
    
    try:
        while True:
            try:
                data = await websocket.receive_text()
                
                # Handle empty or whitespace-only input
                if not data or not data.strip():
                    await websocket.send_text("")
                    continue
                
                start_time = time.time()
                
                # -------------------------------
                # Model switching
                # -------------------------------
                if data.startswith("MODEL:"):
                    model_name = data.split(":", 1)[1].strip()
                    if model_name in model_manager.models:
                        client_models[client_id] = model_name
                        await websocket.send_text(f"MODEL_SWITCHED:{model_name}")
                        logger.info(f"Client {client_id} switched to model: {model_name}")
                    else:
                        available_models = ", ".join(model_manager.models.keys())
                        await websocket.send_text(f"INVALID_MODEL:{model_name}. Available: {available_models}")
                    continue
                
                # Get status info
                if data.startswith("STATUS"):
                    model_name = client_models.get(client_id, "gpt2-medium")
                    cache_size = len(model_manager.prediction_cache)
                    await websocket.send_text(f"STATUS:Model={model_name},Cache={cache_size}")
                    continue
                
                # -------------------------------
                # Generate suggestions with caching
                # -------------------------------
                selected_model_name = client_models.get(client_id, "gpt2-medium")
                cache_key = f"{selected_model_name}:{hash(data)}"
                
                # Check cache first
                cached_result = model_manager.get_cached_prediction(cache_key)
                if cached_result:
                    await websocket.send_text(cached_result)
                    continue
                
                llm = model_manager.get_model(selected_model_name)
                suggestions = []
                
                # Determine prediction type
                last_char = data[-1] if data else " "
                
                if last_char.isspace():
                    # Next-word prediction
                    suggestions = await predictor.get_next_word_suggestions(llm, data.rstrip())
                else:
                    # Word completion
                    match = re.search(r"([A-Za-z][A-Za-z0-9'-]*)$", data)
                    if match:
                        partial_word = match.group(1)
                        context = data[:match.start()].strip()
                        suggestions = await predictor.get_word_completions(llm, partial_word, context)
                    else:
                        # Fallback to next-word prediction
                        suggestions = await predictor.get_next_word_suggestions(llm, data)
                
                # Ensure we have some suggestions
                if len(suggestions) < 3:
                    fallback_suggestions = await predictor.get_next_word_suggestions(
                        llm, 
                        predictor.extract_context(data, 3)  # Reduced context for fallback
                    )
                    for word in fallback_suggestions:
                        if word not in suggestions:
                            suggestions.append(word)
                        if len(suggestions) >= 6:
                            break
                
                # Format response
                result = ", ".join(suggestions) if suggestions else ""
                
                # Cache the result
                model_manager.cache_prediction(cache_key, result)
                
                # Send response
                await websocket.send_text(result)
                
                # Log performance
                processing_time = (time.time() - start_time) * 1000
                if processing_time > 100:  # Log slow requests
                    logger.warning(f"Slow prediction: {processing_time:.2f}ms for {len(data)} chars")
                
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"WebSocket iteration failed for client {client_id}: {e}")
                traceback.print_exc()
                try:
                    await websocket.send_text("")
                except:
                    pass
                continue
    
    except WebSocketDisconnect:
        logger.info(f"Client {client_id} disconnected normally")
    except Exception as e:
        logger.error(f"Client {client_id} disconnected with error: {e}")
    finally:
        client_models.pop(client_id, None)
        logger.info(f"Cleaned up client {client_id} connection")

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": len(model_manager.models),
        "active_connections": len(client_models),
        "cache_size": len(model_manager.prediction_cache)
    }

@app.get("/stats")
async def get_stats():
    """Get server statistics"""
    return {
        "model_usage": dict(model_manager.model_usage),
        "cache_size": len(model_manager.prediction_cache),
        "active_connections": len(client_models),
        "available_models": list(model_manager.models.keys())
    }

if __name__ == "__main__":
    logger.info("Starting FastAPI WebSocket server on ws://localhost:8000/ws ...")
    uvicorn.run(
        "server:app", 
        host="0.0.0.0", 
        port=8000, 
        reload=False,  # Disable reload in production
        log_level="info",
        access_log=False  # Disable access logs for better performance
    )