"""
Custom hook functions for LangChain backend operations
"""

import logging
import time
from typing import Dict, List, Any, Optional
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_core.documents import Document

# Setup logging
logger = logging.getLogger(__name__)

class DocumentProcessingHook(BaseCallbackHandler):
    """Hook for document processing operations"""
    
    def __init__(self):
        super().__init__()
        self.processed_docs = []
    
    def on_document_loaded(self, document: Document, **kwargs) -> None:
        """Called when a document is loaded"""
        logger.info(f"📄 Document loaded: {document.metadata.get('source', 'Unknown')}")
        self.processed_docs.append(document.metadata.get('source'))
    
    def on_document_split(self, chunks: List[Document], **kwargs) -> None:
        """Called when document is split into chunks"""
        logger.info(f"✂️ Document split into {len(chunks)} chunks")
    
    def on_document_embedded(self, document_id: str, chunk_count: int, **kwargs) -> None:
        """Called when document embeddings are created"""
        logger.info(f"🧠 Created embeddings for {chunk_count} chunks (doc: {document_id})")

class SearchHook(BaseCallbackHandler):
    """Hook for search operations"""
    
    def __init__(self):
        super().__init__()
        self.search_queries = []
        self.search_results = []
    
    def on_search_start(self, query: str, **kwargs) -> None:
        """Called when search starts"""
        logger.info(f"🔍 Starting search for: '{query}'")
        self.search_queries.append({
            'query': query,
            'timestamp': time.time()
        })
    
    def on_search_end(self, query: str, results: List[Dict], **kwargs) -> None:
        """Called when search ends"""
        logger.info(f"✅ Search completed: {len(results)} results for '{query}'")
        self.search_results.append({
            'query': query,
            'result_count': len(results),
            'timestamp': time.time()
        })
    
    def on_search_error(self, query: str, error: Exception, **kwargs) -> None:
        """Called when search fails"""
        logger.error(f"❌ Search failed for '{query}': {error}")

class VectorStoreHook(BaseCallbackHandler):
    """Hook for vector store operations"""
    
    def __init__(self):
        super().__init__()
        self.vector_operations = []
    
    def on_vector_store_query(self, query: str, results_count: int, **kwargs) -> None:
        """Called when vector store is queried"""
        logger.info(f"🎯 Vector query: '{query}' returned {results_count} results")
        self.vector_operations.append({
            'operation': 'query',
            'query': query,
            'results': results_count,
            'timestamp': time.time()
        })
    
    def on_vector_store_add(self, document_ids: List[str], **kwargs) -> None:
        """Called when documents are added to vector store"""
        logger.info(f"➕ Added {len(document_ids)} documents to vector store")
        self.vector_operations.append({
            'operation': 'add',
            'document_count': len(document_ids),
            'timestamp': time.time()
        })
    
    def on_vector_store_error(self, error: Exception, **kwargs) -> None:
        """Called when vector store operation fails"""
        logger.error(f"❌ Vector store error: {error}")

class LLMHook(BaseCallbackHandler):
    """Hook for LLM operations"""
    
    def __init__(self):
        super().__init__()
        self.llm_calls = []
    
    def on_llm_start(self, serialized: Dict[str, Any], prompts: List[str], **kwargs) -> None:
        """Called when LLM starts"""
        logger.info(f"🤖 LLM call started with {len(prompts)} prompts")
        self.llm_calls.append({
            'type': 'start',
            'prompt_count': len(prompts),
            'timestamp': time.time()
        })
    
    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        """Called when LLM ends"""
        logger.info(f"✅ LLM call completed")
        if self.llm_calls:
            self.llm_calls[-1]['status'] = 'completed'
            self.llm_calls[-1]['end_time'] = time.time()
    
    def on_llm_error(self, error: Exception, **kwargs) -> None:
        """Called when LLM fails"""
        logger.error(f"❌ LLM error: {error}")
        if self.llm_calls:
            self.llm_calls[-1]['status'] = 'error'
            self.llm_calls[-1]['error'] = str(error)

def setup_logging_hooks() -> Dict[str, BaseCallbackHandler]:
    """Setup all logging hooks"""
    hooks = {
        'document_hook': DocumentProcessingHook(),
        'search_hook': SearchHook(),
        'vector_hook': VectorStoreHook(),
        'llm_hook': LLMHook()
    }
    logger.info("🔧 Logging hooks initialized")
    return hooks

def setup_search_hooks() -> SearchHook:
    """Setup search-specific hooks"""
    hook = SearchHook()
    logger.info("🔍 Search hooks initialized")
    return hook

def setup_vector_store_hooks() -> VectorStoreHook:
    """Setup vector store hooks"""
    hook = VectorStoreHook()
    logger.info("🎯 Vector store hooks initialized")
    return hook

def setup_llm_hooks() -> LLMHook:
    """Setup LLM hooks"""
    hook = LLMHook()
    logger.info("🤖 LLM hooks initialized")
    return hook

def cleanup_hooks(hooks: Dict[str, BaseCallbackHandler]) -> None:
    """Cleanup and log hook statistics"""
    for name, hook in hooks.items():
        if hasattr(hook, 'processed_docs'):
            logger.info(f"📊 {name}: Processed {len(hook.processed_docs)} documents")
        if hasattr(hook, 'search_queries'):
            logger.info(f"📊 {name}: Executed {len(hook.search_queries)} searches")
        if hasattr(hook, 'vector_operations'):
            logger.info(f"📊 {name}: Performed {len(hook.vector_operations)} vector operations")
        if hasattr(hook, 'llm_calls'):
            logger.info(f"📊 {name}: Made {len(hook.llm_calls)} LLM calls")
    
    logger.info("🧹 Hooks cleanup completed")

# Utility functions for hook management
def get_hook_stats(hooks: Dict[str, BaseCallbackHandler]) -> Dict[str, Any]:
    """Get statistics from all hooks"""
    stats = {}
    
    for name, hook in hooks.items():
        hook_stats = {}
        
        if hasattr(hook, 'processed_docs'):
            hook_stats['processed_docs'] = len(hook.processed_docs)
        if hasattr(hook, 'search_queries'):
            hook_stats['search_queries'] = len(hook.search_queries)
        if hasattr(hook, 'vector_operations'):
            hook_stats['vector_operations'] = len(hook.vector_operations)
        if hasattr(hook, 'llm_calls'):
            hook_stats['llm_calls'] = len(hook.llm_calls)
            
        stats[name] = hook_stats
    
    return stats

def reset_hooks(hooks: Dict[str, BaseCallbackHandler]) -> None:
    """Reset all hook counters and data"""
    for hook in hooks.values():
        if hasattr(hook, 'processed_docs'):
            hook.processed_docs.clear()
        if hasattr(hook, 'search_queries'):
            hook.search_queries.clear()
        if hasattr(hook, 'search_results'):
            hook.search_results.clear()
        if hasattr(hook, 'vector_operations'):
            hook.vector_operations.clear()
        if hasattr(hook, 'llm_calls'):
            hook.llm_calls.clear()
    
    logger.info("🔄 All hooks reset")

# Context manager for hook usage
class HookManager:
    """Context manager for managing hooks"""
    
    def __init__(self):
        self.hooks = {}
    
    def __enter__(self):
        self.hooks = setup_logging_hooks()
        return self.hooks
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        cleanup_hooks(self.hooks)
        if exc_type:
            logger.error(f"❌ Hook manager exited with error: {exc_val}")
        return False

# Example usage functions
def example_hook_usage():
    """Example of how to use hooks in your application"""
    with HookManager() as hooks:
        # Your application logic here
        # Hooks will automatically log operations
        pass

def integrate_hooks_with_langchain(chain, hooks: Optional[Dict[str, BaseCallbackHandler]] = None):
    """Integrate hooks with a LangChain chain"""
    if hooks is None:
        hooks = setup_logging_hooks()
    
    # Add callbacks to chain
    callback_list = list(hooks.values())
    
    # Return chain with callbacks
    return chain, callback_list
