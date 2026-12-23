"""Authorization-aware retrieval for RAG pipelines.

Wrap a vector store so every search is filtered by an ADS reverse query (CAQ):

    from axiomatics_ai.rag import authorized_vectorstore

    vector_store = authorized_vectorstore(vector_store, config)

The filter is pushed down into the store at query time, translated to the store's own
dialect via LangChain's query translators. Works unchanged inside deepagents and
``create_agent`` retrieval tools and with ``as_retriever()``.

Pipeline: CAQ BET ──caq_to_ir──▶ neutral IR ──ir_to_vectorstore_filter──▶ native filter.
For stores queried without LangChain, ``native_filters`` renders the IR as SQL, a Bedrock
Knowledge Bases filter, or an Azure AI Search OData filter.
"""
from axiomatics_ai._extras import requires_extra

with requires_extra("rag", "axiomatics_ai.rag"):
    from axiomatics_ai.rag.caq_to_ir import FilterResult, caq_to_ir, expand_in
    from axiomatics_ai.rag.filtering import FilterOutcome, compute_filter
    from axiomatics_ai.rag.ir_to_vectorstore_filter import (
        UnsupportedVectorStoreError,
        ir_to_filter_kwargs,
    )
    from axiomatics_ai.rag.native_filters import ir_to_azure_search, ir_to_bedrock_kb, ir_to_sql
    from axiomatics_ai.rag.wrap import authz_context, authorized_vectorstore

__all__ = [
    "FilterOutcome",
    "FilterResult",
    "UnsupportedVectorStoreError",
    "authorized_vectorstore",
    "authz_context",
    "caq_to_ir",
    "compute_filter",
    "expand_in",
    "ir_to_azure_search",
    "ir_to_bedrock_kb",
    "ir_to_filter_kwargs",
    "ir_to_sql",
]
