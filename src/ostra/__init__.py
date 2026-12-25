"""Private semantic search for your own texts.

This module is the whole public interface: create an Index on a database, then call embed and search. Every other
module of the package is internal and can change without notice.
"""

from ostra.document_index import Index
from ostra.documents.document import Document
from ostra.index.sqlite.sqlite_vector_store import SqliteVectorStore
from ostra.index.vector_store import VectorStore
from ostra.search.search_result import SearchResult

__all__ = ["Document", "Index", "SearchResult", "SqliteVectorStore", "VectorStore"]
