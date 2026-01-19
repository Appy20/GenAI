from typing import List
from interface.base_datastore import BaseDatastore, DataItem
import lancedb
from lancedb.table import Table
import pyarrow as pa
import google.generativeai as genai
from concurrent.futures import ThreadPoolExecutor
import tiktoken


class Datastore(BaseDatastore):

    DB_PATH = "data/sample-lancedb"
    DB_TABLE_NAME = "rag-table"
    MAX_TOKENS = 500  # Leave margin below 512 limit

    def __init__(self):
        self.vector_dimensions = 768
        genai.configure()  # Uses $GOOGLE_API_KEY environment variable
        self.vector_db = lancedb.connect(self.DB_PATH)
        self.table: Table = self._get_table()
        # Encoding for token counting (cl100k_base is used by Google's embedding models)
        try:
            self.encoding = tiktoken.get_encoding("cl100k_base")
        except Exception:
            # Fallback if encoding fails
            self.encoding = None

    def reset(self) -> Table:
        # Drop the table if it exists
        try:
            self.vector_db.drop_table(self.DB_TABLE_NAME)
        except Exception as e:
            print("Unable to drop table. Assuming it doesn't exist.")

        # Create the new table.
        schema = pa.schema(
            [
                pa.field("vector", pa.list_(pa.float32(), self.vector_dimensions)),
                pa.field("content", pa.utf8()),
                pa.field("source", pa.utf8()),
            ]
        )

        self.vector_db.create_table(self.DB_TABLE_NAME, schema=schema)
        self.table = self.vector_db.open_table(self.DB_TABLE_NAME)
        print(f"✅ Table Reset/Created: {self.DB_TABLE_NAME} in {self.DB_PATH}")
        return self.table

    def get_vector(self, content: str) -> List[float]:
        result = genai.embed_content(
            model="models/embedding-001",
            content=content,
        )
        return result["embedding"]

    def _chunk_text_by_tokens(self, content: str) -> List[str]:
        """Split content into chunks that fit within MAX_TOKENS limit."""
        if self.encoding is None:
            # If encoding unavailable, use simple char-based chunking
            char_limit = len(content) // 2  # Rough estimate
            return [content[i:i+char_limit] for i in range(0, len(content), char_limit)] if len(content) > char_limit else [content]
        
        tokens = self.encoding.encode(content)
        if len(tokens) <= self.MAX_TOKENS:
            return [content]
        
        # Split into chunks respecting token limit
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        # Split content into words/sentences for better chunking
        words = content.split()
        
        for word in words:
            word_tokens = len(self.encoding.encode(word))
            if current_tokens + word_tokens > self.MAX_TOKENS and current_chunk:
                # Start new chunk
                chunks.append(" ".join(current_chunk))
                current_chunk = [word]
                current_tokens = word_tokens
            else:
                current_chunk.append(word)
                current_tokens += word_tokens
        
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return chunks

    def add_items(self, items: List[DataItem]) -> None:

        # Convert items to entries in parallel (since it's network bound).
        # Note: Each item may be split into multiple chunks if too long.
        with ThreadPoolExecutor(max_workers=8) as executor:
            all_entries = []
            for item in items:
                # Split long items into chunks before embedding
                chunks = self._chunk_text_by_tokens(item.content)
                entries_for_item = []
                for i, chunk in enumerate(chunks):
                    entry = {
                        "vector": self.get_vector(chunk),
                        "content": chunk,
                        "source": item.source if len(chunks) == 1 else f"{item.source}:chunk_{i}",
                    }
                    entries_for_item.append(entry)
                all_entries.extend(entries_for_item)

        self.table.merge_insert(
            "source"
        ).when_matched_update_all().when_not_matched_insert_all().execute(all_entries)

    def search(self, query: str, top_k: int = 5) -> List[str]:
        vector = self.get_vector(query)
        results = (
            self.table.search(vector)
            .select(["content", "source"])
            .limit(top_k)
            .to_list()
        )

        result_content = [result.get("content") for result in results]
        return result_content

    def _get_table(self) -> Table:
        try:
            return self.vector_db.open_table(self.DB_TABLE_NAME)
        except Exception as e:
            print(f"Error opening table. Try resetting the datastore: {e}")
            return self.reset()

    def _convert_item_to_entry(self, item: DataItem) -> dict:
        """Convert a DataItem to match table schema."""
        vector = self.get_vector(item.content)
        return {
            "vector": vector,
            "content": item.content,
            "source": item.source,
        }
