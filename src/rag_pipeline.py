import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from google import genai
import chromadb
from src.config import GEMINI_API_KEY, CHROMA_DB_DIR, COLLECTION_NAME


class LocalRAGPipeline:
    def __init__(self):
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_DB_DIR)
        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME
        )

    def extract_text(self, file_path: str) -> str:
        _, ext = os.path.splitext(file_path.lower())

        if ext in [".txt", ".md"]:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

        elif ext == ".pdf":
            reader = PdfReader(file_path)
            texts = []

            for page in reader.pages:
                text = page.extract_text()
                if text:
                    texts.append(text)

            return "\n".join(texts)

        return ""

    def get_embedding(self, text: str) -> list:
        """Helper to call Gemini Embedding models."""
        response = self.client.models.embed_content(
            model="gemini-embedding-2",  # <-- Change this from text-embedding-004
            contents=text
        )
        return response.embeddings[0].values

    def build_knowledge_base(self, data_dir: str = "./data"):
        # Skip rebuilding if vector database already contains data
        if self.collection.count() > 0:
            print("Knowledge base already exists.")
            return

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        for file_name in os.listdir(data_dir):
            file_path = os.path.join(data_dir, file_name)

            if not os.path.isfile(file_path):
                continue

            raw_text = self.extract_text(file_path)

            if not raw_text.strip():
                continue

            chunks = splitter.split_text(raw_text)

            for idx, chunk in enumerate(chunks):
                if not chunk.strip():
                    continue

                embedding = self.get_embedding(chunk)

                if not embedding:
                    continue

                self.collection.add(
                    ids=[f"{file_name}_chunk_{idx}"],
                    embeddings=[embedding],
                    metadatas=[
                        {
                            "source": file_name,
                            "chunk_index": idx
                        }
                    ],
                    documents=[chunk]
                )

        print("Knowledge base created successfully.")

    def retrieve_context(self, query: str, top_k: int = 3) -> list:
        query_vector = self.get_embedding(query)

        if not query_vector:
            return []

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k
        )

        retrieved_items = []

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for i, document in enumerate(documents):
            item = {
                "text": document,
                "source": metadatas[i]["source"],
                "chunk_index": metadatas[i]["chunk_index"]
            }

            if i < len(distances):
                item["distance"] = round(distances[i], 3)

            retrieved_items.append(item)

        return retrieved_items