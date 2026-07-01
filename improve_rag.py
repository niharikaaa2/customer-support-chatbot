"""Experiment with different RAG strategies to improve accuracy"""

from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os
import json
from pathlib import Path
from typing import List, Tuple

load_dotenv()

TEST_CASES = [
    {
        "question": "How do I sign up?",
        "expected": "Go to app.example.com and click Sign Up",
    },
    {
        "question": "What's your return policy?",
        "expected": "30 day money-back guarantee",
    },
    {
        "question": "How do I fix API key issues?",
        "expected": "Verify you copied the key and check if it has expired",
    },
    {
        "question": "What API limits are on the Pro plan?",
        "expected": "100,000 API calls per month",
    },
]

class RAGImprover:
    """Test different RAG configurations"""
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.model = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=os.getenv("GROQ_API_KEY")
        )
    
    def semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity"""
        emb1 = self.embeddings.embed_query(text1)
        emb2 = self.embeddings.embed_query(text2)
        
        dot_product = sum(a*b for a,b in zip(emb1, emb2))
        norm1 = sum(a*a for a in emb1)**0.5
        norm2 = sum(b*b for b in emb2)**0.5
        
        similarity = dot_product / (norm1 * norm2 + 1e-10)
        return max(0, min(1, (similarity + 1) / 2))
    
    def load_docs_with_chunk_size(self, chunk_size: int, overlap: int) -> Chroma:
        """Load documents with specific chunk size"""
        documents = []
        doc_dir = Path("data/documents")
        
        for file in doc_dir.glob("*.txt"):
            with open(file) as f:
                documents.append(f.read())
        
        text_splitter = CharacterTextSplitter(
            chunk_size=chunk_size, 
            chunk_overlap=overlap
        )
        docs = text_splitter.create_documents(documents)
        
        return Chroma.from_documents(
            docs, 
            self.embeddings, 
            collection_name=f"chunks_{chunk_size}"
        )
    
    def answer_with_config(
        self, 
        question: str, 
        vectorstore: Chroma,
        k: int = 3,
        prompt_style: str = "simple"
    ) -> str:
        """Generate answer with specific configuration"""
        
        retrieved = vectorstore.similarity_search(question, k=k)
        context = "\n---\n".join([doc.page_content for doc in retrieved])
        
        if prompt_style == "simple":
            template = """Answer based on this context:

{context}

Question: {question}

Answer:"""
        
        elif prompt_style == "detailed":
            template = """You are a helpful customer support assistant. 
Answer the customer's question using ONLY the provided documentation.
Be precise and concise. If unsure, say you don't have that information.

Documentation:
{context}

Customer Question: {question}

Helpful Answer:"""
        
        elif prompt_style == "chain_of_thought":
            template = """You are a customer support expert.
Step 1: Read the question carefully
Step 2: Find relevant information in the context
Step 3: Provide a clear, accurate answer

Documentation:
{context}

Customer Question: {question}

Let me think step by step:
1. The question is asking about: ___
2. The relevant information is: ___
3. My answer is:"""
        
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=template
        )
        
        chain = prompt | self.model
        result = chain.invoke({"context": context, "question": question})
        
        return result.content.strip()
    
    def test_configuration(
        self,
        chunk_size: int,
        chunk_overlap: int,
        k: int,
        prompt_style: str
    ) -> Tuple[float, dict]:
        """Test a specific RAG configuration"""
        
        print(f"\n📊 Testing: chunk_size={chunk_size}, k={k}, prompt={prompt_style}")
        
        # Load vectorstore
        vectorstore = self.load_docs_with_chunk_size(chunk_size, chunk_overlap)
        
        # Evaluate
        scores = []
        results = []
        
        for test in TEST_CASES:
            answer = self.answer_with_config(
                test["question"],
                vectorstore,
                k=k,
                prompt_style=prompt_style
            )
            
            similarity = self.semantic_similarity(answer, test["expected"])
            scores.append(similarity)
            
            results.append({
                "question": test["question"],
                "answer": answer,
                "similarity": similarity
            })
        
        avg_score = sum(scores) / len(scores)
        
        print(f"   ✅ Average Accuracy: {avg_score:.3f} ({avg_score*100:.1f}%)")
        
        return avg_score, results
    
    def run_experiments(self):
        """Run all experiments"""
        print("\n" + "="*70)
        print("🧪 RAG IMPROVEMENT EXPERIMENTS")
        print("="*70)
        
        # Test different configurations
        configs = [
            # (chunk_size, overlap, k, prompt_style)
            (300, 100, 3, "simple"),      # Baseline
            (200, 50, 3, "simple"),       # Smaller chunks
            (500, 150, 3, "simple"),      # Larger chunks
            (300, 100, 5, "simple"),      # More documents
            (300, 100, 3, "detailed"),    # Better prompt
            (300, 100, 3, "chain_of_thought"),  # Even better prompt
            (200, 50, 5, "detailed"),     # Combined: smaller chunks + more docs + better prompt
        ]
        
        best_score = 0
        best_config = None
        all_results = []
        
        for chunk_size, overlap, k, prompt_style in configs:
            score, results = self.test_configuration(
                chunk_size, 
                overlap, 
                k, 
                prompt_style
            )
            
            all_results.append({
                "config": {
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "k": k,
                    "prompt_style": prompt_style
                },
                "accuracy": score,
                "results": results
            })
            
            if score > best_score:
                best_score = score
                best_config = {
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "k": k,
                    "prompt_style": prompt_style
                }
        
        # Summary
        print(f"\n\n{'='*70}")
        print(f"🏆 BEST CONFIGURATION")
        print(f"{'='*70}")
        print(f"Accuracy: {best_score:.3f} ({best_score*100:.1f}%)")
        print(f"Config: {best_config}")
        
        # Leaderboard
        print(f"\n\n{'='*70}")
        print(f"📊 LEADERBOARD (Top 5)")
        print(f"{'='*70}")
        
        sorted_results = sorted(all_results, key=lambda x: x["accuracy"], reverse=True)
        for i, result in enumerate(sorted_results[:5], 1):
            config = result["config"]
            accuracy = result["accuracy"]
            print(f"{i}. {accuracy*100:.1f}% - chunks={config['chunk_size']}, k={config['k']}, prompt={config['prompt_style']}")
        
        # Save detailed results
        with open("improvement_experiments.json", "w") as f:
            json.dump(all_results, f, indent=2)
        
        print(f"\nDetailed results saved to improvement_experiments.json")
        
        return best_config, best_score


if __name__ == "__main__":
    improver = RAGImprover()
    best_config, best_score = improver.run_experiments()
EOFcat > improve_rag.py << 'EOF'
"""Experiment with different RAG strategies to improve accuracy"""

from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os
import json
from pathlib import Path
from typing import List, Tuple

load_dotenv()

TEST_CASES = [
    {
        "question": "How do I sign up?",
        "expected": "Go to app.example.com and click Sign Up",
    },
    {
        "question": "What's your return policy?",
        "expected": "30 day money-back guarantee",
    },
    {
        "question": "How do I fix API key issues?",
        "expected": "Verify you copied the key and check if it has expired",
    },
    {
        "question": "What API limits are on the Pro plan?",
        "expected": "100,000 API calls per month",
    },
]

class RAGImprover:
    """Test different RAG configurations"""
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.model = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=os.getenv("GROQ_API_KEY")
        )
    
    def semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity"""
        emb1 = self.embeddings.embed_query(text1)
        emb2 = self.embeddings.embed_query(text2)
        
        dot_product = sum(a*b for a,b in zip(emb1, emb2))
        norm1 = sum(a*a for a in emb1)**0.5
        norm2 = sum(b*b for b in emb2)**0.5
        
        similarity = dot_product / (norm1 * norm2 + 1e-10)
        return max(0, min(1, (similarity + 1) / 2))
    
    def load_docs_with_chunk_size(self, chunk_size: int, overlap: int) -> Chroma:
        """Load documents with specific chunk size"""
        documents = []
        doc_dir = Path("data/documents")
        
        for file in doc_dir.glob("*.txt"):
            with open(file) as f:
                documents.append(f.read())
        
        text_splitter = CharacterTextSplitter(
            chunk_size=chunk_size, 
            chunk_overlap=overlap
        )
        docs = text_splitter.create_documents(documents)
        
        return Chroma.from_documents(
            docs, 
            self.embeddings, 
            collection_name=f"chunks_{chunk_size}"
        )
    
    def answer_with_config(
        self, 
        question: str, 
        vectorstore: Chroma,
        k: int = 3,
        prompt_style: str = "simple"
    ) -> str:
        """Generate answer with specific configuration"""
        
        retrieved = vectorstore.similarity_search(question, k=k)
        context = "\n---\n".join([doc.page_content for doc in retrieved])
        
        if prompt_style == "simple":
            template = """Answer based on this context:

{context}

Question: {question}

Answer:"""
        
        elif prompt_style == "detailed":
            template = """You are a helpful customer support assistant. 
Answer the customer's question using ONLY the provided documentation.
Be precise and concise. If unsure, say you don't have that information.

Documentation:
{context}

Customer Question: {question}

Helpful Answer:"""
        
        elif prompt_style == "chain_of_thought":
            template = """You are a customer support expert.
Step 1: Read the question carefully
Step 2: Find relevant information in the context
Step 3: Provide a clear, accurate answer

Documentation:
{context}

Customer Question: {question}

Let me think step by step:
1. The question is asking about: ___
2. The relevant information is: ___
3. My answer is:"""
        
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=template
        )
        
        chain = prompt | self.model
        result = chain.invoke({"context": context, "question": question})
        
        return result.content.strip()
    
    def test_configuration(
        self,
        chunk_size: int,
        chunk_overlap: int,
        k: int,
        prompt_style: str
    ) -> Tuple[float, dict]:
        """Test a specific RAG configuration"""
        
        print(f"\n📊 Testing: chunk_size={chunk_size}, k={k}, prompt={prompt_style}")
        
        # Load vectorstore
        vectorstore = self.load_docs_with_chunk_size(chunk_size, chunk_overlap)
        
        # Evaluate
        scores = []
        results = []
        
        for test in TEST_CASES:
            answer = self.answer_with_config(
                test["question"],
                vectorstore,
                k=k,
                prompt_style=prompt_style
            )
            
            similarity = self.semantic_similarity(answer, test["expected"])
            scores.append(similarity)
            
            results.append({
                "question": test["question"],
                "answer": answer,
                "similarity": similarity
            })
        
        avg_score = sum(scores) / len(scores)
        
        print(f"   ✅ Average Accuracy: {avg_score:.3f} ({avg_score*100:.1f}%)")
        
        return avg_score, results
    
    def run_experiments(self):
        """Run all experiments"""
        print("\n" + "="*70)
        print("🧪 RAG IMPROVEMENT EXPERIMENTS")
        print("="*70)
        
        # Test different configurations
        configs = [
            # (chunk_size, overlap, k, prompt_style)
            (300, 100, 3, "simple"),      # Baseline
            (200, 50, 3, "simple"),       # Smaller chunks
            (500, 150, 3, "simple"),      # Larger chunks
            (300, 100, 5, "simple"),      # More documents
            (300, 100, 3, "detailed"),    # Better prompt
            (300, 100, 3, "chain_of_thought"),  # Even better prompt
            (200, 50, 5, "detailed"),     # Combined: smaller chunks + more docs + better prompt
        ]
        
        best_score = 0
        best_config = None
        all_results = []
        
        for chunk_size, overlap, k, prompt_style in configs:
            score, results = self.test_configuration(
                chunk_size, 
                overlap, 
                k, 
                prompt_style
            )
            
            all_results.append({
                "config": {
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "k": k,
                    "prompt_style": prompt_style
                },
                "accuracy": score,
                "results": results
            })
            
            if score > best_score:
                best_score = score
                best_config = {
                    "chunk_size": chunk_size,
                    "overlap": overlap,
                    "k": k,
                    "prompt_style": prompt_style
                }
        
        # Summary
        print(f"\n\n{'='*70}")
        print(f"🏆 BEST CONFIGURATION")
        print(f"{'='*70}")
        print(f"Accuracy: {best_score:.3f} ({best_score*100:.1f}%)")
        print(f"Config: {best_config}")
        
        # Leaderboard
        print(f"\n\n{'='*70}")
        print(f"📊 LEADERBOARD (Top 5)")
        print(f"{'='*70}")
        
        sorted_results = sorted(all_results, key=lambda x: x["accuracy"], reverse=True)
        for i, result in enumerate(sorted_results[:5], 1):
            config = result["config"]
            accuracy = result["accuracy"]
            print(f"{i}. {accuracy*100:.1f}% - chunks={config['chunk_size']}, k={config['k']}, prompt={config['prompt_style']}")
        
        # Save detailed results
        with open("improvement_experiments.json", "w") as f:
            json.dump(all_results, f, indent=2)
        
        print(f"\nDetailed results saved to improvement_experiments.json")
        
        return best_config, best_score


if __name__ == "__main__":
    improver = RAGImprover()
    best_config, best_score = improver.run_experiments()
