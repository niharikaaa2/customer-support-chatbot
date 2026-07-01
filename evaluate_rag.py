"""Better RAG evaluation using semantic similarity"""

from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os
import json
from pathlib import Path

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

class RAGEvaluator:
    """Evaluate RAG using semantic similarity instead of string matching"""
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.model = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=os.getenv("GROQ_API_KEY")
        )
        self.vectorstore = self._load_docs()
    
    def _load_docs(self):
        """Load ALL documents including returns"""
        documents = []
        doc_dir = Path("data/documents")
        
        for file in doc_dir.glob("*.txt"):
            with open(file) as f:
                documents.append(f.read())
        
        print(f"✅ Loaded {len(documents)} documents\n")
        
        text_splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=100)
        docs = text_splitter.create_documents(documents)
        
        return Chroma.from_documents(docs, self.embeddings, collection_name="evaluate")
    
    def semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between two texts (0-1)"""
        emb1 = self.embeddings.embed_query(text1)
        emb2 = self.embeddings.embed_query(text2)
        
        # Cosine similarity
        dot_product = sum(a*b for a,b in zip(emb1, emb2))
        norm1 = sum(a*a for a in emb1)**0.5
        norm2 = sum(b*b for b in emb2)**0.5
        
        similarity = dot_product / (norm1 * norm2 + 1e-10)
        return max(0, min(1, (similarity + 1) / 2))  # Normalize to 0-1
    
    def answer_question(self, question: str) -> str:
        """Generate answer using RAG"""
        retrieved = self.vectorstore.similarity_search(question, k=3)
        context = "\n---\n".join([doc.page_content for doc in retrieved])
        
        template = """Answer based ONLY on this context. Be concise.

{context}

Question: {question}

Answer:"""
        
        prompt = PromptTemplate(input_variables=["context", "question"], template=template)
        chain = prompt | self.model
        
        result = chain.invoke({"context": context, "question": question})
        return result.content.strip()
    
    def evaluate(self):
        """Evaluate RAG system using semantic similarity"""
        print("\n" + "="*70)
        print("🔍 RAG EVALUATION (Semantic Similarity)")
        print("="*70)
        
        results = []
        scores = []
        
        for i, test in enumerate(TEST_CASES, 1):
            print(f"\n{'='*70}")
            print(f"TEST {i}/{len(TEST_CASES)}")
            print(f"{'='*70}")
            
            question = test["question"]
            expected = test["expected"]
            
            # Generate answer
            answer = self.answer_question(question)
            
            # Calculate semantic similarity
            similarity = self.semantic_similarity(answer, expected)
            
            # Evaluation
            status = "✅ PASS" if similarity >= 0.7 else "⚠️ WEAK" if similarity >= 0.5 else "❌ FAIL"
            
            print(f"\n❓ Question: {question}")
            print(f"📌 Expected: {expected}")
            print(f"🤖 Answer: {answer}")
            print(f"\n🎯 Semantic Similarity: {similarity:.2f} {status}")
            
            results.append({
                "question": question,
                "expected": expected,
                "answer": answer,
                "similarity": similarity,
                "pass": similarity >= 0.7
            })
            
            scores.append(similarity)
        
        # Summary
        passed = sum(1 for r in results if r["pass"])
        avg_similarity = sum(scores) / len(scores)
        
        print(f"\n\n{'='*70}")
        print(f"📊 SUMMARY")
        print(f"{'='*70}")
        print(f"Passed: {passed}/{len(results)}")
        print(f"Average Similarity: {avg_similarity:.2f}")
        print(f"Accuracy: {(avg_similarity * 100):.1f}%")
        
        # Save results
        with open("evaluation_results.json", "w") as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to evaluation_results.json")
        
        return avg_similarity


if __name__ == "__main__":
    evaluator = RAGEvaluator()
    score = evaluator.evaluate()
