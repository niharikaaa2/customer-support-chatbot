"""Diagnose RAG accuracy problems"""

from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os
import json

load_dotenv()

# Test dataset: question + expected answer + document
TEST_CASES = [
    {
        "question": "How do I sign up?",
        "expected_answer": "Go to app.example.com, click Sign Up, enter email and password, verify email",
        "document_idx": 0  # Should be found in getting_started.txt
    },
    {
        "question": "What's your return policy?",
        "expected_answer": "30 days",
        "document_idx": 1  # Should reference billing doc, but might not have return policy!
    },
    {
        "question": "How do I fix API key issues?",
        "expected_answer": "Verify you copied the full key, check if expired, generate new key, use correct endpoint",
        "document_idx": 2  # In troubleshooting
    },
    {
        "question": "What API limits are on the Pro plan?",
        "expected_answer": "100,000 API calls per month",
        "document_idx": 1
    },
]

class RAGDiagnoser:
    """Diagnose where RAG fails"""
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.model = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=os.getenv("GROQ_API_KEY")
        )
        self.vectorstore = self._load_docs()
    
    def _load_docs(self):
        """Load documents"""
        documents = []
        for file in ["data/documents/getting_started.txt", "data/documents/billing.txt", "data/documents/troubleshooting.txt"]:
            with open(file) as f:
                documents.append(f.read())
        
        text_splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=100)
        docs = text_splitter.create_documents(documents)
        
        return Chroma.from_documents(docs, self.embeddings, collection_name="diagnose")
    
    def diagnose_retrieval(self, question, k=3):
        """Diagnose what gets retrieved"""
        retrieved = self.vectorstore.similarity_search(question, k=k)
        
        print(f"\n❓ Question: {question}")
        print(f"\n📚 Retrieved Documents (top {k}):")
        
        for i, doc in enumerate(retrieved, 1):
            # Get similarity score (rough estimate)
            embedding = self.embeddings.embed_query(question)
            doc_embedding = self.embeddings.embed_query(doc.page_content)
            
            # Simple cosine similarity
            similarity = sum(a*b for a,b in zip(embedding, doc_embedding)) / (
                (sum(a*a for a in embedding)**0.5) * (sum(b*b for b in doc_embedding)**0.5) + 1e-10
            )
            
            print(f"\n{i}. [Similarity: {similarity:.2f}]")
            print(f"   {doc.page_content[:150]}...")
        
        return retrieved
    
    def diagnose_generation(self, question, retrieved_docs):
        """Diagnose what answer gets generated"""
        context = "\n---\n".join([doc.page_content for doc in retrieved_docs])
        
        template = """Answer based ONLY on this context:

{context}

Question: {question}

Answer:"""
        
        prompt = PromptTemplate(input_variables=["context", "question"], template=template)
        chain = prompt | self.model
        
        result = chain.invoke({"context": context, "question": question})
        
        print(f"\n🤖 Generated Answer:")
        print(f"   {result.content}")
        
        return result.content
    
    def run_diagnostics(self):
        """Run full diagnosis on test cases"""
        print("\n" + "="*70)
        print("🔍 RAG DIAGNOSTIC REPORT")
        print("="*70)
        
        results = []
        
        for i, test in enumerate(TEST_CASES, 1):
            print(f"\n\n{'='*70}")
            print(f"TEST CASE {i}/{len(TEST_CASES)}")
            print(f"{'='*70}")
            
            # Retrieval diagnosis
            retrieved = self.diagnose_retrieval(test["question"], k=3)
            
            # Generation diagnosis
            answer = self.diagnose_generation(test["question"], retrieved)
            
            # Evaluation
            expected = test["expected_answer"]
            match = expected.lower() in answer.lower()
            
            print(f"\n✓ Expected: {expected}")
            print(f"✓ Got: {answer[:100]}...")
            print(f"\n{'✅ PASS' if match else '❌ FAIL'}")
            
            results.append({
                "question": test["question"],
                "expected": expected,
                "answer": answer,
                "pass": match
            })
        
        # Summary
        passed = sum(1 for r in results if r["pass"])
        accuracy = (passed / len(results)) * 100
        
        print(f"\n\n{'='*70}")
        print(f"📊 SUMMARY")
        print(f"{'='*70}")
        print(f"Passed: {passed}/{len(results)} ({accuracy:.1f}%)")
        print(f"Failed: {len(results) - passed}/{len(results)}")
        
        # Save results
        with open("diagnostic_results.json", "w") as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to diagnostic_results.json")
        
        return accuracy


if __name__ == "__main__":
    diagnoser = RAGDiagnoser()
    accuracy = diagnoser.run_diagnostics()
