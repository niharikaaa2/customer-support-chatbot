"""Test if improvements generalize to new questions"""

from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os
from pathlib import Path

load_dotenv()

# NEW test cases (not in training)
NEW_TEST_CASES = [
    {
        "question": "Can I change my plan anytime?",
        "expected": "Yes, changes take effect immediately",
    },
    {
        "question": "Do you offer annual discounts?",
        "expected": "20% off when you pay annually",
    },
    {
        "question": "What payment methods do you accept?",
        "expected": "Credit card, PayPal, bank transfer",
    },
    {
        "question": "What should I do if data isn't syncing?",
        "expected": "Refresh page, check connection, try different browser",
    },
    {
        "question": "How long does OCR take?",  # This isn't in docs!
        "expected": "I don't have that information",
    },
]

class GeneralizationTester:
    """Test if improvements work on new questions"""
    
    def __init__(self, chunk_size=500, overlap=150, k=3):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.model = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=os.getenv("GROQ_API_KEY")
        )
        
        # Load with BEST config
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
        
        self.vectorstore = Chroma.from_documents(
            docs,
            self.embeddings,
            collection_name="test_generalization"
        )
        self.k = k
    
    def semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity"""
        emb1 = self.embeddings.embed_query(text1)
        emb2 = self.embeddings.embed_query(text2)
        
        dot_product = sum(a*b for a,b in zip(emb1, emb2))
        norm1 = sum(a*a for a in emb1)**0.5
        norm2 = sum(b*b for b in emb2)**0.5
        
        similarity = dot_product / (norm1 * norm2 + 1e-10)
        return max(0, min(1, (similarity + 1) / 2))
    
    def answer_question(self, question: str) -> str:
        """Answer using BEST config"""
        retrieved = self.vectorstore.similarity_search(question, k=self.k)
        context = "\n---\n".join([doc.page_content for doc in retrieved])
        
        template = """Answer based on this context:

{context}

Question: {question}

Answer:"""
        
        prompt = PromptTemplate(input_variables=["context", "question"], template=template)
        chain = prompt | self.model
        result = chain.invoke({"context": context, "question": question})
        
        return result.content.strip()
    
    def test(self):
        """Test on new questions"""
        print("\n" + "="*70)
        print("🧪 GENERALIZATION TEST (New Questions)")
        print("="*70)
        
        scores = []
        
        for i, test in enumerate(NEW_TEST_CASES, 1):
            print(f"\n{'='*70}")
            print(f"TEST {i}/{len(NEW_TEST_CASES)}")
            print(f"{'='*70}")
            
            question = test["question"]
            expected = test["expected"]
            
            answer = self.answer_question(question)
            similarity = self.semantic_similarity(answer, expected)
            
            status = "✅ PASS" if similarity >= 0.7 else "⚠️ WEAK" if similarity >= 0.5 else "❌ FAIL"
            
            print(f"\n❓ {question}")
            print(f"📌 Expected: {expected}")
            print(f"🤖 Got: {answer}")
            print(f"\n🎯 Similarity: {similarity:.2f} {status}")
            
            scores.append(similarity)
        
        avg_score = sum(scores) / len(scores)
        
        print(f"\n\n{'='*70}")
        print(f"📊 SUMMARY")
        print(f"{'='*70}")
        print(f"Average Accuracy: {avg_score:.3f} ({avg_score*100:.1f}%)")
        print(f"Passed: {sum(1 for s in scores if s >= 0.7)}/{len(scores)}")


if __name__ == "__main__":
    tester = GeneralizationTester(chunk_size=500, overlap=150, k=3)
    tester.test()
