"""Customer Support Chatbot - Core Logic"""

import json
import logging
from datetime import datetime
from pathlib import Path

from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os

from config import *

load_dotenv()

# Setup logging
logging.basicConfig(
    filename=f"{LOGS_DIR}/queries.log",
    level=logging.INFO,
    format='%(asctime)s - %(message)s'
)

class SupportChatbot:
    """Production-grade customer support chatbot with RAG"""
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.model = ChatGroq(
            model=LLM_MODEL,
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=LLM_TEMPERATURE
        )
        self.vectorstore = None
        self.feedback_data = self._load_feedback()
        
    def _load_feedback(self) -> dict:
        """Load previous feedback"""
        if Path(FEEDBACK_FILE).exists():
            with open(FEEDBACK_FILE, 'r') as f:
                return json.load(f)
        return {"helpful": 0, "not_helpful": 0, "queries": []}
    
    def _save_feedback(self):
        """Save feedback to file"""
        Path(FEEDBACK_FILE).parent.mkdir(exist_ok=True)
        with open(FEEDBACK_FILE, 'w') as f:
            json.dump(self.feedback_data, f, indent=2)
    
    def load_documents(self) -> int:
        """Load all documents from directory"""
        documents = []
        doc_count = 0
        
        doc_dir = Path(DOCUMENTS_DIR)
        if not doc_dir.exists():
            print(f"❌ Directory {DOCUMENTS_DIR} not found!")
            return 0
        
        for file_path in doc_dir.glob("*.txt"):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    documents.append(content)
                    doc_count += 1
                    print(f"✅ Loaded: {file_path.name}")
            except Exception as e:
                print(f"❌ Error loading {file_path}: {e}")
        
        if not documents:
            print("❌ No documents found!")
            return 0
        
        # Create vector database
        print("\n🔄 Creating vector database...")
        text_splitter = CharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )
        docs = text_splitter.create_documents(documents)
        
        self.vectorstore = Chroma.from_documents(
            docs,
            self.embeddings,
            collection_name="support_docs"
        )
        
        print(f"✅ Created {len(docs)} chunks from {doc_count} documents\n")
        return doc_count
    
    def answer_question(self, question: str) -> dict:
        """
        Answer a customer question using RAG
        
        Returns:
            dict with answer, sources, confidence
        """
        if not self.vectorstore:
            return {"error": "No documents loaded"}
        
        # Retrieve relevant documents
        retrieved_docs = self.vectorstore.similarity_search(question, k=RETRIEVAL_K)
        
        if not retrieved_docs:
            return {"error": "No relevant documents found"}
        
        # Build context
        context = "\n---\n".join([doc.page_content for doc in retrieved_docs])
        
        # Generate answer
        template = """{system_prompt}

Documentation:
{context}

Customer Question: {question}

Answer:"""
        
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=template,
            partial_variables={"system_prompt": SYSTEM_PROMPT}
        )
        
        chain = prompt | self.model
        result = chain.invoke({
            "context": context,
            "question": question
        })
        
        # Log query
        logging.info(f"Q: {question[:50]}...")
        
        return {
            "question": question,
            "answer": result.content,
            "sources": len(retrieved_docs),
            "timestamp": datetime.now().isoformat()
        }
    
    def record_feedback(self, query_id: str, helpful: bool):
        """Record if answer was helpful"""
        if helpful:
            self.feedback_data["helpful"] += 1
        else:
            self.feedback_data["not_helpful"] += 1
        
        self.feedback_data["queries"].append({
            "id": query_id,
            "helpful": helpful,
            "timestamp": datetime.now().isoformat()
        })
        
        self._save_feedback()
    
    def get_stats(self) -> dict:
        """Get chatbot statistics"""
        total = self.feedback_data["helpful"] + self.feedback_data["not_helpful"]
        
        return {
            "total_queries": total,
            "helpful": self.feedback_data["helpful"],
            "not_helpful": self.feedback_data["not_helpful"],
            "satisfaction_rate": (
                round(self.feedback_data["helpful"] / total * 100, 1) 
                if total > 0 else 0
            )
        }
    
    def interactive_session(self):
        """Start interactive customer support session"""
        print("\n" + "="*70)
        print("🤖 Customer Support Chatbot")
        print("="*70)
        print("Welcome! Ask any question about our service.")
        print("Commands: 'stats' for statistics, 'quit' to exit\n")
        
        query_count = 0
        
        while True:
            question = input("Customer: ").strip()
            
            if question.lower() == "quit":
                stats = self.get_stats()
                print(f"\n📊 Session Stats:")
                print(f"   Questions answered: {query_count}")
                print(f"   Overall satisfaction: {stats['satisfaction_rate']}%")
                print("\n👋 Thank you for using our support!\n")
                break
            
            if question.lower() == "stats":
                stats = self.get_stats()
                print(f"\n📊 Statistics:")
                print(f"   Total queries: {stats['total_queries']}")
                print(f"   Helpful responses: {stats['helpful']}")
                print(f"   Satisfaction rate: {stats['satisfaction_rate']}%\n")
                continue
            
            if not question:
                continue
            
            print("\n🔍 Searching documentation...\n")
            response = self.answer_question(question)
            
            if "error" in response:
                print(f"❌ {response['error']}\n")
                continue
            
            print(f"Support Bot: {response['answer']}\n")
            print(f"📌 (From {response['sources']} documentation sources)\n")
            
            # Ask for feedback
            feedback = input("Was this helpful? (yes/no/skip): ").strip().lower()
            if feedback == "yes":
                self.record_feedback(query_count, True)
                print("✅ Thank you for the feedback!\n")
            elif feedback == "no":
                self.record_feedback(query_count, False)
                print("We'll improve this. Thank you for the feedback!\n")
            
            query_count += 1


def main():
    """Main entry point"""
    chatbot = SupportChatbot()
    
    # Load documents
    docs_loaded = chatbot.load_documents()
    
    if docs_loaded == 0:
        print("Cannot start without documents.")
        return
    
    # Start interactive session
    chatbot.interactive_session()


if __name__ == "__main__":
    main()
