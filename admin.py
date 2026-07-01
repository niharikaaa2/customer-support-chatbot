"""Admin Interface - Upload and manage documents"""

from pathlib import Path
import json
from config import DOCUMENTS_DIR, FEEDBACK_FILE

class AdminPanel:
    """Manage documents and view feedback"""
    
    def __init__(self):
        Path(DOCUMENTS_DIR).mkdir(parents=True, exist_ok=True)
    
    def upload_document(self, filename: str, content: str):
        """Upload a new support document"""
        file_path = Path(DOCUMENTS_DIR) / filename
        
        if not filename.endswith('.txt'):
            print("❌ Only .txt files allowed")
            return False
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"✅ Document uploaded: {filename}")
            return True
        except Exception as e:
            print(f"❌ Error: {e}")
            return False
    
    def list_documents(self):
        """List all uploaded documents"""
        doc_dir = Path(DOCUMENTS_DIR)
        files = list(doc_dir.glob("*.txt"))
        
        print("\n📄 Uploaded Documents:")
        for i, file in enumerate(files, 1):
            size = file.stat().st_size
            print(f"   {i}. {file.name} ({size} bytes)")
        
        if not files:
            print("   No documents found")
        print()
    
    def delete_document(self, filename: str):
        """Delete a document"""
        file_path = Path(DOCUMENTS_DIR) / filename
        
        if file_path.exists():
            file_path.unlink()
            print(f"✅ Deleted: {filename}")
        else:
            print(f"❌ File not found: {filename}")
    
    def view_feedback(self):
        """View customer feedback"""
        if not Path(FEEDBACK_FILE).exists():
            print("No feedback yet")
            return
        
        with open(FEEDBACK_FILE, 'r') as f:
            data = json.load(f)
        
        print("\n📊 Customer Feedback:")
        print(f"   Helpful: {data['helpful']}")
        print(f"   Not Helpful: {data['not_helpful']}")
        total = data['helpful'] + data['not_helpful']
        if total > 0:
            rate = round(data['helpful'] / total * 100, 1)
            print(f"   Satisfaction: {rate}%")
        print()


def main():
    """Admin panel main menu"""
    admin = AdminPanel()
    
    print("\n" + "="*50)
    print("👨‍💼 Admin Panel - Document Management")
    print("="*50 + "\n")
    
    while True:
        print("Commands:")
        print("1. List documents")
        print("2. Delete document")
        print("3. View feedback")
        print("4. Exit\n")
        
        choice = input("Enter choice (1-4): ").strip()
        
        if choice == "1":
            admin.list_documents()
        elif choice == "2":
            admin.list_documents()
            filename = input("Enter filename to delete: ").strip()
            admin.delete_document(filename)
        elif choice == "3":
            admin.view_feedback()
        elif choice == "4":
            print("Goodbye!\n")
            break
        else:
            print("Invalid choice\n")


if __name__ == "__main__":
    main()
