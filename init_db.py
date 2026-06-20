# init_db.py
import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from retrieval.knowledge_engine import KnowledgeEngine

if __name__ == "__main__":
    print("🤖 SIFLORA Engine: Menginisialisasi Database Pengetahuan Flora...")
    db = KnowledgeEngine()
    print("✅ Berhasil! Database 'flora.sqlite' telah siap di folder knowledge_base/.")