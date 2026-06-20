# retrieval/knowledge_engine.py
import sqlite3
import os

class KnowledgeEngine:
    def __init__(self, db_path="knowledge_base/flora.sqlite"):
        self.db_path = db_path
        if not os.path.exists(db_path):
            os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_database()

    def _init_database(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS plants (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                class_name TEXT UNIQUE,
                local_name TEXT,
                latin_name TEXT,
                family TEXT,
                habitat TEXT,
                compounds TEXT,
                benefits TEXT,
                iucn_status TEXT
            )
        ''')
        
        # Daftar 15 Kelas Orisinal SIFLORA Terstruktur Rapi & Bebas Error Bersama Serai
        mock_data = [
            ('Cymbopogon Nardus (Serai)', 'Serai Wangi', 'Cymbopogon nardus', 'Poaceae', 'Tropis, Lahan Terbuka', 'Geraniol, Sitronelas', 'Minyak Atsiri, Anti-nyamuk Alami, Relaksasi', 'Least Concern'),
            ('Daun Kemangi', 'Kemangi', 'Ocimum basilicum', 'Lamiaceae', 'Tropis, Dataran Rendah', 'Eugenol, Sitral', 'Antimikroba, Penyegar Napas, Anti-inflamasi', 'Least Concern'),
            ('Daun Kunyit', 'Kunyit', 'Curcuma longa', 'Zingiberaceae', 'Tropis, Dataran Rendah', 'Kurkumin, Desmetoksikurkumin', 'Antiinflamasi, Pewarna Alami, Jamu Tradisional', 'Least Concern'),
            ('Daun Sirsak', 'Sirsak', 'Annona muricata', 'Annonaceae', 'Hutan Hujan Tropis', 'Acetogenins, Annocatacin', 'Imunomodulator, Pencegahan Sel Kanker', 'Least Concern'),
            ('Daun Pepaya', 'Pepaya', 'Carica papaya', 'Caricaceae', 'Tropis, Lahan Terbuka', 'Enzim Papain, Kimopapain', 'Melancarkan Pencernaan, Anti-malaria alami', 'Least Concern'),
            ('Daun Sirih', 'Sirih', 'Piper betle', 'Piperaceae', 'Area Lembab, Memanjat Pohon', 'Kavicol, Eugenol', 'Antiseptik Alami, Menjaga Kesehatan Mulut', 'Least Concern'),
            ('Teh Hijau', 'Teh', 'Camellia sinensis', 'Theaceae', 'Dataran Tinggi, Subtropis', 'Katekin, EGCG, Polifenol', 'Antioksidan Tinggi, Membantu Pembakaran Lemak', 'Least Concern'),
            ('Daun Jambu Biji', 'Jambu Biji', 'Psidium guajava', 'Myrtaceae', 'Tropis dan Subtropis', 'Tanin, Flavonoid', 'Obat Diare, Meningkatkan Trombosit (DBD)', 'Least Concern'),
            ('Lidah Buaya', 'Lidah Buaya', 'Aloe vera', 'Asphodelaceae', 'Daerah Kering/Arid', 'Aloin, Aloesin, Mukopolisakarida', 'Penyembuhan Luka Bakar, Pelembab Kulit', 'Least Concern'),
            ('Daun Mint', 'Mint', 'Mentha piperita', 'Lamiaceae', 'Tempat Lembab dan Teduh', 'Menthol, Menthone', 'Meredakan Batuk, Penyegar Saluran Pencernaan', 'Least Concern'),
            ('Daun Kari', 'Salam Koja / Kari', 'Murraya koenigii', 'Rutaceae', 'Tropis dan Subtropis', 'Mahanimbine, Koenimbine', 'Menurunkan Kolesterol, Penyedap Masakan', 'Least Concern'),
            ('begonia', 'Begonia', 'Begonia sp.', 'Begoniaceae', 'Lantai Hutan Hujan Tropis', 'Asam Oksalat, Flavonoid', 'Tanaman Hias, Obat Batuk Alami', 'Data Deficient'),
            ('ciplukan', 'Ciplukan', 'Physalis angulata', 'Solanaceae', 'Sawah Kering, Pinggir Selokan', 'Physalin, Saponin', 'Menurunkan Gula Darah (Diabetes), Analgesik', 'Least Concern'),
            ('buah-merbei', 'Murbei', 'Morus alba', 'Moraceae', 'Subtropis dan Tropis', 'Antosianin, Resveratrol', 'Menjaga Kesehatan Jantung, Anti-aging', 'Least Concern'),
            ('alang-alang', 'Alang-alang', 'Imperata cylindrica', 'Poaceae', 'Padang Terbuka, Lahan Rusak', 'Imperanene, Cylindrin', 'Pereda Panas Dalam, Diuretik Alami', 'Least Concern'),
            ('pohpohan', 'Pohpohan', 'Pilea trinervia', 'Urticaceae', 'Lereng Gunung Lembab', 'Kalsium, Vitamin C, Fenolik', 'Lalapan Sehat, Antioksidan, Mencegah Osteoporosis', 'Least Concern')
        ]
        
        cursor.executemany('''
            INSERT OR IGNORE INTO plants (class_name, local_name, latin_name, family, habitat, compounds, benefits, iucn_status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', mock_data)
        
        conn.commit()
        conn.close()

    def get_plant_metadata(self, class_name):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM plants WHERE LOWER(class_name) = LOWER(?)", (class_name.strip(),))
        row = cursor.fetchone()
        conn.close()
        return dict(row) if row else None

    def generate_botanical_narrative(self, metadata, confidence):
        if not metadata:
            return "Spesifikasi botani tumbuhan belum terdaftar di pangkalan data SIFLORA."
        return (
            f"Tanaman berhasil diidentifikasi sebagai **{metadata['local_name']}** (*{metadata['latin_name']}*) "
            f"dengan tingkat akurasi keyakinan sebesar **{confidence:.2f}%**. Tumbuhan ini merupakan bagian dari "
            f"famili **{metadata['family']}** yang berkembang baik di lingkungan **{metadata['habitat']}**. "
            f"Berdasarkan uji fitokimia, daunnya kaya akan senyawa **{metadata['compounds']}** yang berfungsi untuk **{metadata['benefits']}**. "
            f"Status kelangkaan varietas ini masuk dalam kategori **{metadata['iucn_status']}**."
        )