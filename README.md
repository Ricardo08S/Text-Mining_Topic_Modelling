# Hybrid Topic Modeling Pipeline (CNN Indonesia News)

Repositori ini berisi pipeline end-to-end topic modeling berbasis:
- LDA (fitur topik statistik)
- BERT + UMAP (fitur semantik tereduksi)
- Hybrid Concatenation + K-Means
- Evaluasi clustering (C_v, Topic Diversity, ARI, V-Measure)

## Struktur Notebook (jalankan berurutan)
1. `0. Scrapping Data.ipynb`  
   Mengambil data berita (URL, judul, isi, label mentah) dari sumber scraping.

2. `1. Text Preprocessing and LDA Feature Extraction.ipynb`  
   Preprocessing teks Indonesia (cleaning, stopword, stemming), lalu training LDA dan menyimpan vektor probabilitas topik per dokumen (`lda_probability_vectors.npy`).

3. `2. BERT Embedding and UMAP Reduction.ipynb`  
   Membuat embedding BERT 768 dimensi (`bert_embeddings.npy`) dan mereduksi dengan UMAP menjadi dimensi lebih kecil (`bert_umap_reduced.npy`).

4. `3. Hybrid Vector Concatenation and K-Means Clustering.ipynb`  
   Menggabungkan vektor LDA + UMAP-BERT, lalu K-Means clustering.  
   Output utama:
   - `hybrid_features.npy`
   - `kmeans_labels.npy`
   - `dataset_with_kmeans_cluster.csv`

5. `4. Clustering Evaluation Metrics.ipynb`  
   Evaluasi hasil clustering dengan:
   - Coherence Value (`C_v`)
   - Topic Diversity
   - Adjusted Rand Index (ARI)
   - V-Measure  
   Sekaligus menghasilkan top words berbasis c-TF-IDF.

## Setup Environment

Disarankan Python `3.10+` (3.12 sudah teruji pada project ini).

### 1) Buat virtual environment
```bash
python -m venv .venv
```

Windows (PowerShell):
```bash
.venv\Scripts\Activate.ps1
```

Linux/macOS:
```bash
source .venv/bin/activate
```

### 2) Install dependensi
```bash
pip install -r requirements.txt
```

### 3) Jalankan notebook
```bash
jupyter notebook
```
Lalu buka notebook dari urutan `0 -> 4`.

## Catatan Penting
- Notebook `2. BERT Embedding and UMAP Reduction.ipynb` memuat `from google.colab import drive`.  
  Jika dijalankan lokal non-Colab, bagian mount drive bisa dilewati/dikomentari.
- Pipeline tetap bisa dijalankan CPU, tetapi tahap BERT embedding akan jauh lebih lambat tanpa GPU.
- Pastikan file output dari step sebelumnya tersedia sebelum lanjut ke step berikutnya.
- Atau bisa sesuaikan setup pada environment yang anda gunakan (seperti local, kaggle, atau google colab).

## Output Utama yang Dipakai Antar-Step
- Dari step 1 ke 3:
  - `dataset_cnn_preprocessed.csv`
  - `lda_probability_vectors.npy`
- Dari step 2 ke 3:
  - `bert_umap_reduced.npy`
- Dari step 3 ke 4:
  - `kmeans_labels.npy`
  - `dataset_with_kmeans_cluster.csv`
