# 🎬 Movie Recommendation System with Real-Time API

This project implements a **Movie Recommendation System** using TMDB datasets.
It demonstrates multiple recommendation techniques and deploys them as a
**real-time REST API using FastAPI**.

---

## 🚀 Features

- Popularity-based recommendation
- Content-based (Item-based Collaborative Filtering)
- Matrix Factorization using SVD (implicit feedback)
- Neural recommender using embeddings
- Real-time API with ranking logic
- Swagger UI for API testing

---

## 📊 Datasets Used

1. **Movies Dataset**
   - title
   - genres
   - popularity
   - vote_average
   - vote_count

2. **Credits Dataset**
   - cast
   - crew (director)

Source: TMDB

---

## 🧹 Data Preprocessing

- Removed unwanted columns
- Merged movies and credits datasets
- Extracted:
  - Genres
  - Top 3 cast members
  - Director
- Created a combined `content` feature
- Saved cleaned data as `final_movies.csv`

---

## 🧠 Recommendation Techniques Implemented

### 1. Popularity-Based Recommender
Uses IMDb-style weighted rating based on:
- vote_average
- vote_count

---

### 2. Item-Based Collaborative Filtering
- TF-IDF vectorization on movie content
- Cosine similarity for recommendations

---

### 3. Matrix Factorization (SVD)
- Truncated SVD on content vectors
- Latent space similarity

---

### 4. Neural Recommender
- Movie embeddings using PyTorch
- Cosine similarity on learned embeddings

---

### 5. Real-Time API with Ranking Logic
Final ranking score combines:
- Similarity score
- Normalized vote average
- Normalized popularity

---


---

## ▶️ How to Run the Project

### 1. Install dependencies
```bash
pip install -r requirements.txt
2. Run the FastAPI server
uvicorn api:app --reload

3. Open in browser

API status:
http://127.0.0.1:8000/

Recommendation endpoint:
http://127.0.0.1:8000/recommend/Avatar

Swagger UI (interactive docs):
http://127.0.0.1:8000/docs

