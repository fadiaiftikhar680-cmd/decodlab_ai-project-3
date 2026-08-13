# Project 3: AI Recommendation Logic — Tech Stack Recommender

**DecodeLabs — Artificial Intelligence Internship (Batch 2026)**

## 🎯 Goal
Build a Tech Stack Recommender: a content-based recommendation engine that maps a user's raw skills and career goals to the most relevant job roles, using pure similarity logic (no massive historical dataset required).

## 📋 Key Requirements
- [x] Take user input (minimum 3 skills/interests)
- [x] Match preferences using similarity logic (TF-IDF + Cosine Similarity)
- [x] Display Top-3 recommended job roles

## 🧠 Key Skills Demonstrated
- Logic building & pattern matching
- Recommendation system concepts (Content-Based Filtering)
- Vector mapping & TF-IDF weighting
- Cosine similarity for high-dimensional comparison

## 📂 Project Structure
```
project3-tech-stack-recommender/
├── data/
│   └── raw_skills.csv          # Job roles mapped to required skills
├── src/
│   └── recommend.py            # Main recommendation engine
├── outputs/
│   └── recommendation_scores.png
├── requirements.txt
└── README.md
```

## ⚙️ Pipeline (IPO Framework)
| Stage   | Details |
|---------|---------|
| Input   | User's skills (min. 3) + `raw_skills.csv` job-role dataset |
| Process | TF-IDF vectorization → Cosine Similarity scoring |
| Output  | Ranked Top-3 job role recommendations |

## 🔬 Why TF-IDF + Cosine Similarity?
- **Binary overlap (1s/0s)** treats every skill equally — a generic skill like "Python" counts the same as a niche one like "Kubernetes". This is misleading.
- **TF-IDF** fixes this by penalizing common/generic terms and rewarding specific, descriptive skills.
- **Cosine Similarity** measures the *angle* between the user's skill vector and each job's skill vector — unlike Euclidean distance, it's not thrown off by differences in profile size (a short skill list vs. a long one).

## 🏗️ 4-Step Ranking Pipeline
1. **Ingestion** — Capture the user's skill inputs (min. 3 required)
2. **Scoring** — Compute cosine similarity between user vector and every job vector
3. **Sorting** — Rank job roles by similarity score (descending)
4. **Filtering** — Truncate to Top-3 to prevent choice overload

## ▶️ How to Run
```bash
pip install -r requirements.txt
python src/recommend.py
```

To test with different skills, edit the `user_skills` list inside `src/recommend.py`.

## 📊 Example Output
Input: `["Python", "Cloud Computing", "Automation"]`

| Rank | Job Role | Match Score |
|------|----------|--------------|
| 1 | Systems Administrator | ~50% |
| 2 | Cloud Architect | ~49% |
| 3 | Data Engineer | ~35% |

Bar chart of scores is saved to `outputs/recommendation_scores.png` after running the script.

## ⚠️ Known Limitation: Cold Start Problem
A brand-new user with no selected skills (empty vector) or a brand-new job role with no listed skills cannot be matched — this is the classic **Cold Start Problem**. Content-based filtering handles new *items* well (a new job role just needs its skill tags), but new *users* still need at least a minimal onboarding input (handled here by requiring 3+ skills).

---
*Submitted as part of the DecodeLabs AI Internship Track — Project 3.*
