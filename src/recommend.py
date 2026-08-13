"""
Project 3: AI Recommendation Logic — Tech Stack Recommender
DecodeLabs - Artificial Intelligence Internship (Batch 2026)

GOAL: Create a simple recommendation system based on user preferences.

KEY REQUIREMENTS (as per project brief):
  1. Take user input (choices or interests) - minimum 3 skills
  2. Match preferences using logic or similarity (TF-IDF + Cosine Similarity)
  3. Display recommended items (Top-3 job roles)

KEY SKILLS: Logic building, pattern matching, recommendation concepts

METHODOLOGY: Content-Based Filtering
  - Maps user's raw skills to job roles (the "items")
  - Uses TF-IDF to weight specific/unique skills higher than generic ones
  - Uses Cosine Similarity to measure the "angle" between user & job vectors
    (robust to profile size, unlike Euclidean distance)

4-STEP RANKING PIPELINE:
  1. Ingestion  -> Capture user's skill inputs
  2. Scoring    -> Compute cosine similarity between user vector & each job vector
  3. Sorting    -> Rank job roles by similarity score (descending)
  4. Filtering  -> Truncate to Top-N (Top 3) to avoid choice overload
"""

import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw_skills.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_dataset(path=DATA_PATH):
    """Load and understand the job-role/skills dataset."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} job roles.")
    print(df.head())
    return df


def build_vector_space(df):
    """
    STEP: Vector Mapping + TF-IDF Weighting.
    Converts qualitative skill text into numerical TF-IDF vectors.
    Unique/specific skills get higher weight; generic/common skills
    get penalized (Inverse Document Frequency).
    """
    vectorizer = TfidfVectorizer(token_pattern=r"[^,]+")
    # normalize: strip whitespace so "Python" and " Python" match
    cleaned_skills = df["skills"].apply(
        lambda s: ",".join(tok.strip() for tok in s.split(","))
    )
    job_vectors = vectorizer.fit_transform(cleaned_skills)
    return vectorizer, job_vectors


def ingest_user_input(user_skills, vectorizer):
    """
    PIPELINE STEP 1: Ingestion.
    Capture the user state -> minimum 3 skills required.
    """
    if len(user_skills) < 3:
        raise ValueError("Please provide at least 3 skills for accurate matching.")

    user_text = ",".join(skill.strip() for skill in user_skills)
    user_vector = vectorizer.transform([user_text])
    return user_vector


def score_and_rank(user_vector, job_vectors, df, top_n=3):
    """
    PIPELINE STEP 2: Scoring -> Cosine Similarity between user & each job.
    PIPELINE STEP 3: Sorting -> Rank by similarity score, descending.
    PIPELINE STEP 4: Filtering -> Truncate to Top-N.
    """
    scores = cosine_similarity(user_vector, job_vectors).flatten()
    df = df.copy()
    df["similarity_score"] = scores
    ranked = df.sort_values("similarity_score", ascending=False)
    top_matches = ranked.head(top_n)
    return top_matches, ranked


def display_recommendations(top_matches):
    print("\n" + "=" * 55)
    print("TOP RECOMMENDED CAREER PATHS")
    print("=" * 55)
    for rank, (_, row) in enumerate(top_matches.iterrows(), start=1):
        pct = row["similarity_score"] * 100
        print(f"{rank}. {row['job_role']}  —  Match: {pct:.1f}%")
        print(f"   Required skills: {row['skills']}")


def plot_results(top_matches, filename="recommendation_scores.png"):
    plt.figure(figsize=(7, 5))
    plt.barh(top_matches["job_role"], top_matches["similarity_score"] * 100,
             color="#4C72B0")
    plt.xlabel("Match Score (%)")
    plt.title("Top Recommended Career Paths")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close()
    print(f"\nChart saved -> {filename}")


def main():
    # STEP 1: Load dataset
    df = load_dataset()

    # STEP 2: Build TF-IDF vector space for all job roles
    vectorizer, job_vectors = build_vector_space(df)

    # STEP 3: Take user input (minimum 3 skills/interests)
    # Example user — feel free to change these to test the engine
    user_skills = ["Python", "Cloud Computing", "Automation"]
    print(f"\nUser input skills: {user_skills}")

    user_vector = ingest_user_input(user_skills, vectorizer)

    # STEP 4: Score, rank, and filter to Top-3
    top_matches, ranked = score_and_rank(user_vector, job_vectors, df, top_n=3)

    # STEP 5: Display recommendations
    display_recommendations(top_matches)

    # STEP 6: Visualize
    plot_results(top_matches)


if __name__ == "__main__":
    main()
