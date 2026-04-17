from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

app = Flask(__name__)

# Load dataset
data = pd.read_csv("movie.csv")

# Fill missing values
data['Overview'] = data['Overview'].fillna('')
data['Genre'] = data['Genre'].fillna('')

# Combine features
data['tags'] = data['Overview'] + " " + data['Genre']

# Convert text → vectors
tfidf = TfidfVectorizer(stop_words='english')
vectors = tfidf.fit_transform(data['tags'])

# Similarity matrix
similarity = cosine_similarity(vectors)

def recommend(movie):
    movie = movie.lower()

    if movie not in data['Title'].str.lower().values:
        return []

    index = data[data['Title'].str.lower() == movie].index[0]

    distances = list(enumerate(similarity[index]))

    # Sort by similarity score
    distances = sorted(distances, key=lambda x: x[1], reverse=True)

    recommended_movies = []
    
    for i in distances[1:9]:  # Top 5
        movie_data = data.iloc[i[0]]
        recommended_movies.append({
            "title": movie_data['Title'],
            "poster": movie_data['Poster_Url']
        })

    return recommended_movies

@app.route("/", methods=["GET", "POST"])
def home():
    recs = []
    if request.method == "POST":
        movie = request.form["movie"]
        recs = recommend(movie)
    return render_template("index.html", recs=recs)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)