import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def create_recommendation_system():
    print("🎬 Initializing Basic Movie Recommendation System...")
    
    # 1. Create a tiny toy dataset
    # In a real project, you would load this from a CSV file (e.g., pd.read_csv('movies.csv'))
    data = {
        'movie_id': [1, 2, 3, 4, 5, 6, 7],
        'title': [
            'The Matrix', 
            'Inception', 
            'The Notebook', 
            'Titanic', 
            'Terminator 2', 
            'A Walk to Remember',
            'Star Wars'
        ],
        'genres': [
            'Action Sci-Fi', 
            'Action Sci-Fi Thriller', 
            'Romance Drama', 
            'Romance Drama', 
            'Action Sci-Fi', 
            'Romance Drama',
            'Action Sci-Fi Fantasy'
        ]
    }
    
    df = pd.DataFrame(data)
    print("\nDataset Loaded:")
    print(df[['title', 'genres']])
    print("-" * 40)
    
    # 2. Convert text genres into numerical vectors using TF-IDF
    # This gives higher weight to rare, important words and lower weight to common words
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['genres'])
    
    # 3. Compute Cosine Similarity between all movies
    # This calculates how mathematically similar the genre vectors are to each other
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    return df, cosine_sim

def get_recommendations(title, df, cosine_sim):
    try:
        # Find the index of the movie the user searched for
        idx = df[df['title'].str.lower() == title.lower()].index[0]
    except IndexError:
        return f"Sorry, '{title}' is not in our database!"
        
    # Get similarity scores for all movies compared to the chosen movie
    sim_scores = list(enumerate(cosine_sim[idx]))
    
    # Sort the movies based on the similarity scores (highest first)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Get the scores of the 3 most similar movies (ignoring the first one, which is the movie itself)
    sim_scores = sim_scores[1:4]
    
    # Get the movie indices
    movie_indices = [i[0] for i in sim_scores]
    
    # Return the top most similar movies
    return df.iloc[movie_indices][['title', 'genres']]

if __name__ == "__main__":
    # Setup the system
    movies_df, similarity_matrix = create_recommendation_system()
    
    # Test the recommender!
    print("\n🍿 Testing the Recommender!")
    
    search_movie = "The Matrix"
    print(f"\nIf you liked '{search_movie}', you might also like:")
    print(get_recommendations(search_movie, movies_df, similarity_matrix))
    
    search_movie_2 = "The Notebook"
    print(f"\nIf you liked '{search_movie_2}', you might also like:")
    print(get_recommendations(search_movie_2, movies_df, similarity_matrix))
