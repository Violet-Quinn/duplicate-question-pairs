import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from wordcloud import WordCloud
import matplotlib.pyplot as plt

# Load your fitted CountVectorizer
cv = joblib.load('cv.pkl')

# Load your trained model
model = joblib.load('model.pkl')

def engineer_features(q1, q2):
    # Handle missing values
    if not q1 or not q2:
        raise ValueError("Both questions must be provided.")
    
    # Basic text cleaning
    q1 = str(q1).lower().strip()
    q2 = str(q2).lower().strip()
    
    # Feature engineering
    q1_len = len(q1)
    q2_len = len(q2)
    q1_words = len(q1.split())
    q2_words = len(q2.split())
    
    set_q1 = set(q1.split())
    set_q2 = set(q2.split())
    common_unique_words = len(set_q1.intersection(set_q2))
    total_unique_words = len(set_q1.union(set_q2))
    word_share = common_unique_words / total_unique_words if total_unique_words > 0 else 0
    
    # Bag-of-words features
    q1_vec = cv.transform([q1]).toarray()[0]
    q2_vec = cv.transform([q2]).toarray()[0]
    
    # Combine all features
    features = [q1_len, q2_len, q1_words, q2_words, common_unique_words, total_unique_words, word_share]
    features.extend(q1_vec)
    features.extend(q2_vec)
    
    return np.array(features).reshape(1, -1)

st.title("Duplicate Question Detector")

# Input fields for two questions
question1 = st.text_input("Enter the first question:")
question2 = st.text_input("Enter the second question:")

if st.button("Check for Duplicates"):
    if question1 and question2:
        # Engineer features
        features = engineer_features(question1, question2)
        
        # Predict
        prediction = model.predict(features)[0]
        
        # Display result
        if prediction == 1:
            st.write("These questions are duplicates.")
        else:
            st.write("These questions are not duplicates.")
        
        # Display detailed stats
        st.subheader("Detailed Statistics")
        st.write(f"Question 1 Length: {len(question1)} characters")
        st.write(f"Question 2 Length: {len(question2)} characters")
        st.write(f"Question 1 Word Count: {len(question1.split())}")
        st.write(f"Question 2 Word Count: {len(question2.split())}")
        st.write(f"Common Unique Words: {len(set(question1.lower().split()) & set(question2.lower().split()))}")
        st.write(f"Total Unique Words: {len(set(question1.lower().split()) | set(question2.lower().split()))}")
        st.write(f"Word Share: {len(set(question1.lower().split()) & set(question2.lower().split())) / len(set(question1.lower().split()) | set(question2.lower().split())) if len(set(question1.lower().split()) | set(question2.lower().split())) > 0 else 0:.2f}")
        
        # Bar chart for feature comparison
        st.subheader("Feature Comparison")
        fig, ax = plt.subplots()
        ax.bar(['Question 1', 'Question 2'], [len(question1), len(question2)], color=['blue', 'green'])
        ax.set_ylabel('Length')
        ax.set_title('Question Length Comparison')
        st.pyplot(fig)
        
        # Word cloud for each question
        st.subheader("Word Clouds")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
        wordcloud1 = WordCloud(width=400, height=200).generate(question1)
        wordcloud2 = WordCloud(width=400, height=200).generate(question2)
        ax1.imshow(wordcloud1, interpolation='bilinear')
        ax1.set_title('Question 1')
        ax1.axis('off')
        ax2.imshow(wordcloud2, interpolation='bilinear')
        ax2.set_title('Question 2')
        ax2.axis('off')
        st.pyplot(fig)
        
        # Pie chart for word share
        st.subheader("Word Share")
        fig, ax = plt.subplots()
        ax.pie([len(set(question1.lower().split()) & set(question2.lower().split())), len(set(question1.lower().split()) | set(question2.lower().split())) - len(set(question1.lower().split()) & set(question2.lower().split()))], labels=['Common Words', 'Unique Words'], autopct='%1.1f%%')
        ax.set_title('Word Share')
        st.pyplot(fig)
    else:
        st.write("Please enter both questions.")