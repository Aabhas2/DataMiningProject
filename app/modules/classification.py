"""
Fake Review Classification Module
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import plotly.graph_objects as go

# Get project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

def load_models():
    """Load classification models"""
    try:
        model_path = MODELS_DIR / "naive_bayes_tuned_model.pkl"
        vectorizer_path = MODELS_DIR / "tfidf_vectorizer.pkl"
        scaler_path = MODELS_DIR / "numerical_scaler.pkl"
        
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        scaler = joblib.load(scaler_path)
        
        return {
            'model': model,
            'vectorizer': vectorizer,
            'scaler': scaler,
            'model_name': 'Naive Bayes (Tuned)'
        }
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None

def preprocess_text(text):
    """Simple text preprocessing"""
    import re
    # Basic cleaning
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

def extract_features(text, rating=4.0):
    """Extract features from review text"""
    words = text.split()
    return {
        'review_length': len(text),
        'word_count': len(words),
        'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
        'rating': rating
    }

def predict_review(text, rating=4.0):
    """Predict if review is fake or genuine"""
    models = load_models()
    if not models:
        return None
    
    # Preprocess text
    clean_text = preprocess_text(text)
    
    # Extract features
    features = extract_features(clean_text, rating)
    
    # Transform text with TF-IDF
    text_features = models['vectorizer'].transform([clean_text])
    
    # Create numerical features
    numerical_features = np.array([[
        features['review_length'],
        features['word_count'],
        features['avg_word_length'],
        features['rating']
    ]])
    numerical_features = models['scaler'].transform(numerical_features)
    
    # Combine features
    from scipy.sparse import hstack
    combined_features = hstack([text_features, numerical_features])
    
    # Predict
    prediction = models['model'].predict(combined_features)[0]
    probabilities = models['model'].predict_proba(combined_features)[0]
    
    return {
        'prediction': 'Fake' if prediction == 1 else 'Genuine',
        'confidence_fake': probabilities[1] * 100,
        'confidence_genuine': probabilities[0] * 100,
        'features': features
    }

def create_confidence_gauge(fake_conf, genuine_conf):
    """Create confidence gauge visualization"""
    fig = go.Figure()
    
    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=fake_conf,
        domain={'x': [0, 0.48], 'y': [0, 1]},
        title={'text': "Fake Confidence", 'font': {'size': 20}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1},
            'bar': {'color': "red"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': 'lightgreen'},
                {'range': [30, 70], 'color': 'lightyellow'},
                {'range': [70, 100], 'color': 'lightcoral'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=genuine_conf,
        domain={'x': [0.52, 1], 'y': [0, 1]},
        title={'text': "Genuine Confidence", 'font': {'size': 20}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1},
            'bar': {'color': "green"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': 'lightcoral'},
                {'range': [30, 70], 'color': 'lightyellow'},
                {'range': [70, 100], 'color': 'lightgreen'}
            ],
            'threshold': {
                'line': {'color': "green", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(height=300)
    return fig

def show():
    """Main classification interface"""
    st.header("Fake Review Detector")
    st.markdown("Classify reviews as genuine or fake using machine learning")
    
    # Load models
    models = load_models()
    if not models:
        st.error("⚠️ Classification models not found!")
        st.info("Please ensure model files exist in the models/ directory")
        return
    
    st.success(f"✅ Model loaded: {models['model_name']}")
    
    # Input section
    st.subheader("Enter Review")
    
    review_text = st.text_area(
        "Review Text:",
        height=150,
        placeholder="Paste the review here..."
    )
    
    col1, col2 = st.columns([2, 3])
    with col1:
        rating = st.slider("Rating:", 1.0, 5.0, 4.0, 0.5)
    
    if st.button("🔍 Analyze Review", type="primary"):
        if review_text.strip():
            with st.spinner("Analyzing..."):
                result = predict_review(review_text, rating)
            
            if result:
                st.markdown("---")
                
                # Show prediction
                if result['prediction'] == 'Fake':
                    st.error(f"🚫 **Prediction: {result['prediction']}**")
                else:
                    st.success(f"✅ **Prediction: {result['prediction']}**")
                
                # Show confidence gauges
                st.subheader("Confidence Scores")
                fig = create_confidence_gauge(
                    result['confidence_fake'],
                    result['confidence_genuine']
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Show features
                st.subheader("Review Features")
                cols = st.columns(4)
                features = result['features']
                
                with cols[0]:
                    st.metric("Length", features['review_length'])
                with cols[1]:
                    st.metric("Words", features['word_count'])
                with cols[2]:
                    st.metric("Avg Word Len", f"{features['avg_word_length']:.2f}")
                with cols[3]:
                    st.metric("Rating", features['rating'])
        else:
            st.warning("⚠️ Please enter a review")
    
    # Sample reviews
    with st.expander("💡 Try Sample Reviews"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**🚫 Suspicious Pattern:**")
            st.code("""I am very satisfied with the quality of this product and I highly recommend it to anyone. The quality is excellent and the price is very reasonable. I am extremely happy with my purchase.""", language=None)
        
        with col2:
            st.markdown("**✅ Authentic Pattern:**")
            st.code("""Bought this for my kitchen. Works well, though the buttons are a bit stiff. Delivery took 3 days longer than expected. Does what it's supposed to do.""", language=None)
