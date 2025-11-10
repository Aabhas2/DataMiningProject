"""
Product Clustering Module
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Get project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

@st.cache_data
def load_and_cluster_data():
    """Load Flipkart data and perform K-Means clustering"""
    try:
        data_path = DATA_DIR / "flipkart_preprocessed.csv"
        
        if not data_path.exists():
            return None
        
        df = pd.read_csv(data_path)
        
        # Select features for clustering
        features = ['actual_price', 'ratings', 'discount_percentage']
        
        # Check if all features exist
        missing = [f for f in features if f not in df.columns]
        if missing:
            st.warning(f"Missing columns: {missing}")
            # Try alternative column names
            if 'actual_price' not in df.columns and 'discounted_price' in df.columns:
                features = ['discounted_price', 'ratings', 'discount_percentage']
            elif 'ratings' not in df.columns and 'rating' in df.columns:
                features[features.index('ratings')] = 'rating'
        
        # Remove rows with missing values in clustering features
        df_cluster = df[features].dropna()
        
        # Normalize features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(df_cluster[features])
        
        # Perform K-Means clustering (4 clusters)
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(features_scaled)
        
        # Add cluster labels to original dataframe
        df_result = df.loc[df_cluster.index].copy()
        df_result['cluster'] = clusters
        
        # Label clusters based on characteristics
        cluster_labels = {}
        for i in range(4):
            cluster_data = df_result[df_result['cluster'] == i]
            avg_price = cluster_data[features[0]].mean()
            avg_rating = cluster_data['ratings' if 'ratings' in features else 'rating'].mean()
            avg_discount = cluster_data['discount_percentage'].mean()
            
            # Assign meaningful labels
            if avg_price < df_result[features[0]].median() and avg_discount > 30:
                label = "Budget Deals"
            elif avg_price > df_result[features[0]].quantile(0.75):
                label = "Premium Products"
            elif avg_discount > df_result['discount_percentage'].median():
                label = "High Discount"
            else:
                label = "Best Value"
            
            cluster_labels[i] = label
        
        df_result['cluster_label'] = df_result['cluster'].map(cluster_labels)
        
        return df_result
    
    except Exception as e:
        st.error(f"Error in clustering: {e}")
        return None

def get_cluster_stats(df):
    """Get statistics for each cluster"""
    stats = []
    
    # Determine price column
    price_col = 'actual_price' if 'actual_price' in df.columns else 'discounted_price'
    rating_col = 'ratings' if 'ratings' in df.columns else 'rating'
    
    for cluster in sorted(df['cluster'].unique()):
        cluster_data = df[df['cluster'] == cluster]
        stats.append({
            'Cluster': cluster_data['cluster_label'].iloc[0],
            'Count': len(cluster_data),
            'Avg Price (₹)': f"{cluster_data[price_col].mean():.2f}",
            'Avg Rating': f"{cluster_data[rating_col].mean():.2f}",
            'Avg Discount (%)': f"{cluster_data['discount_percentage'].mean():.1f}"
        })
    
    return pd.DataFrame(stats)

def create_scatter_plot(df):
    """Create 2D scatter plot of clusters"""
    price_col = 'actual_price' if 'actual_price' in df.columns else 'discounted_price'
    rating_col = 'ratings' if 'ratings' in df.columns else 'rating'
    
    fig = px.scatter(
        df,
        x=price_col,
        y=rating_col,
        color='cluster_label',
        title='Product Clusters: Price vs Rating',
        labels={
            price_col: 'Price (₹)',
            rating_col: 'Rating',
            'cluster_label': 'Cluster'
        },
        hover_data=['discount_percentage']
    )
    
    fig.update_layout(height=500)
    return fig

def create_3d_plot(df):
    """Create 3D scatter plot of clusters"""
    price_col = 'actual_price' if 'actual_price' in df.columns else 'discounted_price'
    rating_col = 'ratings' if 'ratings' in df.columns else 'rating'
    
    fig = px.scatter_3d(
        df,
        x=price_col,
        y=rating_col,
        z='discount_percentage',
        color='cluster_label',
        title='3D Product Clusters',
        labels={
            price_col: 'Price (₹)',
            rating_col: 'Rating',
            'discount_percentage': 'Discount %',
            'cluster_label': 'Cluster'
        }
    )
    
    fig.update_layout(height=600)
    return fig

def create_cluster_distribution(df):
    """Create bar chart of cluster distribution"""
    cluster_counts = df['cluster_label'].value_counts()
    
    fig = px.bar(
        x=cluster_counts.index,
        y=cluster_counts.values,
        title='Product Distribution Across Clusters',
        labels={'x': 'Cluster', 'y': 'Number of Products'},
        color=cluster_counts.index
    )
    
    fig.update_layout(height=400, showlegend=False)
    return fig

def show():
    """Main clustering interface"""
    st.header("Product Clustering")
    st.markdown("K-Means clustering on Flipkart products based on price, rating, and discount")
    
    # Load and cluster data
    with st.spinner("Loading data and performing clustering..."):
        df = load_and_cluster_data()
    
    if df is None:
        st.warning("⚠️ Could not load or cluster data")
        st.info("Please ensure flipkart_preprocessed.csv exists in data/processed/")
        return
    
    st.success(f"✅ Clustered {len(df)} products into 4 segments")
    
    # Show cluster statistics
    st.subheader("📊 Cluster Statistics")
    stats_df = get_cluster_stats(df)
    st.dataframe(stats_df, use_container_width=True)
    
    # Visualizations
    st.subheader("📈 Visualizations")
    
    tab1, tab2, tab3 = st.tabs(["2D Scatter", "3D Plot", "Distribution"])
    
    with tab1:
        fig = create_scatter_plot(df)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        fig = create_3d_plot(df)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        fig = create_cluster_distribution(df)
        st.plotly_chart(fig, use_container_width=True)
    
    # Insights
    st.subheader("💡 Key Insights")
    
    for cluster_label in df['cluster_label'].unique():
        cluster_data = df[df['cluster_label'] == cluster_label]
        count = len(cluster_data)
        
        price_col = 'actual_price' if 'actual_price' in df.columns else 'discounted_price'
        rating_col = 'ratings' if 'ratings' in df.columns else 'rating'
        
        avg_price = cluster_data[price_col].mean()
        avg_rating = cluster_data[rating_col].mean()
        avg_discount = cluster_data['discount_percentage'].mean()
        
        st.info(
            f"**{cluster_label}**: {count} products | "
            f"Avg Price: ₹{avg_price:.2f} | "
            f"Avg Rating: {avg_rating:.2f}⭐ | "
            f"Avg Discount: {avg_discount:.1f}%"
        )
