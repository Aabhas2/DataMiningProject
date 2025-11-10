"""
Data Overview Module
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Get project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

@st.cache_data
def load_dataset(name):
    """Load a processed dataset"""
    try:
        if name == "Flipkart Products":
            path = DATA_DIR / "flipkart_preprocessed.csv"
        elif name == "Fake Reviews":
            path = DATA_DIR / "fake_reviews_preprocessed.csv"
        elif name == "Online Retail":
            path = DATA_DIR / "online_retail_preprocessed.csv"
        else:
            return None
        
        if path.exists():
            return pd.read_csv(path)
        else:
            return None
    except Exception as e:
        st.error(f"Error loading {name}: {e}")
        return None

def get_dataset_stats(df):
    """Get basic statistics for a dataset"""
    return {
        "Rows": len(df),
        "Columns": len(df.columns),
        "Missing": df.isnull().sum().sum(),
        "Memory": f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB"
    }

def create_correlation_heatmap(df):
    """Create correlation heatmap for numeric columns"""
    numeric_df = df.select_dtypes(include=[np.number])
    
    if len(numeric_df.columns) < 2:
        return None
    
    corr = numeric_df.corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns,
        colorscale='RdBu',
        zmid=0,
        text=corr.values,
        texttemplate='%{text:.2f}',
        textfont={"size": 10},
        colorbar=dict(title="Correlation")
    ))
    
    fig.update_layout(
        title="Feature Correlation Matrix",
        height=600,
        xaxis={'side': 'bottom'}
    )
    
    return fig

def show():
    """Main data overview interface"""
    st.header("Data Overview")
    st.markdown("Explore the datasets used in this project")
    
    # Dataset selector
    dataset_options = [
        "Flipkart Products",
        "Fake Reviews",
        "Online Retail"
    ]
    
    selected = st.selectbox("Select Dataset:", dataset_options)
    
    # Load data
    with st.spinner(f"Loading {selected}..."):
        df = load_dataset(selected)
    
    if df is None:
        st.warning(f"⚠️ Dataset '{selected}' not found")
        st.info("Please ensure the preprocessing notebooks have been run")
        return
    
    # Show statistics
    st.subheader("📊 Dataset Statistics")
    
    stats = get_dataset_stats(df)
    cols = st.columns(len(stats))
    
    for i, (key, value) in enumerate(stats.items()):
        with cols[i]:
            st.metric(key, value)
    
    # Preview
    st.subheader("🔍 Data Preview")
    st.dataframe(df.head(20), use_container_width=True)
    
    # Column info
    with st.expander("📑 Column Information"):
        col_info = pd.DataFrame({
            'Column': df.columns,
            'Type': df.dtypes.astype(str),
            'Non-Null': df.count(),
            'Null': df.isnull().sum()
        })
        st.dataframe(col_info, use_container_width=True)
    
    # Correlation heatmap
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 1:
        st.subheader("🔗 Feature Correlations")
        fig = create_correlation_heatmap(df)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    
    # Distribution plot
    if len(numeric_cols) > 0:
        st.subheader("📊 Feature Distribution")
        selected_col = st.selectbox("Select column:", numeric_cols)
        
        fig = px.histogram(
            df,
            x=selected_col,
            title=f'Distribution of {selected_col}',
            nbins=50
        )
        st.plotly_chart(fig, use_container_width=True)
