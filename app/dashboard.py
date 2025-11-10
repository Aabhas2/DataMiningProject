"""
E-Commerce Data Mining Dashboard

Demonstrates clustering, association rules, and classification on e-commerce data.
"""

import streamlit as st
import sys
from pathlib import Path

# Add modules to path
sys.path.append(str(Path(__file__).parent))

from modules import data_overview, clustering, association_rules, classification

# Page configuration
st.set_page_config(
    page_title="E-Commerce Data Mining Dashboard",
    page_icon="�",
    layout="wide"
)

def main():
    # Header
    st.title("� E-Commerce Data Mining Dashboard")
    st.markdown("Clustering, Association Rules & Classification")
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    
    page = st.sidebar.radio(
        "Select Module:",
        [
            "Data Overview",
            "Product Clustering",
            "Association Rules",
            "Fake Review Detector"
        ]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info(
        "**Techniques:**\n\n"
        "- K-Means Clustering\n"
        "- Association Rule Mining\n"
        "- Text Classification"
    )
    
    # Route to selected page
    if page == "Data Overview":
        data_overview.show()
    elif page == "Product Clustering":
        clustering.show()
    elif page == "Association Rules":
        association_rules.show()
    elif page == "Fake Review Detector":
        classification.show()



if __name__ == "__main__":
    main()
