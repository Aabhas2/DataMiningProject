"""
Association Rules Module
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
def load_and_generate_rules():
    """Load retail basket data and generate association rules"""
    try:
        from mlxtend.frequent_patterns import apriori, association_rules
        
        data_path = DATA_DIR / "retail_basket.csv"
        
        if not data_path.exists():
            return None, None
        
        # Load basket data
        basket = pd.read_csv(data_path, index_col=0)
        
        # Generate frequent itemsets
        frequent_itemsets = apriori(basket, min_support=0.01, use_colnames=True)
        
        if len(frequent_itemsets) == 0:
            return None, None
        
        # Generate association rules
        rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
        
        # Sort by lift
        rules = rules.sort_values('lift', ascending=False)
        
        return frequent_itemsets, rules
    
    except ImportError:
        st.error("mlxtend library not found. Please install it: pip install mlxtend")
        return None, None
    except Exception as e:
        st.error(f"Error generating rules: {e}")
        return None, None

def format_itemset(itemset):
    """Format itemset for display"""
    return ", ".join(list(itemset))

def create_rules_table(rules, top_n=20):
    """Create formatted rules table"""
    if rules is None or len(rules) == 0:
        return None
    
    display_rules = rules.head(top_n).copy()
    
    display_rules['Antecedent'] = display_rules['antecedents'].apply(format_itemset)
    display_rules['Consequent'] = display_rules['consequents'].apply(format_itemset)
    display_rules['Support'] = display_rules['support'].apply(lambda x: f"{x:.4f}")
    display_rules['Confidence'] = display_rules['confidence'].apply(lambda x: f"{x:.2%}")
    display_rules['Lift'] = display_rules['lift'].apply(lambda x: f"{x:.2f}")
    
    return display_rules[['Antecedent', 'Consequent', 'Support', 'Confidence', 'Lift']]

def create_scatter_plot(rules):
    """Create scatter plot of support vs confidence"""
    if rules is None or len(rules) == 0:
        return None
    
    fig = px.scatter(
        rules,
        x='support',
        y='confidence',
        color='lift',
        size='lift',
        title='Association Rules: Support vs Confidence',
        labels={
            'support': 'Support',
            'confidence': 'Confidence',
            'lift': 'Lift'
        },
        hover_data=['antecedents', 'consequents']
    )
    
    fig.update_layout(height=500)
    return fig

def create_lift_bar_chart(rules, top_n=15):
    """Create bar chart of top rules by lift"""
    if rules is None or len(rules) == 0:
        return None
    
    top_rules = rules.head(top_n).copy()
    top_rules['rule'] = (
        top_rules['antecedents'].apply(format_itemset) + 
        ' → ' + 
        top_rules['consequents'].apply(format_itemset)
    )
    
    fig = px.bar(
        top_rules,
        x='lift',
        y='rule',
        orientation='h',
        title=f'Top {top_n} Association Rules by Lift',
        labels={'lift': 'Lift', 'rule': 'Rule'}
    )
    
    fig.update_layout(height=600, yaxis={'categoryorder': 'total ascending'})
    return fig

def create_network_graph(rules, min_lift=1.5, max_rules=20):
    """Create network graph of association rules"""
    try:
        import networkx as nx
        
        if rules is None or len(rules) == 0:
            return None
        
        # Filter rules
        filtered_rules = rules[rules['lift'] >= min_lift].head(max_rules)
        
        if len(filtered_rules) == 0:
            return None
        
        # Create graph
        G = nx.DiGraph()
        
        for _, rule in filtered_rules.iterrows():
            antecedents = format_itemset(rule['antecedents'])
            consequents = format_itemset(rule['consequents'])
            lift = rule['lift']
            
            G.add_edge(antecedents, consequents, weight=lift)
        
        # Get positions using spring layout
        pos = nx.spring_layout(G, k=2, iterations=50)
        
        # Create edge trace
        edge_x = []
        edge_y = []
        edge_text = []
        
        for edge in G.edges(data=True):
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            edge_text.append(f"Lift: {edge[2]['weight']:.2f}")
        
        edge_trace = go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=0.5, color='#888'),
            hoverinfo='text',
            text=edge_text,
            mode='lines'
        )
        
        # Create node trace
        node_x = []
        node_y = []
        node_text = []
        
        for node in G.nodes():
            x, y = pos[node]
            node_x.append(x)
            node_y.append(y)
            node_text.append(node)
        
        node_trace = go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            hoverinfo='text',
            text=node_text,
            textposition="top center",
            marker=dict(
                size=20,
                color='lightblue',
                line_width=2
            )
        )
        
        # Create figure
        fig = go.Figure(data=[edge_trace, node_trace],
                       layout=go.Layout(
                           title='Association Rules Network',
                           showlegend=False,
                           hovermode='closest',
                           margin=dict(b=0, l=0, r=0, t=40),
                           xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                           height=600
                       ))
        
        return fig
    
    except ImportError:
        st.warning("NetworkX not installed. Network graph unavailable.")
        return None
    except Exception as e:
        st.error(f"Error creating network graph: {e}")
        return None

def show():
    """Main association rules interface"""
    st.header("Association Rule Mining")
    st.markdown("Discover which products are frequently bought together")
    
    # Load and generate rules
    with st.spinner("Generating association rules..."):
        itemsets, rules = load_and_generate_rules()
    
    if rules is None or len(rules) == 0:
        st.warning("⚠️ Could not generate association rules")
        st.info("Please ensure retail_basket.csv exists in data/processed/")
        return
    
    st.success(f"✅ Generated {len(rules)} association rules from {len(itemsets)} frequent itemsets")
    
    # Summary statistics
    st.subheader("📊 Summary Statistics")
    
    cols = st.columns(4)
    with cols[0]:
        st.metric("Total Rules", len(rules))
    with cols[1]:
        st.metric("Avg Confidence", f"{rules['confidence'].mean():.2%}")
    with cols[2]:
        st.metric("Avg Lift", f"{rules['lift'].mean():.2f}")
    with cols[3]:
        strong_rules = len(rules[rules['lift'] > 2])
        st.metric("Strong Rules (Lift>2)", strong_rules)
    
    # Filters
    st.sidebar.subheader("🔍 Filters")
    min_lift = st.sidebar.slider("Minimum Lift:", 1.0, float(rules['lift'].max()), 1.0, 0.1)
    min_confidence = st.sidebar.slider("Minimum Confidence:", 0.0, 1.0, 0.5, 0.05)
    
    # Filter rules
    filtered_rules = rules[
        (rules['lift'] >= min_lift) &
        (rules['confidence'] >= min_confidence)
    ]
    
    st.info(f"Showing {len(filtered_rules)} rules after filtering")
    
    # Tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["📋 Rules Table", "📈 Scatter Plot", "📊 Top Rules", "🕸️ Network"])
    
    with tab1:
        st.subheader("Association Rules")
        top_n = st.number_input("Number of rules to display:", 5, 100, 20)
        table = create_rules_table(filtered_rules, top_n)
        if table is not None:
            st.dataframe(table, use_container_width=True)
    
    with tab2:
        fig = create_scatter_plot(filtered_rules)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        top_n_lift = st.slider("Number of top rules:", 5, 30, 15)
        fig = create_lift_bar_chart(filtered_rules, top_n_lift)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        max_rules = st.slider("Max rules in network:", 5, 30, 20)
        fig = create_network_graph(filtered_rules, min_lift, max_rules)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No rules match the filters for network visualization")
    
    # Key insight
    st.subheader("💡 Strongest Association")
    if len(filtered_rules) > 0:
        top_rule = filtered_rules.iloc[0]
        st.success(
            f"Customers who buy **{format_itemset(top_rule['antecedents'])}** "
            f"are **{top_rule['lift']:.2f}x** more likely to buy "
            f"**{format_itemset(top_rule['consequents'])}** "
            f"(Confidence: {top_rule['confidence']:.1%})"
        )
