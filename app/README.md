# 🛍️ E-Commerce Intelligence & Review Mining Dashboard

A comprehensive data mining dashboard showcasing product analysis, customer insights, and fake review detection using machine learning.

## 🎯 Project Overview

This Streamlit dashboard demonstrates four core data mining techniques applied to e-commerce data:

1. **Data Preprocessing & EDA** - Clean and explore product, transaction, and review data
2. **Product Clustering** - Segment products using K-Means clustering
3. **Association Rule Mining** - Discover product purchase patterns using Apriori algorithm
4. **Fake Review Detection** - Classify reviews using NLP and machine learning

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Installation

1. **Clone the repository (or navigate to project directory)**
   ```bash
   cd /home/aob/AOB/CS/Projects/DataMining/dm_project
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download NLTK data**
   ```python
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('punkt_tab')"
   ```

4. **Run preprocessing notebooks** (if not already done)
   - Open and run `notebooks/preprocessing.ipynb`
   - Open and run `notebooks/clustering.ipynb`
   - Open and run `notebooks/association_rules.ipynb`
   - Open and run `notebooks/classification.ipynb`

### Running the Dashboard

```bash
streamlit run app/dashboard.py
```

The dashboard will open in your default web browser at `http://localhost:8501`

## 📊 Dashboard Features

### 1. Data Overview 📊
- View statistics for all datasets
- Explore data previews and column information
- Visualize feature correlations and distributions

### 2. Product Clustering 🧠
- Interactive 2D and 3D cluster visualizations
- Filter by category and brand
- View cluster statistics and insights
- Radar charts comparing cluster characteristics

**Clusters Identified:**
- 💰 Budget Deals - Low price, moderate ratings
- ⭐ Premium Products - High quality, premium pricing
- 🔥 High Discount Items - Deal-focused products
- 🎯 Best Value - Optimal price-quality balance

### 3. Association Rules 🛒
- Discover product purchase patterns
- Interactive network graphs of associations
- Filter by support, confidence, and lift
- View top rules and business insights

**Key Metrics:**
- Support - Frequency of itemset occurrence
- Confidence - Rule reliability
- Lift - Association strength

### 4. Fake Review Detector 💬
- Real-time review analysis
- Confidence scores with gauge visualization
- Model performance comparison
- Sample reviews for testing

**Models Used:**
- Naive Bayes
- Decision Tree
- Random Forest
- Logistic Regression

### 5. Insights Summary 📈
- Combined findings from all analyses
- Business recommendations
- Technical achievements overview

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Frontend** | Streamlit | Interactive web dashboard |
| **Data Processing** | Pandas, NumPy | Data manipulation |
| **Clustering** | Scikit-learn (KMeans) | Product segmentation |
| **Association Rules** | mlxtend (Apriori) | Market basket analysis |
| **Classification** | Scikit-learn, NLTK | Fake review detection |
| **Visualization** | Plotly, Matplotlib, Seaborn | Interactive charts |
| **Text Processing** | NLTK, TF-IDF | NLP for reviews |

## 📁 Project Structure

```
dm_project/
│
├── app/
│   ├── dashboard.py              # Main Streamlit application
│   └── modules/
│       ├── __init__.py
│       ├── preprocess_utils.py   # Data loading and preprocessing
│       ├── cluster_module.py     # Clustering logic and visualizations
│       ├── rules_module.py       # Association rules mining
│       └── classify_module.py    # Review classification
│
├── data/
│   ├── flipkart_com-ecommerce_sample.csv
│   ├── fake reviews dataset.csv
│   ├── Online Retail.csv
│   └── processed/                # Processed datasets and models
│
├── notebooks/
│   ├── preprocessing.ipynb       # Data preprocessing
│   ├── clustering.ipynb          # K-Means clustering
│   ├── association_rules.ipynb   # Association rule mining
│   └── classification.ipynb      # Fake review classification
│
└── requirements.txt              # Python dependencies
```

## 📊 Datasets

1. **Flipkart Products** (~40,000 products)
   - Product details, pricing, ratings, discounts
   - Used for clustering analysis

2. **Fake Reviews Dataset** (~40,000 reviews)
   - Labeled fake and genuine reviews
   - Used for classification model training

3. **Online Retail Transactions** (~400,000 transactions)
   - Customer purchase data
   - Used for association rule mining

## 🎓 Key Learnings & Achievements

✅ **Data Mining Techniques:**
- Implemented K-Means clustering with optimal K selection
- Applied Apriori algorithm for association rules
- Built text classification models with >85% accuracy
- Performed comprehensive EDA and feature engineering

✅ **Technical Skills:**
- End-to-end ML pipeline development
- Interactive dashboard creation with Streamlit
- Data visualization with Plotly
- Model persistence and deployment

✅ **Business Impact:**
- Product segmentation for targeted marketing
- Cross-selling opportunities identification
- Review quality maintenance
- Data-driven decision making

## 🚀 Deployment

### Deploy to Streamlit Cloud (Free)

1. Push your code to GitHub
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
3. Connect your GitHub repository
4. Select `app/dashboard.py` as the main file
5. Deploy!

### Local Deployment

```bash
streamlit run app/dashboard.py --server.port 8501
```

## 📝 Usage Tips

1. **First Time Setup:**
   - Ensure all notebooks have been run to generate processed data
   - Check that model files exist in `data/processed/`

2. **Best Performance:**
   - Use filters to reduce data volume for faster visualization
   - Start with smaller datasets for testing

3. **Customization:**
   - Modify cluster labels in `cluster_module.py`
   - Adjust rule mining parameters in sidebar
   - Add new visualizations in respective modules

## 🐛 Troubleshooting

**Issue:** "Model not found" error
- **Solution:** Run the corresponding notebook to generate model files

**Issue:** NLTK errors
- **Solution:** Download NLTK data: `nltk.download('all')`

**Issue:** Dashboard won't start
- **Solution:** Ensure all dependencies are installed: `pip install -r requirements.txt`

## 📧 Contact & Support

For questions or issues:
- Create an issue on GitHub
- Check documentation in notebooks
- Review module docstrings

## 🏆 Future Enhancements

- [ ] Add more ML models (XGBoost, Neural Networks)
- [ ] Implement real-time data updates
- [ ] Add user authentication
- [ ] Export reports functionality
- [ ] Mobile-responsive design improvements
- [ ] API endpoints for model predictions

## 📄 License

This project is for educational purposes.

## 🙏 Acknowledgments

- Data sourced from public e-commerce datasets
- Built with Streamlit, Scikit-learn, and Plotly
- Inspired by real-world e-commerce analytics

---

**Built with ❤️ for Data Mining Course**
