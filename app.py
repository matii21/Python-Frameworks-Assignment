"""
Streamlit application for exploring the CORD-19 dataset.
"""
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
import os
import sys
from datetime import datetime

# Add the current directory to the path to import download_data
sys.path.append('.')

# Set page configuration
st.set_page_config(
    page_title="CORD-19 Data Explorer",
    page_icon=":microscope:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {font-size: 3rem; color: #1f77b4;}
    .section-header {font-size: 2rem; color: #1f77b4; border-bottom: 2px solid #1f77b4;}
    .metric-label {font-weight: bold; color: #1f77b4;}
    .stDownloadButton button {width: 100%;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load the dataset with caching"""
    data_path = 'data/metadata.csv'
    
    if not os.path.exists(data_path):
        st.error("Data file not found. Please run download_data.py first.")
        st.stop()
    
    try:
        # Read in chunks for large files
        chunks = []
        for chunk in pd.read_csv(data_path, chunksize=10000, low_memory=False):
            chunks.append(chunk)
        df = pd.concat(chunks, ignore_index=True)
        
        # Data cleaning
        df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
        df['year'] = df['publish_time'].dt.year
        df['abstract_word_count'] = df['abstract'].apply(lambda x: len(str(x).split()) if pd.notnull(x) else 0)
        df['journal'] = df['journal'].fillna('Unknown')
        df['authors'] = df['authors'].fillna('Unknown')
        
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()

def main():
    """Main application function"""
    st.title("CORD-19 Data Explorer")
    st.markdown("""
    <div class='main-header'>CORD-19 Data Explorer</div>
    <p>Interactive exploration of COVID-19 research papers metadata</p>
    """, unsafe_allow_html=True)
    
    # Load data with progress indicator
    with st.spinner('Loading data... This may take a while for large datasets.'):
        df = load_data()
    
    # Sidebar
    st.sidebar.header("Filters")
    min_year, max_year = int(df['year'].min()), int(df['year'].max())
    year_range = st.sidebar.slider(
        "Select publication year range:",
        min_value=min_year,
        max_value=max_year,
        value=(2020, max_year)
    )
    
    journal_options = ['All'] + list(df['journal'].value_counts().head(20).index)
    selected_journal = st.sidebar.selectbox("Filter by journal:", journal_options)
    
    # Filter data
    filtered_df = df[(df['year'] >= year_range[0]) & (df['year'] <= year_range[1])]
    if selected_journal != 'All':
        filtered_df = filtered_df[filtered_df['journal'] == selected_journal]
    
    # Main content
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Papers", f"{len(df):,}")
    col2.metric("Filtered Papers", f"{len(filtered_df):,}")
    col3.metric("Date Range", f"{df['year'].min()} - {df['year'].max()}")
    col4.metric("Data Size", f"{os.path.getsize('data/metadata.csv') / (1024*1024):.1f} MB")
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Overview", 
        "📊 Publications", 
        "🔍 Content Analysis",
        "📚 Sources & Journals",
        "📋 Sample Data"
    ])
    
    with tab1:
        st.markdown("<div class='section-header'>Dataset Overview</div>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Data Quality")
            missing_data = df.isnull().sum().sort_values(ascending=False)
            missing_df = pd.DataFrame({
                'Column': missing_data.index,
                'Missing Values': missing_data.values,
                'Percentage': (missing_data.values / len(df) * 100).round(2)
            })
            st.dataframe(missing_df.head(10), use_container_width=True)
        
        with col2:
            st.subheader("Publication Timeline")
            year_counts = df['year'].value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(10, 6))
            year_counts.plot(kind='bar', ax=ax, color='skyblue')
            ax.set_title('Publications by Year')
            ax.set_xlabel('Year')
            ax.set_ylabel('Count')
            plt.xticks(rotation=45)
            st.pyplot(fig)
    
    with tab2:
        st.markdown("<div class='section-header'>Publication Analysis</div>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Publications by Year (Filtered)")
            year_counts_filtered = filtered_df['year'].value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(10, 6))
            year_counts_filtered.plot(kind='bar', ax=ax, color='lightgreen')
            ax.set_title('Filtered Publications by Year')
            ax.set_xlabel('Year')
            ax.set_ylabel('Count')
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        with col2:
            st.subheader("Abstract Length Distribution")
            abstract_lengths = filtered_df[filtered_df['abstract_word_count'] > 0]['abstract_word_count']
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(abstract_lengths, bins=50, color='purple', alpha=0.7)
            ax.set_title('Distribution of Abstract Word Counts')
            ax.set_xlabel('Word Count')
            ax.set_ylabel('Frequency')
            st.pyplot(fig)
    
    with tab3:
        st.markdown("<div class='section-header'>Content Analysis</div>", unsafe_allow_html=True)
        
        st.subheader("Word Cloud of Paper Titles")
        all_titles = ' '.join(filtered_df['title'].dropna().tolist())
        words = re.findall(r'\b[a-zA-Z]+\b', all_titles.lower())
        stop_words = {'the', 'and', 'of', 'in', 'to', 'a', 'for', 'with', 'on', 
                     'as', 'an', 'by', 'from', 'that', 'is', 'are', 'this', 
                     'was', 'were', 'be', 'which', 'or', 'not', 'their', 'has'}
        filtered_words = [word for word in words if word not in stop_words and len(word) > 2]
        
        wordcloud = WordCloud(
            width=800, height=400, 
            background_color='white',
            colormap='viridis',
            max_words=100
        ).generate(' '.join(filtered_words))
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title('Most Frequent Words in Paper Titles')
        st.pyplot(fig)
        
        # Top words list
        word_freq = pd.Series(filtered_words).value_counts().head(20)
        st.subheader("Top 20 Words in Titles")
        col1, col2, col3, col4 = st.columns(4)
        cols = [col1, col2, col3, col4]
        
        for i, (word, count) in enumerate(word_freq.items()):
            with cols[i % 4]:
                st.metric(label=word, value=f"{count:,}")
    
    with tab4:
        st.markdown("<div class='section-header'>Sources & Journals</div>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Top Journals")
            top_journals = filtered_df['journal'].value_counts().head(10)
            fig, ax = plt.subplots(figsize=(10, 6))
            top_journals.plot(kind='barh', ax=ax, color='lightcoral')
            ax.set_title('Top 10 Journals')
            ax.set_xlabel('Number of Publications')
            st.pyplot(fig)
        
        with col2:
            st.subheader("Top Sources")
            source_counts = filtered_df['source_x'].value_counts().head(10)
            fig, ax = plt.subplots(figsize=(10, 6))
            source_counts.plot(kind='bar', ax=ax, color='orange')
            ax.set_title('Top 10 Sources')
            ax.set_xlabel('Source')
            ax.set_ylabel('Number of Publications')
            plt.xticks(rotation=45, ha='right')
            st.pyplot(fig)
    
    with tab5:
        st.markdown("<div class='section-header'>Sample Data</div>", unsafe_allow_html=True)
        
        st.dataframe(
            filtered_df[['title', 'authors', 'journal', 'year', 'abstract_word_count']].head(100),
            use_container_width=True
        )
        
        # Download button
        @st.cache_data
        def convert_df_to_csv(df):
            return df.to_csv(index=False).encode('utf-8')
        
        csv = convert_df_to_csv(filtered_df)
        
        st.download_button(
            label="Download filtered data as CSV",
            data=csv,
            file_name="cord19_filtered.csv",
            mime="text/csv",
        )
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.header("About")
    st.sidebar.info("""
    This app analyzes the CORD-19 dataset containing metadata about COVID-19 research papers.
    
    **Data Source:** [Allen Institute for AI](https://allenai.org/)
    
    **Dataset:** [CORD-19 on Kaggle](https://www.kaggle.com/allen-institute-for-ai/CORD-19-research-challenge)
    """)

if __name__ == "__main__":
    # Check if data exists, if not provide instructions
    if not os.path.exists('data/metadata.csv'):
        st.warning("""
        # Data Not Found
        Please run the download script first:
        
        ```bash
        python download_data.py
        ```
        
        Or manually download `metadata.csv` from:
        https://www.kaggle.com/allen-institute-for-ai/CORD-19-research-challenge
        
        and place it in the `data` folder.
        """)
    else:
        main()