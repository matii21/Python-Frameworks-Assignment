"""
Comprehensive analysis of the CORD-19 dataset.
This script performs data loading, cleaning, analysis, and visualization.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import re
from datetime import datetime
import os

# Set visualization style
plt.style.use('default')
sns.set_palette("husl")
sns.set_style("whitegrid")

class CORD19Analyzer:
    """Class to handle CORD-19 dataset analysis"""
    
    def __init__(self, data_path='data/metadata.csv'):
        self.data_path = data_path
        self.df = None
        self.df_clean = None
        
    def load_data(self):
        """Load the dataset with proper error handling"""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found at {self.data_path}")
        
        print("Loading data...")
        try:
            # Read the data in chunks to handle large files
            chunks = []
            for chunk in pd.read_csv(self.data_path, chunksize=10000, low_memory=False):
                chunks.append(chunk)
            self.df = pd.concat(chunks, ignore_index=True)
            print(f"Successfully loaded {len(self.df):,} records")
        except Exception as e:
            raise Exception(f"Error loading data: {e}")
    
    def explore_data(self):
        """Perform basic data exploration"""
        print("\n=== DATA EXPLORATION ===")
        print(f"Dataset shape: {self.df.shape}")
        print(f"Columns: {list(self.df.columns)}")
        
        print("\nData types:")
        print(self.df.dtypes)
        
        print("\nMissing values:")
        missing_values = self.df.isnull().sum().sort_values(ascending=False)
        print(missing_values)
        
        print("\nBasic statistics for numerical columns:")
        print(self.df.describe())
    
    def clean_data(self):
        """Clean and prepare the data for analysis"""
        print("\n=== DATA CLEANING ===")
        self.df_clean = self.df.copy()
        
        # Convert publish_time to datetime
        self.df_clean['publish_time'] = pd.to_datetime(
            self.df_clean['publish_time'], errors='coerce'
        )
        
        # Extract year from publication date
        self.df_clean['year'] = self.df_clean['publish_time'].dt.year
        
        # Create abstract word count
        self.df_clean['abstract_word_count'] = self.df_clean['abstract'].apply(
            lambda x: len(str(x).split()) if pd.notnull(x) else 0
        )
        
        # Handle missing values
        self.df_clean['journal'] = self.df_clean['journal'].fillna('Unknown')
        self.df_clean['authors'] = self.df_clean['authors'].fillna('Unknown')
        
        print("Data cleaning completed")
        print(f"Records after cleaning: {len(self.df_clean):,}")
    
    def analyze_data(self):
        """Perform data analysis"""
        print("\n=== DATA ANALYSIS ===")
        
        # Papers by year
        year_counts = self.df_clean['year'].value_counts().sort_index()
        print("Publications by year:")
        for year, count in year_counts.items():
            print(f"  {year}: {count:,}")
        
        # Top journals
        top_journals = self.df_clean['journal'].value_counts().head(10)
        print("\nTop 10 journals:")
        for journal, count in top_journals.items():
            print(f"  {journal}: {count:,}")
        
        # Most frequent words in titles
        all_titles = ' '.join(self.df_clean['title'].dropna().tolist())
        words = re.findall(r'\b[a-zA-Z]+\b', all_titles.lower())
        stop_words = {'the', 'and', 'of', 'in', 'to', 'a', 'for', 'with', 'on', 
                     'as', 'an', 'by', 'from', 'that', 'is', 'are', 'this', 
                     'was', 'were', 'be', 'which', 'or', 'not', 'their', 'has'}
        filtered_words = [word for word in words if word not in stop_words and len(word) > 2]
        word_freq = pd.Series(filtered_words).value_counts().head(20)
        
        print("\nTop 20 words in titles:")
        for i, (word, count) in enumerate(word_freq.items(), 1):
            print(f"  {i:2d}. {word}: {count:,}")
    
    def create_visualizations(self):
        """Create all required visualizations"""
        print("\n=== CREATING VISUALIZATIONS ===")
        
        # 1. Publications over time
        plt.figure(figsize=(12, 6))
        year_counts = self.df_clean['year'].value_counts().sort_index()
        plt.bar(year_counts.index, year_counts.values, color='skyblue')
        plt.title('Number of COVID-19 Publications by Year', fontsize=16)
        plt.xlabel('Year', fontsize=12)
        plt.ylabel('Number of Publications', fontsize=12)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig('publications_by_year.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Top journals
        plt.figure(figsize=(12, 6))
        top_journals = self.df_clean['journal'].value_counts().head(10)
        plt.barh(range(len(top_journals)), top_journals.values, color='lightgreen')
        plt.yticks(range(len(top_journals)), top_journals.index)
        plt.title('Top 10 Journals by Number of COVID-19 Publications', fontsize=16)
        plt.xlabel('Number of Publications', fontsize=12)
        plt.tight_layout()
        plt.savefig('top_journals.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Word cloud
        plt.figure(figsize=(14, 8))
        all_titles = ' '.join(self.df_clean['title'].dropna().tolist())
        words = re.findall(r'\b[a-zA-Z]+\b', all_titles.lower())
        stop_words = {'the', 'and', 'of', 'in', 'to', 'a', 'for', 'with', 'on', 
                     'as', 'an', 'by', 'from', 'that', 'is', 'are', 'this', 
                     'was', 'were', 'be', 'which', 'or', 'not', 'their', 'has'}
        filtered_words = [word for word in words if word not in stop_words and len(word) > 2]
        
        wordcloud = WordCloud(
            width=1200, height=600, 
            background_color='white',
            colormap='viridis',
            max_words=150
        ).generate(' '.join(filtered_words))
        
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title('Most Frequent Words in COVID-19 Paper Titles', fontsize=16)
        plt.tight_layout()
        plt.savefig('title_wordcloud.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Distribution by source
        plt.figure(figsize=(12, 6))
        source_counts = self.df_clean['source_x'].value_counts().head(10)
        plt.bar(range(len(source_counts)), source_counts.values, color='lightcoral')
        plt.xticks(range(len(source_counts)), source_counts.index, rotation=45, ha='right')
        plt.title('Top 10 Sources by Number of COVID-19 Publications', fontsize=16)
        plt.xlabel('Source', fontsize=12)
        plt.ylabel('Number of Publications', fontsize=12)
        plt.tight_layout()
        plt.savefig('top_sources.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 5. Abstract word count distribution
        plt.figure(figsize=(12, 6))
        abstract_lengths = self.df_clean[self.df_clean['abstract_word_count'] > 0]['abstract_word_count']
        plt.hist(abstract_lengths, bins=50, color='purple', alpha=0.7)
        plt.title('Distribution of Abstract Word Counts', fontsize=16)
        plt.xlabel('Word Count', fontsize=12)
        plt.ylabel('Frequency', fontsize=12)
        plt.tight_layout()
        plt.savefig('abstract_wordcount.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("All visualizations saved as PNG files")
    
    def run_full_analysis(self):
        """Run the complete analysis pipeline"""
        try:
            self.load_data()
            self.explore_data()
            self.clean_data()
            self.analyze_data()
            self.create_visualizations()
            print("\n=== ANALYSIS COMPLETED SUCCESSFULLY ===")
        except Exception as e:
            print(f"Error during analysis: {e}")
            raise

if __name__ == "__main__":
    analyzer = CORD19Analyzer()
    analyzer.run_full_analysis()