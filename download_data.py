"""
Script to download the CORD-19 dataset using KaggleHub.
"""
import kagglehub
import os
import shutil
import pandas as pd

def download_cord19_data():
    """Download the CORD-19 dataset and extract metadata.csv"""
    print("Downloading CORD-19 dataset...")
    
    # Create data directory if it doesn't exist
    if not os.path.exists('data'):
        os.makedirs('data')
    
    try:
        # Download the dataset
        path = kagglehub.dataset_download("allen-institute-for-ai/CORD-19-research-challenge")
        print(f"Dataset downloaded to: {path}")
        
        # Find metadata.csv in the downloaded files
        metadata_path = None
        for root, dirs, files in os.walk(path):
            if 'metadata.csv' in files:
                metadata_path = os.path.join(root, 'metadata.csv')
                break
        
        if metadata_path and os.path.exists(metadata_path):
            # Copy to our data folder
            shutil.copy2(metadata_path, 'data/metadata.csv')
            print("Successfully copied metadata.csv to data folder")
            
            # Verify the file
            try:
                df_sample = pd.read_csv('data/metadata.csv', nrows=5)
                print("File verification successful. Sample data:")
                print(df_sample.head())
                return True
            except Exception as e:
                print(f"Error reading file: {e}")
                return False
        else:
            print("Could not find metadata.csv in the downloaded dataset")
            return False
            
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return False

if __name__ == "__main__":
    success = download_cord19_data()
    if success:
        print("Dataset preparation completed successfully!")
    else:
        print("""
        Failed to download dataset automatically.
        Please manually download metadata.csv from:
        https://www.kaggle.com/allen-institute-for-ai/CORD-19-research-challenge
        and place it in the 'data' folder.
        """)