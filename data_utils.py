"""
Data preparation utilities for Fashion Recommendation System
"""

import pandas as pd
import numpy as np
import requests
import json
import os
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import LabelEncoder
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreparator:
    """Handles data loading, cleaning, and preprocessing for fashion recommendation"""

    def __init__(self):
        self.label_encoders = {}
        self.data_cache = {}

    def load_fashion_dataset(self, source: str = 'kaggle') -> pd.DataFrame:
        """
        Load fashion dataset from various sources

        Args:
            source (str): Data source ('kaggle', 'local', 'api')

        Returns:
            pd.DataFrame: Loaded fashion dataset
        """
        if source == 'kaggle':
            # Example: Load Fashion Product Images Dataset
            return self._load_kaggle_dataset()
        elif source == 'local':
            return self._load_local_dataset()
        elif source == 'api':
            return self._load_api_dataset()
        else:
            raise ValueError(f"Unknown data source: {source}")

    def _load_kaggle_dataset(self) -> pd.DataFrame:
        """Load dataset from Kaggle (requires kaggle API setup)"""
        try:
            # This would require kaggle API credentials
            # kaggle datasets download -d paramaggarwal/fashion-product-images-dataset
            logger.info("Loading Kaggle fashion dataset...")

            # For demo purposes, create sample data
            return self._create_sample_dataset(5000)

        except Exception as e:
            logger.warning(f"Could not load Kaggle dataset: {e}")
            return self._create_sample_dataset(1000)

    def _load_local_dataset(self, filepath: str = 'data/fashion_data.csv') -> pd.DataFrame:
        """Load dataset from local file"""
        try:
            if os.path.exists(filepath):
                return pd.read_csv(filepath)
            else:
                logger.warning(f"Local file {filepath} not found. Creating sample data.")
                return self._create_sample_dataset(1000)
        except Exception as e:
            logger.error(f"Error loading local dataset: {e}")
            return self._create_sample_dataset(100)

    def _load_api_dataset(self) -> pd.DataFrame:
        """Load dataset from fashion API"""
        # This would integrate with fashion APIs
        logger.info("API dataset loading not implemented. Using sample data.")
        return self._create_sample_dataset(500)

    def _create_sample_dataset(self, n_samples: int) -> pd.DataFrame:
        """Create sample fashion dataset for testing and development"""
        np.random.seed(42)

        # Fashion attributes with realistic values
        categories = ['Tops', 'Bottoms', 'Dresses', 'Outerwear', 'Shoes', 'Accessories']
        subcategories = {
            'Tops': ['T-shirt', 'Blouse', 'Tank Top', 'Sweater', 'Shirt'],
            'Bottoms': ['Jeans', 'Trousers', 'Skirt', 'Shorts', 'Leggings'],
            'Dresses': ['Casual Dress', 'Evening Dress', 'Maxi Dress', 'Mini Dress'],
            'Outerwear': ['Jacket', 'Coat', 'Blazer', 'Cardigan'],
            'Shoes': ['Sneakers', 'Heels', 'Boots', 'Flats'],
            'Accessories': ['Bag', 'Belt', 'Scarf', 'Jewelry']
        }

        brands = ['Zara', 'H&M', 'Uniqlo', 'Gap', 'Mango', 'COS', 'Arket', 'ASOS']
        colors = ['Black', 'White', 'Blue', 'Red', 'Green', 'Grey', 'Pink', 'Yellow', 'Purple', 'Brown']
        materials = ['Cotton', 'Polyester', 'Denim', 'Silk', 'Wool', 'Linen', 'Viscose', 'Leather']
        fits = ['Slim', 'Regular', 'Loose', 'Oversized', 'Fitted']
        occasions = ['Casual', 'Formal', 'Party', 'Sport', 'Work']
        styles = ['Classic', 'Trendy', 'Bohemian', 'Minimalist', 'Vintage', 'Sporty']

        data = []
        for i in range(n_samples):
            category = np.random.choice(categories)
            subcategory = np.random.choice(subcategories[category])

            item = {
                'id': i + 1,
                'name': f"{subcategory} {i+1}",
                'Gender': 'Female',
                'Item': category,
                'subcategory': subcategory,
                'Brand': np.random.choice(brands),
                'Colour': np.random.choice(colors),
                'Material': np.random.choice(materials),
                'Fit': np.random.choice(fits),
                'Occasion': np.random.choice(occasions),
                'Style': np.random.choice(styles),
                'Sleeve': np.random.choice(['Short', 'Long', 'Sleeveless', '3/4']) if category == 'Tops' else 'N/A',
                'Length': np.random.choice(['Short', 'Medium', 'Long']) if category in ['Dresses', 'Bottoms'] else 'N/A',
                'Keyword': np.random.choice(['Casual', 'Elegant', 'Comfortable', 'Trendy']),
                'price': np.round(np.random.uniform(20, 200), 2),
                'rating': np.round(np.random.uniform(3.0, 5.0), 1),
                'body_type': np.random.choice(['Apple', 'Pear', 'Rectangle', 'Hourglass']),
                'liked': np.random.choice([0, 1], p=[0.3, 0.7])  # 70% positive preference
            }

            data.append(item)

        df = pd.DataFrame(data)
        logger.info(f"Created sample dataset with {len(df)} items")
        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess the fashion dataset"""
        logger.info("Cleaning fashion dataset...")

        # Handle missing values
        df = df.fillna('Unknown')

        # Standardize text columns
        text_columns = ['Brand', 'Colour', 'Material', 'Style', 'Occasion']
        for col in text_columns:
            if col in df.columns:
                df[col] = df[col].astype(str).str.title().str.strip()

        # Remove duplicates
        initial_count = len(df)
        df = df.drop_duplicates()
        logger.info(f"Removed {initial_count - len(df)} duplicate records")

        # Validate price ranges
        if 'price' in df.columns:
            df = df[(df['price'] > 0) & (df['price'] <= 1000)]

        # Validate ratings
        if 'rating' in df.columns:
            df = df[(df['rating'] >= 1.0) & (df['rating'] <= 5.0)]

        logger.info(f"Cleaned dataset has {len(df)} records")
        return df

    def encode_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Encode categorical features for machine learning"""
        categorical_columns = ['Gender', 'Item', 'Brand', 'Colour', 'Material', 
                             'Fit', 'Occasion', 'Style', 'Sleeve', 'Length', 'Keyword']

        encoded_df = df.copy()

        for col in categorical_columns:
            if col in df.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    encoded_df[f'{col}_encoded'] = self.label_encoders[col].fit_transform(df[col])
                else:
                    if col in self.label_encoders:
                        try:
                            encoded_df[f'{col}_encoded'] = self.label_encoders[col].transform(df[col])
                        except ValueError:
                            # Handle unseen categories
                            encoded_df[f'{col}_encoded'] = 0

        return encoded_df

    def create_user_profiles(self, n_users: int = 100) -> pd.DataFrame:
        """Create sample user profiles for testing"""
        np.random.seed(42)

        users = []
        for i in range(n_users):
            # Generate realistic body measurements
            height = np.random.normal(165, 8)  # cm
            weight = np.random.normal(60, 10)  # kg

            # Generate measurements based on body type
            body_type = np.random.choice(['Apple', 'Pear', 'Rectangle', 'Hourglass'])

            if body_type == 'Apple':
                bust = np.random.normal(38, 3)
                waist = np.random.normal(36, 3)
                hips = np.random.normal(37, 3)
            elif body_type == 'Pear':
                bust = np.random.normal(34, 3)
                waist = np.random.normal(28, 3)
                hips = np.random.normal(38, 3)
            elif body_type == 'Hourglass':
                bust = np.random.normal(36, 3)
                waist = np.random.normal(26, 3)
                hips = np.random.normal(36, 3)
            else:  # Rectangle
                bust = np.random.normal(35, 3)
                waist = np.random.normal(33, 3)
                hips = np.random.normal(35, 3)

            user = {
                'user_id': i + 1,
                'age': np.random.randint(18, 65),
                'height': max(150, height),
                'weight': max(40, weight),
                'bust': max(28, bust),
                'waist': max(24, waist),
                'hips': max(28, hips),
                'body_type': body_type,
                'preferred_style': np.random.choice(['Classic', 'Trendy', 'Bohemian', 'Minimalist']),
                'preferred_colors': np.random.choice(['Blue', 'Black', 'White', 'Red'], size=2, replace=False).tolist(),
                'budget_range': np.random.choice(['Low', 'Medium', 'High']),
                'lifestyle': np.random.choice(['Professional', 'Student', 'Creative', 'Athletic'])
            }

            users.append(user)

        return pd.DataFrame(users)

    def save_dataset(self, df: pd.DataFrame, filepath: str):
        """Save dataset to file"""
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            df.to_csv(filepath, index=False)
            logger.info(f"Dataset saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving dataset: {e}")

# Utility functions
def calculate_body_measurements_stats(df: pd.DataFrame) -> Dict:
    """Calculate statistics for body measurements"""
    if not all(col in df.columns for col in ['bust', 'waist', 'hips']):
        return {}

    stats = {}
    for measurement in ['bust', 'waist', 'hips']:
        stats[measurement] = {
            'mean': df[measurement].mean(),
            'std': df[measurement].std(),
            'min': df[measurement].min(),
            'max': df[measurement].max(),
            'median': df[measurement].median()
        }

    return stats

def validate_body_measurements(bust: float, waist: float, hips: float) -> bool:
    """Validate if body measurements are realistic"""
    # Basic validation ranges (in inches)
    if not (25 <= bust <= 50):
        return False
    if not (22 <= waist <= 45):
        return False
    if not (28 <= hips <= 50):
        return False

    # Logical constraints
    if waist > bust + 5 or waist > hips + 5:
        return False

    return True

# Example usage
if __name__ == "__main__":
    # Initialize data preparator
    prep = DataPreparator()

    # Load and prepare dataset
    df = prep.load_fashion_dataset('local')
    print(f"Loaded dataset with {len(df)} items")

    # Clean data
    df_clean = prep.clean_data(df)
    print(f"Cleaned dataset has {len(df_clean)} items")

    # Create user profiles
    users = prep.create_user_profiles(50)
    print(f"Created {len(users)} user profiles")

    # Save datasets
    prep.save_dataset(df_clean, 'data/fashion_items.csv')
    prep.save_dataset(users, 'data/user_profiles.csv')

    print("Data preparation completed!")
