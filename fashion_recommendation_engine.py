# Women's Fashion Recommendation Engine using Naive Bayes Classification
# Complete Implementation Guide with Body Type Integration

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB, MultinomialNB, ComplementNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import CountVectorizer
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
from typing import Dict, List, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

class BodyTypeClassifier:
    """
    Classifies body types based on measurements
    Body Types: Apple, Pear, Rectangle, Hourglass
    """

    def __init__(self):
        self.body_types = ['Apple', 'Pear', 'Rectangle', 'Hourglass']

    def classify_body_type(self, bust: float, waist: float, hips: float) -> str:
        """
        Classify body type based on bust, waist, and hip measurements

        Args:
            bust (float): Bust measurement in inches
            waist (float): Waist measurement in inches  
            hips (float): Hip measurement in inches

        Returns:
            str: Body type classification
        """
        # Calculate ratios
        bust_waist_ratio = bust / waist if waist > 0 else 0
        hip_waist_ratio = hips / waist if waist > 0 else 0
        bust_hip_diff = abs(bust - hips)

        # Classification logic based on fashion industry standards
        if waist >= bust * 0.9 and waist >= hips * 0.9:
            return 'Apple'
        elif hips > bust * 1.05 and hip_waist_ratio > 1.25:
            return 'Pear'  
        elif bust_waist_ratio >= 1.1 and hip_waist_ratio >= 1.1 and bust_hip_diff <= 3:
            return 'Hourglass'
        elif bust_hip_diff <= 2.5:
            return 'Rectangle'
        else:
            return 'Apple'  # fallback


class FashionRecommendationEngine:
    """
    Main class for fashion recommendation using Naive Bayes classification
    Integrates body type analysis with clothing recommendations
    """

    def __init__(self):
        self.naive_bayes_model = MultinomialNB(alpha=1.0)  # Laplacian smoothing
        self.body_classifier = BodyTypeClassifier()
        self.label_encoders = {}
        self.feature_names = []
        self.trained = False

        # Fashion attributes as per research paper
        self.fashion_attributes = [
            'Gender', 'Item', 'Occasion', 'Style', 'Fit', 
            'Keyword', 'Brand', 'Colour', 'Sleeve', 'Length', 'Material'
        ]

        # Body type specific styling recommendations
        self.body_type_styles = {
            'Apple': {
                'recommended_styles': ['V-neck', 'Empire waist', 'A-line', 'Wrap', 'Flowy'],
                'avoid_styles': ['Tight fitted', 'High neck', 'Horizontal stripes'],
                'recommended_fits': ['Loose', 'Oversized', 'Flowy'],
                'recommended_items': ['Tunic', 'Cardigan', 'Bootcut pants', 'Wide leg']
            },
            'Pear': {
                'recommended_styles': ['Boat neck', 'Off-shoulder', 'Statement sleeves', 'A-line'],
                'avoid_styles': ['Skinny', 'Tight bottoms', 'Hip details'],
                'recommended_fits': ['Fitted top', 'Flared bottom'],
                'recommended_items': ['Blazer', 'Statement top', 'Straight jeans', 'A-line skirt']
            },
            'Rectangle': {
                'recommended_styles': ['Belted', 'Peplum', 'Ruffles', 'Layered'],
                'avoid_styles': ['Straight cut', 'Boxy'],
                'recommended_fits': ['Fitted', 'Cinched waist'],
                'recommended_items': ['Wrap dress', 'Belted jacket', 'Fit-and-flare']
            },
            'Hourglass': {
                'recommended_styles': ['Fitted', 'Wrap', 'Bodycon', 'High waist'],
                'avoid_styles': ['Loose', 'Boxy', 'Drop waist'],
                'recommended_fits': ['Tailored', 'Fitted'],
                'recommended_items': ['Wrap dress', 'Pencil skirt', 'Fitted blazer']
            }
        }

    def prepare_data(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare and encode fashion data for training

        Args:
            df (pd.DataFrame): Fashion dataset with attributes and preferences

        Returns:
            Tuple[np.ndarray, np.ndarray]: Encoded features and target labels
        """
        # Create label encoders for categorical variables
        encoded_features = []

        for column in self.fashion_attributes:
            if column in df.columns:
                if column not in self.label_encoders:
                    self.label_encoders[column] = LabelEncoder()
                    encoded_col = self.label_encoders[column].fit_transform(df[column].astype(str))
                else:
                    encoded_col = self.label_encoders[column].transform(df[column].astype(str))

                encoded_features.append(encoded_col)
                self.feature_names.append(column)

        # Add body type as a feature if available
        if 'body_type' in df.columns:
            if 'body_type' not in self.label_encoders:
                self.label_encoders['body_type'] = LabelEncoder()
                encoded_body = self.label_encoders['body_type'].fit_transform(df['body_type'])
            else:
                encoded_body = self.label_encoders['body_type'].transform(df['body_type'])
            encoded_features.append(encoded_body)
            self.feature_names.append('body_type')

        X = np.column_stack(encoded_features)
        y = df['preference'].values if 'preference' in df.columns else df['liked'].values

        return X, y

    def train_model(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Train the Naive Bayes recommendation model

        Args:
            df (pd.DataFrame): Training dataset

        Returns:
            Dict[str, float]: Training metrics
        """
        print("Preparing training data...")
        X, y = self.prepare_data(df)

        # Split data for validation
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print("Training Naive Bayes model...")
        self.naive_bayes_model.fit(X_train, y_train)

        # Validate model
        y_pred = self.naive_bayes_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        # Cross-validation for robust evaluation
        cv_scores = cross_val_score(self.naive_bayes_model, X, y, cv=5)

        self.trained = True

        metrics = {
            'accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'training_samples': len(X_train),
            'test_samples': len(X_test)
        }

        print(f"Model trained successfully!")
        print(f"Accuracy: {accuracy:.3f}")
        print(f"Cross-validation: {cv_scores.mean():.3f} (+/- {cv_scores.std() * 2:.3f})")

        return metrics

    def predict_preference(self, item_attributes: Dict[str, str], 
                         body_type: str = None) -> Dict[str, Union[float, str]]:
        """
        Predict user preference for a clothing item

        Args:
            item_attributes (Dict[str, str]): Clothing item attributes
            body_type (str): User's body type classification

        Returns:
            Dict[str, Union[float, str]]: Prediction results with probability and recommendation
        """
        if not self.trained:
            raise ValueError("Model must be trained before making predictions")

        # Encode item attributes
        encoded_item = []
        for feature in self.feature_names:
            if feature == 'body_type' and body_type:
                encoded_value = self.label_encoders[feature].transform([body_type])[0]
            elif feature in item_attributes:
                try:
                    encoded_value = self.label_encoders[feature].transform([item_attributes[feature]])[0]
                except ValueError:
                    # Handle unseen categories with mode imputation
                    encoded_value = 0  # Default to most common category
            else:
                encoded_value = 0  # Default value for missing attributes

            encoded_item.append(encoded_value)

        # Make prediction
        X_item = np.array(encoded_item).reshape(1, -1)
        preference_probability = self.naive_bayes_model.predict_proba(X_item)[0]
        predicted_preference = self.naive_bayes_model.predict(X_item)[0]

        # Get body type specific recommendations
        body_recommendations = ""
        if body_type and body_type in self.body_type_styles:
            style_info = self.body_type_styles[body_type]
            if item_attributes.get('Style', '').lower() in [s.lower() for s in style_info['recommended_styles']]:
                body_recommendations = f"✓ Great choice for {body_type} body type!"
            elif item_attributes.get('Style', '').lower() in [s.lower() for s in style_info['avoid_styles']]:
                body_recommendations = f"⚠ Consider other styles that complement {body_type} body type better"
            else:
                body_recommendations = f"For {body_type} body type, consider: {', '.join(style_info['recommended_styles'][:3])}"

        return {
            'predicted_preference': int(predicted_preference),
            'preference_probability': float(max(preference_probability)),
            'body_type_recommendation': body_recommendations,
            'confidence_score': float(max(preference_probability))
        }

    def get_recommendations(self, user_profile: Dict[str, Union[str, float]], 
                          clothing_catalog: pd.DataFrame, 
                          top_k: int = 5) -> pd.DataFrame:
        """
        Get top K clothing recommendations for a user

        Args:
            user_profile (Dict): User information including measurements and preferences
            clothing_catalog (pd.DataFrame): Available clothing items
            top_k (int): Number of recommendations to return

        Returns:
            pd.DataFrame: Top recommended items with scores
        """
        # Classify user's body type if measurements provided
        body_type = None
        if all(k in user_profile for k in ['bust', 'waist', 'hips']):
            body_type = self.body_classifier.classify_body_type(
                user_profile['bust'], user_profile['waist'], user_profile['hips']
            )

        recommendations = []

        for idx, item in clothing_catalog.iterrows():
            item_attrs = item.to_dict()

            try:
                prediction = self.predict_preference(item_attrs, body_type)

                recommendation = {
                    'item_id': idx,
                    'item_name': item.get('name', f"Item_{idx}"),
                    'predicted_preference': prediction['predicted_preference'],
                    'confidence_score': prediction['confidence_score'],
                    'body_type_rec': prediction['body_type_recommendation'],
                    'body_type': body_type,
                    **{k: v for k, v in item_attrs.items() if k in self.fashion_attributes}
                }

                recommendations.append(recommendation)

            except Exception as e:
                continue  # Skip items that cause encoding issues

        # Convert to DataFrame and sort by confidence score
        rec_df = pd.DataFrame(recommendations)
        if len(rec_df) > 0:
            rec_df = rec_df.sort_values('confidence_score', ascending=False)
            return rec_df.head(top_k)
        else:
            return pd.DataFrame()

    def save_model(self, filepath: str):
        """Save the trained model and encoders"""
        model_data = {
            'naive_bayes_model': self.naive_bayes_model,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'trained': self.trained,
            'body_type_styles': self.body_type_styles
        }

        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"Model saved to {filepath}")

    def load_model(self, filepath: str):
        """Load a pre-trained model and encoders"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)

        self.naive_bayes_model = model_data['naive_bayes_model']
        self.label_encoders = model_data['label_encoders']
        self.feature_names = model_data['feature_names']
        self.trained = model_data['trained']
        self.body_type_styles = model_data['body_type_styles']

        print(f"Model loaded from {filepath}")

def create_sample_dataset(n_samples: int = 1000) -> pd.DataFrame:
    """
    Create a sample fashion dataset for testing

    Args:
        n_samples (int): Number of samples to generate

    Returns:
        pd.DataFrame: Sample fashion dataset
    """
    np.random.seed(42)

    # Sample data for each attribute
    genders = ['Female']
    items = ['Top', 'Bottom', 'Dress', 'Outerwear', 'Shoes']
    occasions = ['Casual', 'Formal', 'Sport', 'Party']
    styles = ['V-neck', 'Crew neck', 'Wrap', 'A-line', 'Bodycon', 'Straight', 'Flare']
    fits = ['Slim', 'Regular', 'Loose', 'Oversized']
    colors = ['Black', 'White', 'Blue', 'Red', 'Green', 'Grey', 'Pink']
    sleeves = ['Short', 'Long', 'Sleeveless', '3/4']
    lengths = ['Short', 'Medium', 'Long']
    materials = ['Cotton', 'Polyester', 'Denim', 'Silk', 'Wool']
    body_types = ['Apple', 'Pear', 'Rectangle', 'Hourglass']

    # Generate sample data
    data = []
    for i in range(n_samples):
        sample = {
            'Gender': np.random.choice(genders),
            'Item': np.random.choice(items),
            'Occasion': np.random.choice(occasions),
            'Style': np.random.choice(styles),
            'Fit': np.random.choice(fits),
            'Keyword': np.random.choice(styles),  # Simplified
            'Brand': f'Brand_{np.random.randint(1, 11)}',
            'Colour': np.random.choice(colors),
            'Sleeve': np.random.choice(sleeves),
            'Length': np.random.choice(lengths),
            'Material': np.random.choice(materials),
            'body_type': np.random.choice(body_types),
            'name': f'Fashion_Item_{i}',
            'liked': np.random.choice([0, 1], p=[0.3, 0.7])  # 70% liked
        }

        # Add some logic to preferences based on body type
        body_type = sample['body_type']
        if body_type == 'Apple' and sample['Style'] in ['V-neck', 'Wrap']:
            sample['liked'] = 1 if np.random.random() > 0.2 else 0
        elif body_type == 'Pear' and sample['Item'] == 'Top' and sample['Style'] in ['Boat neck']:
            sample['liked'] = 1 if np.random.random() > 0.1 else 0

        data.append(sample)

    return pd.DataFrame(data)

# Example usage and testing
if __name__ == "__main__":
    print("Fashion Recommendation Engine - Implementation Example")
    print("=" * 60)

    # Create sample dataset
    print("\n1. Creating sample dataset...")
    dataset = create_sample_dataset(1000)
    print(f"Dataset created with {len(dataset)} samples")
    print(f"Columns: {list(dataset.columns)}")

    # Initialize recommendation engine
    print("\n2. Initializing recommendation engine...")
    engine = FashionRecommendationEngine()

    # Train the model
    print("\n3. Training the model...")
    metrics = engine.train_model(dataset)
    print(f"Training completed with accuracy: {metrics['accuracy']:.3f}")

    # Test body type classification
    print("\n4. Testing body type classification...")
    measurements = {'bust': 36, 'waist': 28, 'hips': 38}
    body_type = engine.body_classifier.classify_body_type(**measurements)
    print(f"Body type for measurements {measurements}: {body_type}")

    # Test recommendation
    print("\n5. Testing item recommendation...")
    test_item = {
        'Gender': 'Female',
        'Item': 'Dress',
        'Occasion': 'Casual',
        'Style': 'Wrap',
        'Fit': 'Regular',
        'Colour': 'Blue',
        'Sleeve': 'Short',
        'Length': 'Medium',
        'Material': 'Cotton'
    }

    prediction = engine.predict_preference(test_item, body_type)
    print(f"Recommendation for {test_item}:")
    print(f"- Predicted preference: {prediction['predicted_preference']}")
    print(f"- Confidence: {prediction['confidence_score']:.3f}")
    print(f"- Body type recommendation: {prediction['body_type_recommendation']}")

    # Get top recommendations
    print("\n6. Getting top 5 recommendations...")
    user_profile = {
        'bust': 34, 'waist': 26, 'hips': 36,
        'preferred_occasion': 'Casual',
        'preferred_colors': ['Blue', 'Black', 'White']
    }

    catalog = dataset.sample(50)  # Sample catalog
    recommendations = engine.get_recommendations(user_profile, catalog, top_k=5)

    if len(recommendations) > 0:
        print(f"Top 5 recommendations:")
        for idx, rec in recommendations.head().iterrows():
            print(f"- {rec['item_name']}: {rec['confidence_score']:.3f} confidence")
            print(f"  Style: {rec.get('Style', 'N/A')}, Color: {rec.get('Colour', 'N/A')}")
            if rec['body_type_rec']:
                print(f"  {rec['body_type_rec']}")

    print("\n7. Implementation example completed successfully!")
