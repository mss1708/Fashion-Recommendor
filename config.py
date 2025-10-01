"""
Configuration settings for Fashion Recommendation System
"""

import os
from typing import Dict, List

class Config:
    """Main configuration class"""

    # Model Configuration
    MODEL_TYPE = 'MultinomialNB'  # Options: GaussianNB, MultinomialNB, ComplementNB
    ALPHA_SMOOTHING = 1.0  # Laplacian smoothing parameter
    CROSS_VALIDATION_FOLDS = 5
    TEST_SIZE = 0.2
    RANDOM_STATE = 42

    # Body Type Classification Thresholds
    BODY_TYPE_CONFIG = {
        'apple_waist_threshold': 0.9,
        'pear_hip_threshold': 1.05,
        'hourglass_ratio_threshold': 1.25,
        'hourglass_diff_threshold': 1.0
    }

    # Fashion Attributes
    FASHION_ATTRIBUTES = [
        'Gender', 'Item', 'Occasion', 'Style', 'Fit', 
        'Keyword', 'Brand', 'Colour', 'Sleeve', 'Length', 'Material'
    ]

    # Recommendation Settings
    DEFAULT_RECOMMENDATIONS = 5
    MIN_CONFIDENCE_THRESHOLD = 0.6

    # File Paths
    MODEL_SAVE_PATH = 'models/'
    DATA_PATH = 'data/'
    LOG_PATH = 'logs/'

    # Create directories if they don't exist
    for path in [MODEL_SAVE_PATH, DATA_PATH, LOG_PATH]:
        os.makedirs(path, exist_ok=True)

    # Body Type Style Guidelines
    BODY_TYPE_GUIDELINES = {
        'Apple': {
            'description': 'Fuller midsection, narrower hips and shoulders',
            'styling_tips': [
                'Emphasize legs and arms',
                'Choose V-necklines to elongate torso',
                'Opt for empire waist dresses',
                'Avoid tight-fitting tops',
                'Use darker colors on top, lighter on bottom'
            ],
            'recommended_items': ['Tunic tops', 'A-line dresses', 'Bootcut jeans', 'Wide-leg pants'],
            'avoid_items': ['Tight belts', 'Clingy fabrics', 'High necklines']
        },
        'Pear': {
            'description': 'Narrower shoulders and bust, wider hips',
            'styling_tips': [
                'Balance proportions by emphasizing upper body',
                'Choose boat neck or off-shoulder tops',
                'Wear bright colors and patterns on top',
                'Opt for A-line skirts',
                'Use structured shoulders'
            ],
            'recommended_items': ['Statement tops', 'Blazers', 'A-line skirts', 'Straight-leg jeans'],
            'avoid_items': ['Skinny jeans', 'Hip-hugger pants', 'Tight bottoms']
        },
        'Rectangle': {
            'description': 'Similar measurements for bust, waist, and hips',
            'styling_tips': [
                'Create curves with belts and fitted styles',
                'Add volume with ruffles and layers',
                'Use peplum tops to create hip curves',
                'Try color blocking',
                'Experiment with different textures'
            ],
            'recommended_items': ['Wrap dresses', 'Belted jackets', 'Peplum tops', 'Fit-and-flare dresses'],
            'avoid_items': ['Straight-cut dresses', 'Boxy tops', 'Shapeless clothing']
        },
        'Hourglass': {
            'description': 'Balanced bust and hips with defined waist',
            'styling_tips': [
                'Highlight the waist',
                'Choose fitted styles',
                'Wear wrap dresses and tops',
                'Opt for high-waisted bottoms',
                'Avoid hiding your curves'
            ],
            'recommended_items': ['Wrap dresses', 'Fitted blazers', 'Pencil skirts', 'High-waisted jeans'],
            'avoid_items': ['Loose-fitting clothes', 'Drop-waist dresses', 'Baggy tops']
        }
    }

    # Color Recommendations by Skin Tone (Advanced Feature)
    SKIN_TONE_COLORS = {
        'cool': ['Blue', 'Purple', 'Pink', 'Grey', 'Silver', 'White'],
        'warm': ['Orange', 'Yellow', 'Red', 'Brown', 'Gold', 'Cream'],
        'neutral': ['Green', 'Teal', 'Navy', 'Burgundy', 'Black']
    }

    # Occasion-based Recommendations
    OCCASION_GUIDELINES = {
        'Casual': ['Comfortable', 'Relaxed', 'Everyday wear'],
        'Formal': ['Professional', 'Elegant', 'Sophisticated'],
        'Party': ['Trendy', 'Eye-catching', 'Statement pieces'],
        'Sport': ['Athletic', 'Functional', 'Breathable']
    }

class DatabaseConfig:
    """Database configuration for fashion data"""

    # Sample data schema
    FASHION_ITEM_SCHEMA = {
        'id': 'int',
        'name': 'str',
        'category': 'str',
        'subcategory': 'str',
        'brand': 'str',
        'color': 'str',
        'material': 'str',
        'size_range': 'str',
        'price': 'float',
        'rating': 'float',
        'image_url': 'str',
        'description': 'str'
    }

    # User profile schema
    USER_PROFILE_SCHEMA = {
        'user_id': 'int',
        'age': 'int',
        'height': 'float',
        'weight': 'float',
        'bust': 'float',
        'waist': 'float',
        'hips': 'float',
        'body_type': 'str',
        'preferred_style': 'str',
        'preferred_colors': 'list',
        'budget_range': 'str'
    }

class APIConfig:
    """Configuration for external APIs and data sources"""

    # Fashion APIs (examples)
    FASHION_APIS = {
        'polyvore': 'https://api.polyvore.com/',
        'shopstyle': 'https://api.shopstyle.com/',
        'farfetch': 'https://api.farfetch.com/'
    }

    # Rate limiting
    API_RATE_LIMIT = 100  # requests per minute
    REQUEST_TIMEOUT = 30  # seconds

# Environment-specific configurations
class DevelopmentConfig(Config):
    DEBUG = True
    TESTING = False

class ProductionConfig(Config):
    DEBUG = False
    TESTING = False
    MIN_CONFIDENCE_THRESHOLD = 0.8  # Higher threshold for production

class TestingConfig(Config):
    DEBUG = True
    TESTING = True
    CROSS_VALIDATION_FOLDS = 3  # Faster for testing
