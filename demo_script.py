"""
Demo script for Fashion Recommendation System
Shows complete workflow from setup to recommendations
"""

import pandas as pd
import numpy as np
from fashion_recommendation_engine import FashionRecommendationEngine, BodyTypeClassifier
from data_utils import DataPreparator
import matplotlib.pyplot as plt
import seaborn as sns

def main_demo():
    """Main demonstration of the fashion recommendation system"""

    print("Fashion Recommendation Engine - Complete Demo")
    print("=" * 60)

    # Step 1: Setup and Data Preparation
    print("\n🔧 Step 1: Setting up the system...")

    data_prep = DataPreparator()
    engine = FashionRecommendationEngine()
    body_classifier = BodyTypeClassifier()

    print("✓ System components initialized")

    # Step 2: Load and Prepare Data
    print("\n📊 Step 2: Loading fashion dataset...")

    # Create sample dataset (in real implementation, load from Kaggle or API)
    fashion_data = data_prep.load_fashion_dataset('local')
    user_profiles = data_prep.create_user_profiles(50)

    print(f"✓ Loaded {len(fashion_data)} fashion items")
    print(f"✓ Created {len(user_profiles)} user profiles")

    # Display data sample
    print("\n📋 Sample Fashion Items:")
    display_cols = ['name', 'Item', 'Style', 'Colour', 'Brand', 'Occasion']
    print(fashion_data[display_cols].head())

    print("\n👤 Sample User Profiles:")
    profile_cols = ['user_id', 'body_type', 'bust', 'waist', 'hips', 'preferred_style']
    print(user_profiles[profile_cols].head())

    # Step 3: Train the Model
    print("\n🤖 Step 3: Training the recommendation model...")

    training_metrics = engine.train_model(fashion_data)

    print(f"✓ Model trained with accuracy: {training_metrics['accuracy']:.3f}")
    print(f"✓ Cross-validation score: {training_metrics['cv_mean']:.3f} (±{training_metrics['cv_std']:.3f})")

    # Step 4: Body Type Classification Demo
    print("\n🧍 Step 4: Demonstrating body type classification...")

    example_measurements = [
        {'name': 'Sarah', 'bust': 36, 'waist': 28, 'hips': 38},
        {'name': 'Emma', 'bust': 38, 'waist': 36, 'hips': 37},
        {'name': 'Lisa', 'bust': 34, 'waist': 26, 'hips': 36},
        {'name': 'Anna', 'bust': 35, 'waist': 33, 'hips': 35}
    ]

    for person in example_measurements:
        body_type = body_classifier.classify_body_type(
            person['bust'], person['waist'], person['hips']
        )
        print(f"  {person['name']} (B:{person['bust']}, W:{person['waist']}, H:{person['hips']}) → {body_type}")

    # Step 5: Individual Item Recommendations
    print("\n👗 Step 5: Testing item recommendations...")

    test_items = [
        {
            'name': 'Blue Wrap Dress',
            'Gender': 'Female', 'Item': 'Dress', 'Style': 'Wrap',
            'Colour': 'Blue', 'Occasion': 'Casual', 'Fit': 'Regular',
            'Material': 'Cotton', 'Sleeve': 'Short', 'Length': 'Medium'
        },
        {
            'name': 'Black V-neck Top',
            'Gender': 'Female', 'Item': 'Top', 'Style': 'V-neck',
            'Colour': 'Black', 'Occasion': 'Casual', 'Fit': 'Slim',
            'Material': 'Cotton', 'Sleeve': 'Short', 'Length': 'Medium'
        }
    ]

    for item in test_items:
        for body_type in ['Apple', 'Pear', 'Rectangle', 'Hourglass']:
            prediction = engine.predict_preference(item, body_type)
            print(f"  {item['name']} for {body_type} body:")
            print(f"    Preference: {'👍 Like' if prediction['predicted_preference'] == 1 else '👎 Dislike'} "
                  f"(confidence: {prediction['confidence_score']:.3f})")
            if prediction['body_type_recommendation']:
                print(f"    Styling tip: {prediction['body_type_recommendation']}")

    # Step 6: Complete User Recommendations
    print("\n🎯 Step 6: Generating personalized recommendations...")

    # Select a test user
    test_user = user_profiles.iloc[0]
    print(f"\nUser Profile: {test_user['body_type']} body type")
    print(f"Measurements: B:{test_user['bust']:.0f}, W:{test_user['waist']:.0f}, H:{test_user['hips']:.0f}")
    print(f"Preferred style: {test_user['preferred_style']}")

    # Get recommendations
    user_dict = test_user.to_dict()
    recommendations = engine.get_recommendations(
        user_dict, fashion_data, top_k=10
    )

    if len(recommendations) > 0:
        print(f"\n🌟 Top {len(recommendations)} Recommendations:")
        for i, (_, rec) in enumerate(recommendations.iterrows(), 1):
            print(f"{i:2d}. {rec['item_name']}")
            print(f"     Style: {rec.get('Style', 'N/A')}, Color: {rec.get('Colour', 'N/A')}")
            print(f"     Confidence: {rec['confidence_score']:.3f}")
            if rec['body_type_rec']:
                print(f"     💡 {rec['body_type_rec']}")
            print()
    else:
        print("No recommendations generated (may need more training data)")

    # Step 7: Body Type Styling Guidelines
    print("\n📖 Step 7: Body type styling guidelines...")

    for body_type, guidelines in engine.body_type_styles.items():
        print(f"\n{body_type} Body Type:")
        print(f"  Recommended styles: {', '.join(guidelines['recommended_styles'][:3])}")
        print(f"  Recommended fits: {', '.join(guidelines['recommended_fits'])}")
        print(f"  Best items: {', '.join(guidelines['recommended_items'][:3])}")

    # Step 8: Save Model
    print("\n💾 Step 8: Saving trained model...")

    model_path = 'models/fashion_recommendation_model.pkl'
    engine.save_model(model_path)
    print(f"✓ Model saved to {model_path}")

    print("\n" + "=" * 60)
    print("🎉 Demo completed successfully!")
    print("\nYou can now:")
    print("• Load the saved model with engine.load_model()")
    print("• Add new fashion items to get recommendations")
    print("• Integrate with web applications using Flask/Streamlit")
    print("• Expand with real datasets from Kaggle or fashion APIs")

if __name__ == "__main__":
    main_demo()
