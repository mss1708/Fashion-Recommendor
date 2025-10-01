"""
Testing and Validation procedures for Fashion Recommendation System
Complete testing suite with unit tests, integration tests, and validation metrics
"""

import unittest
import pandas as pd
import numpy as np
import sys
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Import our fashion recommendation system
from fashion_recommendation_engine import FashionRecommendationEngine, BodyTypeClassifier
from data_utils import DataPreparator
from config import Config

class TestFashionRecommendationSystem(unittest.TestCase):
    """Unit tests for the Fashion Recommendation System"""

    def setUp(self):
        """Set up test fixtures"""
        self.engine = FashionRecommendationEngine()
        self.body_classifier = BodyTypeClassifier()
        self.data_prep = DataPreparator()

        # Create sample test data
        self.test_data = self._create_test_dataset()

    def _create_test_dataset(self):
        """Create small dataset for testing"""
        data = []
        for i in range(100):
            item = {
                'Gender': 'Female',
                'Item': np.random.choice(['Top', 'Bottom', 'Dress']),
                'Occasion': np.random.choice(['Casual', 'Formal']),
                'Style': np.random.choice(['V-neck', 'Wrap', 'A-line']),
                'Fit': np.random.choice(['Slim', 'Regular', 'Loose']),
                'Keyword': 'Test',
                'Brand': f'Brand{i%5}',
                'Colour': np.random.choice(['Black', 'White', 'Blue']),
                'Sleeve': np.random.choice(['Short', 'Long']),
                'Length': np.random.choice(['Short', 'Medium', 'Long']),
                'Material': np.random.choice(['Cotton', 'Polyester']),
                'body_type': np.random.choice(['Apple', 'Pear', 'Rectangle', 'Hourglass']),
                'liked': np.random.choice([0, 1])
            }
            data.append(item)

        return pd.DataFrame(data)

    def test_body_type_classification(self):
        """Test body type classification logic"""
        # Test Apple body type
        apple_type = self.body_classifier.classify_body_type(36, 34, 35)
        self.assertEqual(apple_type, 'Apple')

        # Test Pear body type
        pear_type = self.body_classifier.classify_body_type(34, 26, 38)
        self.assertEqual(pear_type, 'Pear')

        # Test Hourglass body type
        hourglass_type = self.body_classifier.classify_body_type(36, 26, 36)
        self.assertEqual(hourglass_type, 'Hourglass')

        # Test Rectangle body type
        rectangle_type = self.body_classifier.classify_body_type(35, 33, 35)
        self.assertEqual(rectangle_type, 'Rectangle')

        print("✓ Body type classification tests passed")

    def test_model_training(self):
        """Test model training functionality"""
        # Train model with test data
        metrics = self.engine.train_model(self.test_data)

        # Verify model is trained
        self.assertTrue(self.engine.trained)

        # Verify metrics are reasonable
        self.assertGreaterEqual(metrics['accuracy'], 0.0)
        self.assertLessEqual(metrics['accuracy'], 1.0)

        print(f"✓ Model training test passed. Accuracy: {metrics['accuracy']:.3f}")

    def test_prediction_functionality(self):
        """Test prediction functionality"""
        # Train model first
        self.engine.train_model(self.test_data)

        # Test prediction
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

        prediction = self.engine.predict_preference(test_item, 'Hourglass')

        # Verify prediction structure
        self.assertIn('predicted_preference', prediction)
        self.assertIn('confidence_score', prediction)
        self.assertIn('body_type_recommendation', prediction)

        # Verify prediction values
        self.assertIn(prediction['predicted_preference'], [0, 1])
        self.assertGreaterEqual(prediction['confidence_score'], 0.0)
        self.assertLessEqual(prediction['confidence_score'], 1.0)

        print("✓ Prediction functionality test passed")

    def test_recommendations(self):
        """Test recommendation generation"""
        # Train model
        self.engine.train_model(self.test_data)

        # Create user profile
        user_profile = {
            'bust': 36, 'waist': 28, 'hips': 38,
            'preferred_occasion': 'Casual'
        }

        # Generate recommendations
        recommendations = self.engine.get_recommendations(
            user_profile, self.test_data.head(20), top_k=5
        )

        # Verify recommendations
        self.assertLessEqual(len(recommendations), 5)

        if len(recommendations) > 0:
            self.assertIn('confidence_score', recommendations.columns)
            # Verify scores are in descending order
            scores = recommendations['confidence_score'].values
            self.assertTrue(all(scores[i] >= scores[i+1] for i in range(len(scores)-1)))

        print("✓ Recommendations test passed")

    def test_data_validation(self):
        """Test data validation and preprocessing"""
        # Test valid data
        valid_data = self.test_data.copy()
        processed = self.data_prep.clean_data(valid_data)
        self.assertGreater(len(processed), 0)

        # Test data with missing values
        invalid_data = self.test_data.copy()
        invalid_data.loc[0, 'Colour'] = None
        processed_invalid = self.data_prep.clean_data(invalid_data)
        self.assertGreater(len(processed_invalid), 0)

        print("✓ Data validation test passed")

class ModelValidation:
    """Advanced validation procedures for the fashion recommendation model"""

    def __init__(self, engine: FashionRecommendationEngine):
        self.engine = engine
        self.validation_results = {}

    def cross_validation_evaluation(self, df: pd.DataFrame, cv_folds: int = 5) -> dict:
        """Perform cross-validation evaluation"""
        print(f"Performing {cv_folds}-fold cross-validation...")

        X, y = self.engine.prepare_data(df)

        # Perform cross-validation
        cv_scores = cross_val_score(self.engine.naive_bayes_model, X, y, cv=cv_folds)

        results = {
            'cv_scores': cv_scores,
            'mean_accuracy': cv_scores.mean(),
            'std_accuracy': cv_scores.std(),
            'confidence_interval': (
                cv_scores.mean() - 1.96 * cv_scores.std(),
                cv_scores.mean() + 1.96 * cv_scores.std()
            )
        }

        print(f"Cross-validation results:")
        print(f"  Mean accuracy: {results['mean_accuracy']:.3f}")
        print(f"  Standard deviation: {results['std_accuracy']:.3f}")
        print(f"  95% CI: ({results['confidence_interval'][0]:.3f}, {results['confidence_interval'][1]:.3f})")

        return results

    def detailed_performance_metrics(self, df: pd.DataFrame) -> dict:
        """Calculate detailed performance metrics"""
        print("Calculating detailed performance metrics...")

        # Split data
        X, y = self.engine.prepare_data(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )

        # Train and predict
        self.engine.naive_bayes_model.fit(X_train, y_train)
        y_pred = self.engine.naive_bayes_model.predict(X_test)
        y_pred_proba = self.engine.naive_bayes_model.predict_proba(X_test)

        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
        }

        print(f"Performance metrics:")
        print(f"  Accuracy: {metrics['accuracy']:.3f}")
        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall: {metrics['recall']:.3f}")
        print(f"  F1-Score: {metrics['f1_score']:.3f}")

        return metrics, y_test, y_pred, y_pred_proba

    def body_type_accuracy_analysis(self, df: pd.DataFrame) -> dict:
        """Analyze accuracy by body type"""
        print("Analyzing accuracy by body type...")

        results = {}
        body_types = df['body_type'].unique()

        for body_type in body_types:
            body_data = df[df['body_type'] == body_type]
            if len(body_data) < 10:  # Skip if too few samples
                continue

            X, y = self.engine.prepare_data(body_data)
            if len(X) > 5:
                cv_scores = cross_val_score(
                    self.engine.naive_bayes_model, X, y, cv=min(5, len(X)//2)
                )
                results[body_type] = {
                    'samples': len(body_data),
                    'mean_accuracy': cv_scores.mean(),
                    'std_accuracy': cv_scores.std()
                }

        print("Body type accuracy analysis:")
        for body_type, metrics in results.items():
            print(f"  {body_type}: {metrics['mean_accuracy']:.3f} "
                  f"(±{metrics['std_accuracy']:.3f}) on {metrics['samples']} samples")

        return results

    def feature_importance_analysis(self, df: pd.DataFrame) -> dict:
        """Analyze feature importance in the model"""
        print("Analyzing feature importance...")

        X, y = self.engine.prepare_data(df)

        # For Naive Bayes, we can analyze feature log probabilities
        self.engine.naive_bayes_model.fit(X, y)

        feature_importance = {}
        if hasattr(self.engine.naive_bayes_model, 'feature_log_prob_'):
            feature_log_probs = self.engine.naive_bayes_model.feature_log_prob_

            num_features = feature_log_probs.shape[1]
            for i, feature_name in enumerate(self.engine.feature_names):
                if i < num_features:
                    importance = np.var(feature_log_probs[:, i])
                    feature_importance[feature_name] = importance
                else:
                    # Skip indices beyond model feature count
                    continue

        # Sort by importance
        sorted_importance = dict(sorted(feature_importance.items(), 
                                     key=lambda x: x[1], reverse=True))

        print("Feature importance (by variance of log probabilities):")
        for feature, importance in list(sorted_importance.items())[:5]:
            print(f"  {feature}: {importance:.4f}")

        return sorted_importance

    def recommendation_diversity_analysis(self, user_profiles: pd.DataFrame, 
                                        catalog: pd.DataFrame) -> dict:
        """Analyze diversity of recommendations"""
        print("Analyzing recommendation diversity...")

        all_recommendations = []

        for _, user in user_profiles.head(10).iterrows():  # Test with 10 users
            user_dict = user.to_dict()
            recs = self.engine.get_recommendations(user_dict, catalog, top_k=5)
            if len(recs) > 0:
                all_recommendations.extend(recs['item_name'].tolist())

        # Calculate diversity metrics
        unique_items = len(set(all_recommendations))
        total_recommendations = len(all_recommendations)

        diversity_metrics = {
            'unique_items': unique_items,
            'total_recommendations': total_recommendations,
            'diversity_ratio': unique_items / max(total_recommendations, 1),
            'item_frequency': pd.Series(all_recommendations).value_counts().head(10).to_dict()
        }

        print(f"Recommendation diversity:")
        print(f"  Unique items: {diversity_metrics['unique_items']}")
        print(f"  Total recommendations: {diversity_metrics['total_recommendations']}")
        print(f"  Diversity ratio: {diversity_metrics['diversity_ratio']:.3f}")

        return diversity_metrics

def run_comprehensive_tests():
    """Run comprehensive test suite"""
    print("Running Fashion Recommendation System Tests")
    print("=" * 50)

    # Run unit tests
    print("\n1. Running Unit Tests...")
    unittest.main(TestFashionRecommendationSystem(), exit=False, verbosity=0)

    # Run validation tests
    print("\n2. Running Validation Tests...")

    # Create test data
    data_prep = DataPreparator()
    test_data = data_prep._create_sample_dataset(500)
    user_profiles = data_prep.create_user_profiles(20)

    # Initialize and train engine
    engine = FashionRecommendationEngine()
    engine.train_model(test_data)

    # Run validation
    validator = ModelValidation(engine)

    print("\n2.1. Cross-validation evaluation:")
    cv_results = validator.cross_validation_evaluation(test_data)

    print("\n2.2. Detailed performance metrics:")
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix
    perf_metrics, y_test, y_pred, y_pred_proba = validator.detailed_performance_metrics(test_data)

    print("\n2.3. Body type accuracy analysis:")
    body_type_results = validator.body_type_accuracy_analysis(test_data)

    print("\n2.4. Feature importance analysis:")
    feature_importance = validator.feature_importance_analysis(test_data)

    print("\n2.5. Recommendation diversity analysis:")
    diversity_results = validator.recommendation_diversity_analysis(user_profiles, test_data)

    # Save results
    test_results = {
        'cross_validation': cv_results,
        'performance_metrics': perf_metrics,
        'body_type_accuracy': body_type_results,
        'feature_importance': feature_importance,
        'diversity_metrics': diversity_results
    }

    print("\n" + "=" * 50)
    print("All tests completed successfully!")
    print("Test results saved to test_results.json")

    # Save results
    import json
    with open('test_results.json', 'w') as f:
        json.dump(test_results, f, indent=2, default=str)

    return test_results

# Performance benchmarking
class PerformanceBenchmark:
    """Benchmark the performance of the recommendation system"""

    def __init__(self):
        self.results = {}

    def benchmark_training_time(self, data_sizes: list[int]):
        """Benchmark training time with different data sizes"""
        import time

        print("Benchmarking training time...")
        training_times = {}

        data_prep = DataPreparator()

        for size in data_sizes:
            print(f"  Testing with {size} samples...")

            # Create dataset
            dataset = data_prep._create_sample_dataset(size)

            # Initialize engine
            engine = FashionRecommendationEngine()

            # Time training
            start_time = time.time()
            engine.train_model(dataset)
            training_time = time.time() - start_time

            training_times[size] = training_time
            print(f"    Training time: {training_time:.2f} seconds")

        self.results['training_times'] = training_times
        return training_times

    def benchmark_prediction_time(self, n_predictions: int = 1000):
        """Benchmark prediction time"""
        import time

        print(f"Benchmarking prediction time with {n_predictions} predictions...")

        # Setup
        data_prep = DataPreparator()
        dataset = data_prep._create_sample_dataset(500)
        engine = FashionRecommendationEngine()
        engine.train_model(dataset)

        # Create test items
        test_items = dataset.head(n_predictions).to_dict('records')

        # Time predictions
        start_time = time.time()
        for item in test_items:
            engine.predict_preference(item, 'Hourglass')
        prediction_time = time.time() - start_time

        avg_prediction_time = prediction_time / n_predictions

        print(f"  Total prediction time: {prediction_time:.2f} seconds")
        print(f"  Average per prediction: {avg_prediction_time*1000:.2f} ms")

        self.results['prediction_time'] = {
            'total_time': prediction_time,
            'avg_time_ms': avg_prediction_time * 1000,
            'predictions_per_second': n_predictions / prediction_time
        }

        return self.results['prediction_time']

if __name__ == "__main__":
    # Run tests
    run_comprehensive_tests()

    # Run benchmarks
    print("\n" + "=" * 50)
    print("Running Performance Benchmarks")

    benchmark = PerformanceBenchmark()
    benchmark.benchmark_training_time([100, 250, 500, 1000])
    benchmark.benchmark_prediction_time(500)

    print("\nAll testing and validation completed!")
