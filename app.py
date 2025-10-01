import streamlit as st
import pandas as pd
from fashion_recommendation_engine import FashionRecommendationEngine, BodyTypeClassifier
from data_utils import DataPreparator

# Initialize recommendation engine and body classifier
engine = FashionRecommendationEngine()
body_classifier = BodyTypeClassifier()

# Load or prepare dataset
@st.cache_data
def load_data():
    preparator = DataPreparator()
    fashion_data = preparator.load_fashion_dataset('local')
    return fashion_data

fashion_data = load_data()

st.title("Women's Fashion Recommendation System")
st.write("Personalized fashion recommendations based on your body type and preferences.")

# User input: body measurements
st.header("Enter Your Body Measurements (in inches)")
bust = st.number_input("Bust", min_value=20.0, max_value=60.0, value=36.0)
waist = st.number_input("Waist", min_value=15.0, max_value=50.0, value=28.0)
hips = st.number_input("Hips", min_value=20.0, max_value=60.0, value=38.0)

# Classify user's body type
if bust and waist and hips:
    user_body_type = body_classifier.classify_body_type(bust, waist, hips)
    st.write(f"**Your body type is:** {user_body_type}")

    # Display styling tips
    if user_body_type in engine.body_type_styles:
        st.subheader("Styling Tips for Your Body Type")
        tips = engine.body_type_styles[user_body_type]['recommended_styles']
        fits = engine.body_type_styles[user_body_type]['recommended_fits']
        items = engine.body_type_styles[user_body_type]['recommended_items']
        st.write("- Recommended Styles:", ", ".join(tips))
        st.write("- Recommended Fits:", ", ".join(fits))
        st.write("- Recommended Items:", ", ".join(items))

# User preferences
st.header("Your Fashion Preferences")
occasion = st.selectbox("Occasion", options=['Casual', 'Formal', 'Party', 'Sport'])
preferred_color = st.selectbox("Preferred Color", options=['Black', 'White', 'Blue', 'Red', 'Green', 'Pink', 'Purple', 'Grey'])
style = st.selectbox("Style", options=['Classic', 'Trendy', 'Bohemian', 'Minimalist'])
fit = st.selectbox("Fit", options=['Slim', 'Regular', 'Loose', 'Oversized', 'Fitted'])

# Button to get recommendations
if st.button("Get Recommendations"):
    # Filter data to match preferences
    catalog = fashion_data[
        (fashion_data['Occasion'] == occasion) &
        (fashion_data['Colour'] == preferred_color) &
        (fashion_data['Style'] == style) &
        (fashion_data['Fit'] == fit)
    ]

    if catalog.empty:
        st.warning("No items match your preferences exactly. Showing broader recommendations.")
        catalog = fashion_data

    # Prepare user profile dictionary required by engine
    user_profile = {'bust': bust, 'waist': waist, 'hips': hips}

    # Get top 5 recommendations
    recommendations = engine.get_recommendations(user_profile, catalog, top_k=5)

    if recommendations.empty:
        st.info("No recommendations available based on the current data.")
    else:
        st.subheader("Recommended Fashion Items for You")
        for idx, row in recommendations.iterrows():
            st.markdown(f"### {row.get('item_name', 'Unknown Item')}")
            st.write(f"Style: {row.get('Style', 'N/A')}, Color: {row.get('Colour', 'N/A')}")
            st.write(f"Confidence Score: {row['confidence_score']:.2f}")
            body_rec = row.get('body_type_rec', None)
            if body_rec:
                st.write(f"**Tip:** {body_rec}")
            st.write("---")

