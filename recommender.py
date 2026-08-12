import os
import pickle
import sys
import time
import types

import numpy as np
import pandas as pd
import requests
import streamlit as st
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

start_time = time.time()

DATA_URL = (
    "https://www.dropbox.com/scl/fi/rsr2nsdx3ec4o8cb428oc/"
    "recipes_reviews_streamlit_10_pandas2.pkl"
    "?rlkey=ese06oxh4vszncodev0mofzfc&dl=1"
)
LOCAL_FILE = "recipes_reviews_streamlit_10_pandas2.pkl"
EMBED_MODEL = "text-embedding-ada-002"  # must match the stored ada_embeddings column


# pandas 2.0 removed pandas.core.indexes.numeric. The pickle was written under
# pandas 1.x and still references that path, so alias it to the modern Index.
_shim = types.ModuleType("pandas.core.indexes.numeric")
_shim.Int64Index = pd.Index
_shim.Float64Index = pd.Index
_shim.UInt64Index = pd.Index
_shim.NumericIndex = pd.Index
sys.modules["pandas.core.indexes.numeric"] = _shim


# ---------------------------------------------------------------- API client
def get_client():
    key = None
    try:
        key = st.secrets["OPENAI_API_KEY"]
    except Exception:
        key = os.environ.get("OPENAI_API_KEY")
    if not key:
        st.error(
            "No OpenAI API key found. Add OPENAI_API_KEY to .streamlit/secrets.toml "
            "or set it as an environment variable."
        )
        st.stop()
    return OpenAI(api_key=key)


client = get_client()


# ---------------------------------------------------------------- header
if os.path.exists("header.png"):
    st.image("header.png", use_container_width=True)

st.title("DeepChef")
st.subheader("A Modern Recipe Recommender")

st.write(
    "👨‍🍳 **DeepChef** is a recommender system created in 2023 by "
    "[Amir Kiani](https://linkedin.com/in/amirh-kiani), as a capstone project for the BrainStation Data Science Bootcamp "
    "that uses user prompts consisting of ingredients, recipe instructions and even themes, "
    "and retrieves recipes from food.com that are most similar to the prompt. "
    "This app uses OpenAI's semantic embedding models on the text data of a sample of "
    "recipes scraped from [food.com](https://food.com). Learn more about DeepChef, "
    "its motivations, limitations and code at its "
    "[GitHub repository](https://github.com/amirkiaml/DeepChef-BSTN-Capstone)."
)

with st.expander("Sample Prompts"):
    st.write("There are various ways you can use DeepChef. For example ...")
    st.write("1. Banana muffin")
    st.write("2. Chicken burger sauce onion")
    st.write(
        "3. A delicious and healthy dish featuring grilled salmon fillets served with "
        "roasted asparagus."
    )
    st.write(
        "4. A simple and refreshing salad made with fresh tomatoes, mozzarella cheese, "
        "basil leaves, and a drizzle of balsamic glaze or olive oil."
    )
    st.write(
        "5. A speedy, savory Thai beef basil stir fry that's just a bit spicy. "
        "Five ingredients, a few minutes and a hot skillet. Two classic family favorites, "
        "pizza and tacos, come together in an easy weeknight meal. A perfectly soft bun, "
        "juicy ground beef seasoned well, plenty of cheese, caramelized onions and a "
        "really good secret sauce."
    )


# ---------------------------------------------------------------- data loading
@st.cache_data(persist=True, show_spinner="Loading the recipe corpus...")
def load_data():
    if not os.path.exists(LOCAL_FILE):
        with requests.get(DATA_URL, stream=True, timeout=120) as response:
            response.raise_for_status()
            with open(LOCAL_FILE, "wb") as f:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    f.write(chunk)

    # A Dropbox error or preview page would be small HTML, not a multi-MB pickle
    if os.path.getsize(LOCAL_FILE) < 1_000_000:
        os.remove(LOCAL_FILE)
        raise RuntimeError(
            "The download did not return the pickle file. Check that the Dropbox "
            "share link is still valid and ends in dl=1."
        )

    with open(LOCAL_FILE, "rb") as f:
        return pickle.load(f)


@st.cache_data(persist=True, show_spinner="Preparing the embedding matrix...")
def build_embedding_matrix(embeddings_series):
    """Stack stored embeddings into one L2-normalized matrix so similarity is a dot product."""
    matrix = np.vstack([np.asarray(e, dtype=np.float32) for e in embeddings_series])
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


try:
    df = load_data()
except Exception as exc:
    st.error(f"Could not load the recipe data: {exc}")
    st.stop()

embedding_matrix = build_embedding_matrix(df["ada_embeddings"])


# ---------------------------------------------------------------- embeddings
@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
def get_embedding(text, model=EMBED_MODEL):
    text = text.replace("\n", " ")
    response = client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding


def most_similar_recipes(user_input, frame, matrix, top_n=5):
    query = np.asarray(get_embedding(user_input), dtype=np.float32)
    norm = np.linalg.norm(query)
    if norm == 0:
        norm = 1.0
    query = query / norm

    similarities = matrix @ query
    top_idx = np.argsort(similarities)[::-1][:top_n]

    result = frame.iloc[top_idx].copy()
    result["SimilarityRate"] = similarities[top_idx]
    return result


# ---------------------------------------------------------------- display
def recipe_info(frame, row_num):
    st.subheader(f"{frame['Name'].iloc[row_num]}")

    images = frame["Images"].iloc[row_num]
    if images is not None and len(images) > 0:
        try:
            st.image(images[0], caption=frame["Name"].iloc[row_num],
                     use_container_width=True)
        except Exception:
            pass

    st.write(
        f"{frame['Description'].iloc[row_num]}. "
        f"[Link to recipe]({frame['url'].iloc[row_num]})."
    )

    with st.expander("Ingredients"):
        servings = int(frame["RecipeServings"].iloc[row_num])
        noun = "person" if servings == 1 else "people"
        st.warning(f"**This recipe serves {servings} {noun}.**")
        for quant, item in zip(frame["ingred_quants"].iloc[row_num],
                               frame["ingred_items"].iloc[row_num]):
            st.write(f"{quant} {item}")

    with st.expander("Nutritional Facts"):
        nut_facts = int(frame["RecipeServings"].iloc[row_num])
        noun = "person" if nut_facts == 1 else "people"
        st.warning(
            f"**These nutritional facts are for the recipe serving {nut_facts} {noun}.**"
        )
        st.write(f"Calories: {frame['Calories'].iloc[row_num]} KCal")
        st.write(f"Fat Content: {frame['FatContent'].iloc[row_num]} gr")
        st.write(f"Saturated Fat Content: {frame['SaturatedFatContent'].iloc[row_num]} gr")
        st.write(f"Cholesterol Content: {frame['CholesterolContent'].iloc[row_num]} mg")
        st.write(f"Sodium Content: {frame['SodiumContent'].iloc[row_num]} mg")
        st.write(f"Carbohydrate Content: {frame['CarbohydrateContent'].iloc[row_num]} gr")
        st.write(f"Fiber Content: {frame['FiberContent'].iloc[row_num]} gr")
        st.write(f"Sugar Content: {frame['SugarContent'].iloc[row_num]} gr")
        st.write(f"Protein Content: {frame['ProteinContent'].iloc[row_num]} gr")

    with st.expander("Instructions"):
        for i, line in enumerate(frame["RecipeInstructions"].iloc[row_num]):
            st.write(f"{i + 1}: {line}")

    with st.expander("Reviews"):
        review_count = int(frame["ReviewCount"].iloc[row_num])
        rating = int(frame["CorrectAggregatedRating"].iloc[row_num])
        reviews = frame["Review"].iloc[row_num]
        if review_count == 1:
            st.warning(f"Based on {review_count} review, this recipe is rated {rating}/5.")
            st.write("**Review:**")
            if reviews is not None and len(reviews) > 0:
                st.write(reviews[0])
        else:
            st.warning(f"Based on {review_count} reviews, this recipe is rated {rating}/5.")
            st.write("**Some reviews:**")
            if reviews is not None:
                for i, line in enumerate(reviews):
                    st.write(f"{i + 1}: {line}")


# ---------------------------------------------------------------- interaction
user_input = st.text_area("🥑🥕What are you craving?🥑🥕", height=200)
button = st.button("Submit", key="submit_button", type="primary")

if button:
    if not user_input.strip():
        st.warning("Please enter something you're craving first.")
    else:
        with st.spinner("Finding your recipes..."):
            try:
                top_5 = most_similar_recipes(user_input, df, embedding_matrix)
            except Exception as exc:
                st.error(f"Could not get recommendations: {exc}")
                st.stop()

        for i in range(len(top_5)):
            recipe_info(top_5, i)

        st.toast("Enjoy!", icon="😍")

        duration = time.time() - start_time
        st.write(f"Time spent: {duration:.2f} seconds, i.e., {(duration / 60):.2f} minutes")
