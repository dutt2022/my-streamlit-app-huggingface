#uv pip install --upgrade transformers torch sentencepiece accelerate
#uv add transformers torch sentencepiece accelerate
#uv pip install --force-reinstall numpy scipy
#pip install --upgrade transformers accelerate datasets
#uv add --upgrade transformers accelerate datasets

import os

#os.environ["OPENBLAS_NUM_THREADS"] = "1"
#os.environ["OMP_NUM_THREADS"] = "1"
#os.environ["MKL_NUM_THREADS"] = "1"
import streamlit as st
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline
)
import pandas as pd

st.title("BERT Multi-Class Sentiment Classification-type following")
#st.title('hello,time is wonderfully favorbale for picnic')
#st.title('love you but melanclotic moments remian at time foolwed by great strange feelings?',)
model_name = "takedarn/bert-tiny-sst2"
#model_name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
#model_name = "distilbert-base-uncased" 
model_name = "autoevaluate/multi-class-classification"
#model_name='prajjwal1/bert-tiny'
#model_name = "nlptown/bert-base-multilingual-uncased-sentiment"
@st.cache_resource
def load_classifier():
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        low_cpu_mem_usage=False
    )

    model = model.to("cpu")
    model.eval()

    classifier = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=-1
    )
    return classifier

classifier = load_classifier()

st.write("Enter multiple tweets, with one tweet per line. or separated by commas, or separated by multiple spaces.")

text = st.text_area(
    "Enter your tweets here",
    height=200,
    placeholder="I love this product!\nThe service was terrible.\nThe movie was okay."
)

if st.button("Predict Sentiment"):
   

    EACH_TWEET_IN_NEXT_LINE = True 
# =====================================================================

# Clean up raw lines first
  #  clean_tweets = [line.strip() for line in text.splitlines() if line.strip()]

    import re

# 1. Split by newlines (\n), commas (,), or one or more spaces (\s+)
# This covers all your conditions at once
    raw_tweets = re.split(r"[\n,]+|\s{2,}", text)

# 2. Clean up whitespace and filter out any empty strings
    clean_tweets = [tweet.strip() for tweet in raw_tweets if tweet.strip()]

# Control flag
    EACH_TWEET_IN_NEXT_LINE = True  # or False

    if EACH_TWEET_IN_NEXT_LINE:
    # Format A: Each tweet stays as a separate item in the list
            tweets_to_process = clean_tweets
    else  :
    # Format B: All tweets are flattened into a single string separated by commas
        if  ", ".join(clean_tweets) :
            comma_separated_string = ", ".join(clean_tweets) 
            tweets_to_process = [comma_separated_string]
        elif  " ".join(clean_tweets) :
             space_separated_string =  "  ".join(clean_tweets)
        tweets_to_process = [space_separated_string]
    if tweets_to_process:
        with st.spinner("Classifying tweets..."):
            results = classifier(
                tweets_to_process,
                batch_size=16,
                truncation=True
            )

            df = pd.DataFrame({
            "Tweet": tweets_to_process,
            "Sentiment": [r["label"] for r in results],
            "Confidence": [
                round(r["score"] * 100, 2)
                for r in results
            ]
        })

        st.subheader("Sentiment Results")
        st.dataframe(df, use_container_width=True)

        st.download_button(
            "Download Results as CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="sentiment_results.csv",
            mime="text/csv"
            )
    else:
        st.warning("Please enter at least one tweet.")
