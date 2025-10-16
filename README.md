Flipkart Review Sentiment Analysis

Files:

- `flipkart.csv` - dataset of product reviews and ratings (already in repo)
- `flipkart_sentiment_analysis.ipynb` - analysis notebook: EDA, preprocessing, hypothesis tests, baseline models
- `requirements.txt` - Python dependencies

How to run:

1. Create a virtual environment and install dependencies: pip install -r requirements.txt
2. Open `flipkart_sentiment_analysis.ipynb` in Jupyter and run cells.

Implementation done:

- Implemented preprocessing pipeline (cleaning, lemmatization)
- Trained baseline classifiers (LogisticRegression, SVM) using TF-IDF
  
Next step:
- Try deep learning models (LSTM) or transformers (fine-tune) for improved accuracy
- Build a simple web app to classify new reviews
