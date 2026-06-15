
# NLP Sentiment Analysis and Text Classification

## Project Overview

This project aims to automatically classify customer sentiment (positive/negative) from movie review text. Manual review of customer feedback is time-consuming and expensive. By automating this process, businesses can gain immediate, actionable insights into customer satisfaction, brand perception, and areas for product/service improvement.

### Objectives:

*   Clean and preprocess raw text data.
*   Perform Exploratory Data Analysis (EDA) on text patterns.
*   Build TF-IDF features for machine learning models.
*   Train and evaluate traditional machine learning models (Logistic Regression, Naive Bayes, Random Forest).
*   Evaluate a transformer-based NLP model (BERT).
*   Analyze model performance, interpret decisions, and identify areas for improvement.

## Dataset Overview

The dataset used is the IMDB movie review dataset, consisting of 50,000 movie reviews, equally balanced between positive and negative sentiments. Each review is a piece of text, and the corresponding sentiment label indicates whether the review is positive or negative.

## Setup and Installation

To run this project, you will need to set up a Python environment and install the required libraries. It is recommended to use `pip`.

1.  **Clone the repository:**
    ```bash
    git clone <your-repo-link>
    cd "NLP Sentiment Analysis"
    ```
2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Key Visualizations

### Sentiment Distribution
An initial check confirmed the dataset has a balanced distribution of positive and negative reviews, ensuring no model bias towards one class.

![Sentiment Distribution](/content/drive/MyDrive/NLP Sentiment Analysis/plots/sentiment_distribution.png)

### Review Length Distribution
Most reviews fall within a typical length range, with some longer, more detailed reviews. This insight helps in understanding text characteristics and potential feature engineering.

![Review Length Distribution](/content/drive/MyDrive/NLP Sentiment Analysis/plots/review_length_distribution.png)

### t-SNE Visualization of Reviews
This 2D visualization of TF-IDF features, reduced using t-SNE, helps assess how well positive and negative sentiments are separated in the feature space.

![t-SNE Visualization of Reviews](/content/drive/MyDrive/NLP Sentiment Analysis/plots/tsne_visualization.png)

### Model Comparison
Comparison of accuracy for Logistic Regression, Naive Bayes, and Random Forest models, highlighting Logistic Regression as the top performer among traditional ML approaches.

![Model Comparison](/content/drive/MyDrive/NLP Sentiment Analysis/plots/model_comparison.png)

### Confusion Matrix for Logistic Regression
Detailed breakdown of correct and incorrect classifications for the Logistic Regression model, showing its robust performance with relatively low false positives and negatives.

![Logistic Regression Confusion Matrix](/content/drive/MyDrive/NLP Sentiment Analysis/plots/confusion_matrix.png)

### SHAP Summary Plot
Visualizes the impact of individual words (features) on the Logistic Regression model's sentiment predictions, showing which terms drive positive or negative classifications.

![SHAP Summary Plot](/content/drive/MyDrive/NLP Sentiment Analysis/plots/shap_summary.png)

## Key Insights

*   **Effective Preprocessing:** Text cleaning (lowercasing, HTML/punctuation/number removal, stopword removal, lemmatization) was crucial for model performance.
*   **Logistic Regression's Strength:** Achieved the highest accuracy (89.07%) among traditional ML models, demonstrating strong interpretability through feature coefficients and SHAP values.
*   **Contextual Understanding with Transformers:** While evaluated on a sample with 80.9% accuracy, transformer models like DistilBERT offer superior contextual understanding for nuanced sentiment, even though full fine-tuning would likely yield higher results and provide a competitive edge.
*   **Actionable Insights:** Important words and n-gram analysis directly revealed key sentiment drivers, providing actionable insights for product and service improvements.
*   **Error Analysis:** Highlighted challenges such as ambiguous language and mixed sentiment, guiding future model refinement.

## Repository Structure

```
NLP Sentiment Analysis/
├── plots/                  # Contains all generated visualization plots
│   ├── sentiment_distribution.png
│   ├── review_length_distribution.png
│   ├── common_words.png
│   ├── positive_wordcloud.png
│   ├── negative_wordcloud.png
│   ├── ngram_analysis.png
│   ├── tsne_visualization.png
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   ├── important_words.png
│   └── shap_summary.png
├── IMDB Dataset.csv        # The raw dataset
├── README.md               # This project README file
├── requirements.txt        # List of Python dependencies
└── .gitignore              # Specifies intentionally untracked files to ignore
```

## Author

Desire

## License

This project is licensed under the MIT License - see the LICENSE file for details.
