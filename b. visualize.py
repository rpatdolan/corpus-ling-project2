import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.pyplot import figure
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

VECTORIZED_DATA_PATH = os.getenv("VECTORIZED_DATA_PATH")

results_df = pd.read_csv(os.path.join(VECTORIZED_DATA_PATH, 'results.csv'))

titles_by_col = {
    'word_unigram_euc_distance': 'Standardized Euclidean Distance by Corpus Pair, Word Unigrams',
    'word_unigram_cos_distance': 'Cosine Distance by Corpus Pair, Word Unigrams',
    'word_unigram_spr_corr': 'Spearman Rank Coefficient by Corpus Pair, Word Unigrams',
    'char_4gram_euc_distance': 'Standardized Euclidean Distance by Corpus Pair, Character 4-grams',
    'char_4gram_cos_distance': 'Cosine Distance by Corpus Pair, Character 4-grams',
    'char_4gram_spr_corr': 'Spearman Rank Coefficient by Corpus Pair, Character 4-grams',
    'tfidf_euc_distance': 'Standarized Euclidean Distance by Corpus Pair, TF-IDF Word Unigrams',
    'tfidf_cos_distance': 'Cosine Distance by Corpus Pair, TF-IDF Word Unigrams',
    'tfidf_spr_corr': 'Spearman Rank Coefficient by Corpus Pair, TF-IDF Word Unigrams'
}

distance_cols = [col for col in results_df.columns.tolist() if 'word' in col or 'tfidf' in col or 'char' in col]

for col in distance_cols:
    figure(figsize=(10, 5))
    title = titles_by_col[col]
    plt.title(title)
    plt.ylim(-3, 3)
    ax = sns.stripplot(data=results_df, x='Pair', y=col, hue='Status', jitter=True)
    plt.savefig(f'{col}_lim.png')
    plt.clf()

    figure(figsize=(10, 5))
    title = titles_by_col[col]
    plt.title(title)
    plt.ylim(-3, 3)
    ax = sns.violinplot(data=results_df, x='Pair', y=col, hue='Status')
    plt.savefig(f'{col}_vio_lim.png')
    plt.clf()