import os
import pandas as pd
from sklearn.metrics import accuracy_score
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

VECTORIZED_DATA_PATH = os.getenv("VECTORIZED_DATA_PATH")

test_results_df = pd.read_csv(os.path.join(VECTORIZED_DATA_PATH, 'test_results.csv'))
for pair, df in test_results_df.groupby('Pair'):
    word_unigram_euc_acc = accuracy_score(df['Status'], df['word_unigram_euc_pred'])
    word_unigram_cos_acc = accuracy_score(df['Status'], df['word_unigram_cos_pred'])
    word_unigram_spr_acc = accuracy_score(df['Status'], df['word_unigram_spr_pred'])
    print('word_unigram_euc_acc: ', word_unigram_euc_acc)
    print('word_unigram_cos_acc: ', word_unigram_cos_acc)
    print('word_unigram_spr_acc: ', word_unigram_spr_acc)

    char_4gram_euc_acc = accuracy_score(df['Status'], df['char_4gram_euc_pred'])
    char_4gram_cos_acc = accuracy_score(df['Status'], df['char_4gram_cos_pred'])
    char_4gram_spr_acc = accuracy_score(df['Status'], df['char_4gram_spr_pred'])
    print('char_4gram_euc_acc: ', char_4gram_euc_acc)
    print('char_4gram_cos_acc: ', char_4gram_cos_acc)
    print('char_4gram_spr_acc: ', char_4gram_spr_acc)

    tfidf_euc_acc = accuracy_score(df['Status'], df['tfidf_euc_pred'])
    tfidf_cos_acc = accuracy_score(df['Status'], df['tfidf_cos_pred'])
    tfidf_spr_acc = accuracy_score(df['Status'], df['tfidf_spr_pred'])
    print('tfidf_euc_acc: ', tfidf_euc_acc)
    print('tfidf_cos_acc: ', tfidf_cos_acc)
    print('tfidf_spr_acc: ', tfidf_spr_acc)