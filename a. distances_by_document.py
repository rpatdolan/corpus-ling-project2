import os
import pandas as pd
import gzip
import json
import random
import matplotlib.pyplot as plt
import seaborn as sns
import re
import numpy as np
from matplotlib.pyplot import figure
from collections import defaultdict
from itertools import combinations_with_replacement
from sklearn import feature_extraction
from sklearn.metrics.pairwise import euclidean_distances, cosine_distances
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from dotenv import load_dotenv
from tqdm import tqdm
from statistics import mean

# Load environment variables
load_dotenv()

CHUNKED_DATA_PATH = os.getenv("CHUNKED_DATA_PATH")
VECTORIZED_DATA_PATH = os.getenv("VECTORIZED_DATA_PATH")

# Global seed for all random functions for reproducibility
SEED = 42
random.seed(SEED)

dfs_by_corpus = {}
for file in tqdm(os.listdir(CHUNKED_DATA_PATH), desc='Reading corpora files'):
    with gzip.open(os.path.join(CHUNKED_DATA_PATH, file)) as f:
        holder = []
        documents = f.readlines()
        for doc_line in tqdm(documents, desc=f'Deserializing documents in file: {file}'):
            # Randomly down-sample each corpus at a rate of 1/10 to reduce memory load.
            if random.random() < 0.1:
                deserialized = json.loads(doc_line)
                holder.append((deserialized['url'], deserialized['raw_content']))
        split_fname = file.split('_')
        corpus_name = split_fname[1][0] + split_fname[3][2:4]
        dfs_by_corpus[corpus_name] = pd.DataFrame(holder, columns=['URL', 'Text'])

feature_vectorizer_word_unigram = feature_extraction.text.CountVectorizer(input='content',
    encoding='utf-8',
    decode_error='ignore',
    lowercase=True,
    tokenizer=None,
    ngram_range=(1, 1),
    analyzer='word',
    max_features=5000,
)

feature_vectorizer_char_4gram = feature_extraction.text.CountVectorizer(input='content',
    encoding='utf-8',
    decode_error='ignore',
    lowercase=True,
    tokenizer=None,
    ngram_range=(4, 4),
    analyzer='char_wb',
    max_features=5000,
)

feature_vectorizer_tfidf = feature_extraction.text.TfidfVectorizer(input='content',
    encoding='utf-8',
    decode_error='ignore',
    lowercase=True,
    tokenizer=None,
    ngram_range=(1, 1),
    analyzer='word',
    max_features=5000,
)

# Concatenate all of the down-sampled corpora into a single dataframe
# so that we fit a single vocabulary across all corpora.
all_texts = pd.concat(dfs_by_corpus.values(), ignore_index=True)
print("Length of final vocab: ", len(all_texts))
print("Length h15: ", len(dfs_by_corpus['h15']))
print("Length h19: ", len(dfs_by_corpus['h19']))
print("Length m15: ", len(dfs_by_corpus['m15']))
print("Length m19: ", len(dfs_by_corpus['m19']))

print("Fitting word unigram vectorizer")
feature_vectorizer_word_unigram.fit(all_texts['Text'].values)

print("Fitting character 4-gram vectorizer")
feature_vectorizer_char_4gram.fit(all_texts['Text'].values)

print("Fitting TF-IDF vectorizer")
feature_vectorizer_tfidf.fit(all_texts['Text'].values)

# Delete the full dataframe after fitting the vectorizers to free up memory
del all_texts

unigram_analyzer = feature_vectorizer_word_unigram.build_analyzer()
char_analyzer = feature_vectorizer_char_4gram.build_analyzer()
tfidf_analyzer = feature_vectorizer_tfidf.build_analyzer()

avg_len_h15_wu = mean([len(unigram_analyzer(t)) for t in dfs_by_corpus['h15']['Text'].values])
print('Average tokenized text length, h15, word unigrams', avg_len_h15_wu)

avg_len_h15_c4 = mean([len(char_analyzer(t)) for t in dfs_by_corpus['h15']['Text'].values])
print('Average tokenized text length, h15, char 4-grams', avg_len_h15_c4)

avg_len_h15_tfidf = mean([len(tfidf_analyzer(t)) for t in dfs_by_corpus['h15']['Text'].values])
print('Average tokenized text length, h15, tf-idf unigrams', avg_len_h15_wu)

avg_len_h19_wu = mean([len(unigram_analyzer(t)) for t in dfs_by_corpus['h19']['Text'].values])
print('Average tokenized text length, h19, word unigrams', avg_len_h19_wu)

avg_len_h19_c4 = mean([len(char_analyzer(t)) for t in dfs_by_corpus['h19']['Text'].values])
print('Average tokenized text length, h19, char 4-grams', avg_len_h19_c4)

avg_len_h19_tfidf = mean([len(tfidf_analyzer(t)) for t in dfs_by_corpus['h19']['Text'].values])
print('Average tokenized text length, h19, tf-idf unigrams', avg_len_h19_wu)

avg_len_m15_wu = mean([len(unigram_analyzer(t)) for t in dfs_by_corpus['m15']['Text'].values])
print('Average tokenized text length, m15, word unigrams', avg_len_m15_wu)

avg_len_m15_c4 = mean([len(char_analyzer(t)) for t in dfs_by_corpus['m15']['Text'].values])
print('Average tokenized text length, m15, char 4-grams', avg_len_m15_c4)

avg_len_m15_tfidf = mean([len(tfidf_analyzer(t)) for t in dfs_by_corpus['m15']['Text'].values])
print('Average tokenized text length, m15, tf-idf unigrams', avg_len_m15_wu)

avg_len_m19_wu = mean([len(unigram_analyzer(t)) for t in dfs_by_corpus['m19']['Text'].values])
print('Average tokenized text length, m19, word unigrams', avg_len_m19_wu)

avg_len_m19_c4 = mean([len(char_analyzer(t)) for t in dfs_by_corpus['m19']['Text'].values])
print('Average tokenized text length, m19, char 4-grams', avg_len_m19_c4)

avg_len_m19_tfidf = mean([len(tfidf_analyzer(t)) for t in dfs_by_corpus['m19']['Text'].values])
print('Average tokenized text length, m19, tf-idf unigrams', avg_len_m19_wu)

holder = []
pairs = list(combinations_with_replacement(dfs_by_corpus.keys(), r=2))
seed_offset = 0
sampled_ids_by_corpus = defaultdict(list)
for corpus1, corpus2 in tqdm(pairs, desc='Computing similarities between pairs'):
    seed_offset += 1
    for i in tqdm(range(100), desc='Computing simiarities within pair'):
        # Grab a random document from the corpus, using the iteration counter
        # as a seed for reproducibility
        sample1 = dfs_by_corpus[corpus1].sample(n=1, random_state=i + (seed_offset * 100))
        sampled_ids_by_corpus[corpus1].append(sample1.index[0])
        sample1 = sample1['Text']

        # Here we have to offset the seed here by 10000, otherwise we get the same document
        # being pulled for sample1 and sample2 if they are the same corpus!
        sample2 = dfs_by_corpus[corpus2].sample(n=1, random_state=i + (seed_offset * 100) + 10000)
        sampled_ids_by_corpus[corpus2].append(sample2.index[0])
        sample2 = sample2['Text']

        word_unigram_vectorized1 = feature_vectorizer_word_unigram.transform(sample1.values)
        word_unigram_vectorized2 = feature_vectorizer_word_unigram.transform(sample2.values)
        word_unigram_euc_distance = euclidean_distances(word_unigram_vectorized1, word_unigram_vectorized2)[0][0]
        word_unigram_cos_distance = cosine_distances(word_unigram_vectorized1, word_unigram_vectorized2)[0][0]
        word_unigram_spr_corr = spearmanr(word_unigram_vectorized1.toarray()[0], word_unigram_vectorized2.toarray()[0], nan_policy='raise').statistic

        char_4gram_vectorized1 = feature_vectorizer_char_4gram.transform(sample1.values)
        char_4gram_vectorized2 = feature_vectorizer_char_4gram.transform(sample2.values)
        char_4gram_euc_distance = euclidean_distances(char_4gram_vectorized1, char_4gram_vectorized2)[0][0]
        char_4gram_cos_distance = cosine_distances(char_4gram_vectorized1, char_4gram_vectorized2)[0][0]
        char_4gram_spr_corr = spearmanr(char_4gram_vectorized1.toarray()[0], char_4gram_vectorized2.toarray()[0], nan_policy='raise').statistic

        tfidf_vectorized1 = feature_vectorizer_tfidf.transform(sample1.values)
        tfidf_vectorized2 = feature_vectorizer_tfidf.transform(sample2.values)
        tfidf_euc_distance = euclidean_distances(tfidf_vectorized1, tfidf_vectorized2)[0][0]
        tfidf_cos_distance = cosine_distances(tfidf_vectorized1, tfidf_vectorized2)[0][0]
        tfidf_spr_corr = spearmanr(tfidf_vectorized1.toarray()[0], tfidf_vectorized2.toarray()[0], nan_policy='raise').statistic

        # print('Distance Shape: ', distance.shape)
        # len1 = vectorized_1.getnnz()
        # len2 = vectorized_2.getnnz()
        pair = f"{corpus1}_{corpus2}"
        # abs_len_diff = abs(len1 - len2)

        if corpus1 == corpus2:
            status = 'Same'
        else:
            status = 'Different'

        holder.append((corpus1, corpus2, pair, status, word_unigram_euc_distance, word_unigram_cos_distance, word_unigram_spr_corr, char_4gram_euc_distance, char_4gram_cos_distance, char_4gram_spr_corr, tfidf_euc_distance, tfidf_cos_distance, tfidf_spr_corr))

results_df = pd.DataFrame(holder, columns=['Corpus1', 'Corpus2', 'Pair', 'Status', 'word_unigram_euc_distance', 'word_unigram_cos_distance', 'word_unigram_spr_corr', 'char_4gram_euc_distance', 'char_4gram_cos_distance', 'char_4gram_spr_corr', 'tfidf_euc_distance', 'tfidf_cos_distance', 'tfidf_spr_corr'])
word_unigram_scaler = StandardScaler()
char_4gram_scaler = StandardScaler()
tfidf_scaler = StandardScaler()

results_df.loc[:, 'word_unigram_euc_distance'] = word_unigram_scaler.fit_transform(results_df['word_unigram_euc_distance'].values.reshape(-1, 1))
results_df.loc[:, 'char_4gram_euc_distance'] = char_4gram_scaler.fit_transform(results_df['char_4gram_euc_distance'].values.reshape(-1, 1))
results_df.loc[:, 'tfidf_euc_distance'] = tfidf_scaler.fit_transform(results_df['tfidf_euc_distance'].values.reshape(-1, 1))

results_df.to_csv(os.path.join(VECTORIZED_DATA_PATH, 'results.csv'))

# TEST

means_by_col_by_pair = {}
distance_cols = results_df.columns.to_list()[-9:]
for (corpus1, corpus2), df in results_df.groupby(['Corpus1', 'Corpus2']):
    means_by_col = {}
    for col in distance_cols:
        match(col):
            case 'word_unigram_euc_distance':
                means_by_col[col] = mean(word_unigram_scaler.inverse_transform(results_df[col].values.reshape(-1, 1)).ravel())
            case 'char_4gram_euc_distance':
                means_by_col[col] = mean(char_4gram_scaler.inverse_transform(results_df[col].values.reshape(-1, 1)).ravel())
            case 'tfidf_euc_distance':
                means_by_col[col] = mean(tfidf_scaler.inverse_transform(results_df[col].values.reshape(-1, 1)).ravel())
            case _:
                means_by_col[col] = mean(results_df[col])
    means_by_col_by_pair[(corpus1, corpus2)] = means_by_col

wu_euc_threshold_t1 = mean([means_by_col_by_pair[pair]['word_unigram_euc_distance'] for pair in pairs])
wu_cos_threshold_t1 = mean([means_by_col_by_pair[pair]['word_unigram_cos_distance'] for pair in pairs])
wu_spr_threshold_t1 = mean([means_by_col_by_pair[pair]['word_unigram_spr_corr'] for pair in pairs])

c4_euc_threshold_t1 = mean([means_by_col_by_pair[pair]['char_4gram_euc_distance'] for pair in pairs])
c4_cos_threshold_t1 = mean([means_by_col_by_pair[pair]['char_4gram_cos_distance'] for pair in pairs])
c4_spr_threshold_t1 = mean([means_by_col_by_pair[pair]['char_4gram_spr_corr'] for pair in pairs])

tfidf_euc_threshold_t1 = mean([means_by_col_by_pair[pair]['tfidf_euc_distance'] for pair in pairs])
tfidf_cos_threshold_t1 = mean([means_by_col_by_pair[pair]['tfidf_cos_distance'] for pair in pairs])
tfidf_spr_threshold_t1 = mean([means_by_col_by_pair[pair]['tfidf_spr_corr'] for pair in pairs])

print('Sample: ', sampled_ids_by_corpus['h15'])
filtered_dfs_by_corpus = {corpus: dfs_by_corpus[corpus].drop(index=sampled_ids_by_corpus[corpus]) for corpus in dfs_by_corpus.keys()}

seed_offset = 0
test_holder = []
for corpus1, corpus2 in tqdm(pairs, desc='Computing test similarities between pairs'):
    seed_offset += 1
    for i in tqdm(range(100)):
        # Grab a random document from the corpus, using the iteration counter
        # as a seed for reproducibility
        sample1 = filtered_dfs_by_corpus[corpus1].sample(n=1, random_state=i + (seed_offset * 100))
        sample1 = sample1['Text']

        # Here we have to offset the seed here by 10000, otherwise we get the same document
        # being pulled for sample1 and sample2 if they are the same corpus!
        sample2 = filtered_dfs_by_corpus[corpus2].sample(n=1, random_state=i + (seed_offset * 100) + 10000)
        sample2 = sample2['Text']

        word_unigram_vectorized1 = feature_vectorizer_word_unigram.transform(sample1.values)
        word_unigram_vectorized2 = feature_vectorizer_word_unigram.transform(sample2.values)
        word_unigram_euc_distance = euclidean_distances(word_unigram_vectorized1, word_unigram_vectorized2)[0][0]
        word_unigram_cos_distance = cosine_distances(word_unigram_vectorized1, word_unigram_vectorized2)[0][0]
        word_unigram_spr_corr = spearmanr(word_unigram_vectorized1.toarray()[0], word_unigram_vectorized2.toarray()[0], nan_policy='raise').statistic

        char_4gram_vectorized1 = feature_vectorizer_char_4gram.transform(sample1.values)
        char_4gram_vectorized2 = feature_vectorizer_char_4gram.transform(sample2.values)
        char_4gram_euc_distance = euclidean_distances(char_4gram_vectorized1, char_4gram_vectorized2)[0][0]
        char_4gram_cos_distance = cosine_distances(char_4gram_vectorized1, char_4gram_vectorized2)[0][0]
        char_4gram_spr_corr = spearmanr(char_4gram_vectorized1.toarray()[0], char_4gram_vectorized2.toarray()[0], nan_policy='raise').statistic

        tfidf_vectorized1 = feature_vectorizer_tfidf.transform(sample1.values)
        tfidf_vectorized2 = feature_vectorizer_tfidf.transform(sample2.values)
        tfidf_euc_distance = euclidean_distances(tfidf_vectorized1, tfidf_vectorized2)[0][0]
        tfidf_cos_distance = cosine_distances(tfidf_vectorized1, tfidf_vectorized2)[0][0]
        tfidf_spr_corr = spearmanr(tfidf_vectorized1.toarray()[0], tfidf_vectorized2.toarray()[0], nan_policy='raise').statistic

        if corpus1 == corpus2:
            status = 'Same'
        else:
            status = 'Different'

        if word_unigram_euc_distance < wu_euc_threshold_t1:
            word_unigram_euc_pred = 'Same'
        else:
            word_unigram_euc_pred = 'Different'

        if word_unigram_cos_distance < wu_cos_threshold_t1:
            word_unigram_cos_pred = 'Same'
        else:
            word_unigram_cos_pred = 'Different'

        if word_unigram_spr_corr > wu_spr_threshold_t1:
            word_unigram_spr_pred = 'Same'
        else:
            word_unigram_spr_pred = 'Different'

        if char_4gram_euc_distance < c4_euc_threshold_t1:
            char_4gram_euc_pred = 'Same'
        else:
            char_4gram_euc_pred = 'Different'

        if char_4gram_cos_distance < c4_cos_threshold_t1:
            char_4gram_cos_pred = 'Same'
        else:
            char_4gram_cos_pred = 'Different'

        if char_4gram_spr_corr > c4_spr_threshold_t1:
            char_4gram_spr_pred = 'Same'
        else:
            char_4gram_spr_pred = 'Different'

        if tfidf_euc_distance < tfidf_euc_threshold_t1:
            tfidf_euc_pred = 'Same'
        else:
            tfidf_euc_pred = 'Different'

        if tfidf_cos_distance < tfidf_cos_threshold_t1:
            tfidf_cos_pred = 'Same'
        else:
            tfidf_cos_pred = 'Different'

        if tfidf_spr_corr > tfidf_spr_threshold_t1:
            tfidf_spr_pred = 'Same'
        else:
            tfidf_spr_pred = 'Different'

        test_holder.append((corpus1, corpus2, pair, status, word_unigram_euc_distance, word_unigram_cos_distance, word_unigram_spr_corr, char_4gram_euc_distance, char_4gram_cos_distance, char_4gram_spr_corr, tfidf_euc_distance, tfidf_cos_distance, tfidf_spr_corr, word_unigram_euc_pred, word_unigram_cos_pred, word_unigram_spr_pred, char_4gram_euc_pred, char_4gram_cos_pred, char_4gram_spr_pred, tfidf_euc_pred, tfidf_cos_pred, tfidf_spr_pred))

test_results_df = pd.DataFrame(test_holder, columns=['Corpus1', 'Corpus2', 'Pair', 'Status', 'word_unigram_euc_distance', 'word_unigram_cos_distance', 'word_unigram_spr_corr', 'char_4gram_euc_distance', 'char_4gram_cos_distance', 'char_4gram_spr_corr', 'tfidf_euc_distance', 'tfidf_cos_distance', 'tfidf_spr_corr', 'word_unigram_euc_pred', 'word_unigram_cos_pred', 'word_unigram_spr_pred', 'char_4gram_euc_pred', 'char_4gram_cos_pred', 'char_4gram_spr_pred', 'tfidf_euc_pred', 'tfidf_cos_pred', 'tfidf_spr_pred'])
word_unigram_scaler = StandardScaler()
char_4gram_scaler = StandardScaler()
tfidf_scaler = StandardScaler()

results_df.loc[:, 'word_unigram_euc_distance'] = word_unigram_scaler.fit_transform(test_results_df['word_unigram_euc_distance'].values.reshape(-1, 1))
results_df.loc[:, 'char_4gram_euc_distance'] = char_4gram_scaler.fit_transform(test_results_df['char_4gram_euc_distance'].values.reshape(-1, 1))
results_df.loc[:, 'tfidf_euc_distance'] = tfidf_scaler.fit_transform(test_results_df['tfidf_euc_distance'].values.reshape(-1, 1))

test_results_df.to_csv(os.path.join(VECTORIZED_DATA_PATH, 'test_results.csv'))