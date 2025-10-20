import os
import gzip
import json
from tqdm import tqdm
from pathlib import Path
from ast import literal_eval
from multiprocessing import Pool
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# This is the path to the raw .gz dumps
RAW_DATA_PATH = os.getenv("RAW_DATA_PATH")

# This is the path where the chunked (i.e., document-delimited) output will go
CHUNKED_DATA_PATH = os.getenv("CHUNKED_DATA_PATH")

# Reference: https://gist.github.com/Phil1108/e1821fec6eb746edc8e04ef5f76d23f1
# This function is taken from the corpus maintainers and is the recommended
# procedure for splitting the corpus dumps, which are exported as a single line,
# into a document-delimited format.
# 
# Crucially, this also filters the corpus: if the document is found to have a language score
# of less than 0.98, then it is filtered out from the resulting file. This aims to both
# ensure that the data is primarily linguistic, as well as that the data is primarily German text.
def process_file(file_name: str):
    with gzip.open(os.path.join(RAW_DATA_PATH, file_name), 'rt', encoding='utf-8') as f:
        a = f.readline()

    print("File read complete, splitting into lines.")
    a = a.split("{'url'")

    print("Appending beginning of url tag back onto each item")
    a = [("{'url'" + item) for item in a]

    b = []
    for item in tqdm(a):
        try:
            evaluated_item = literal_eval(item)
            # This filters out anything with a language score of 0.98 or less,
            # which can be a quite significant amount (seems to be around 20% per sub-corpus)
            if evaluated_item['language_score'] > 0.98:
                b.append(evaluated_item)
        except Exception as e:
            pass
    
    with gzip.open(os.path.join(CHUNKED_DATA_PATH, f"{file_name}_filtered.gz"), 'wt') as file_new:
        for part in tqdm(b):
            file_new.write(json.dumps(part) + '\n')


def main():
    RAW_DATA_PATH = Path(RAW_DATA_PATH)
    files = files = [f.name for f in RAW_DATA_PATH.iterdir() if f.is_file()]
    with Pool(processes=8) as pool:  # Adjust the number of workers as needed
        list(pool.imap(process_file, files))

if __name__ == '__main__':
    main()