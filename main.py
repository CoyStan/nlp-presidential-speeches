import json
from nltk import ngrams
from nltk.tokenize import word_tokenize
from collections import defaultdict

def generate_bigrams(transcript):
    # tokenize the transcript text into words
    words = word_tokenize(transcript)

    # generate 2-grams
    bigrams = list(ngrams(words, 2))

    return bigrams

def build_bigram_model(file_name):
    with open(file_name, 'r') as file:
        data = json.load(file)

    model = defaultdict(list)
    
    for speech in data:
        bigrams = generate_bigrams(speech['transcript'])
        for word1, word2 in bigrams:
            model[word1].append(word2)
            
    return model

# Use the function with your JSON file
bigram_model = build_bigram_model('inputs/presidential-speeches.json')

# Print the model
for word, next_words in bigram_model.items():
    print(word, ":", next_words)
