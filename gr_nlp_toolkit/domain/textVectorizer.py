import string
from collections import Counter
from torch.utils.data import Dataset
import torch
import torch.nn as nn
import pickle

class TextVectorizer:
    """
    Used to vectorize given text based on a learned vocabulary. 
    It is used by the RBNLM model to encode the text into numbers that can be then fed into the LSTM model.
    After training the vocabulary on a corpus, the resulting encoding is:
    1                         : Padding
    [1 to max_vocab_size+1]   : tokens learnt in the vocab. (This could be smaller than the actual max number provided)
    len(vocab)-1              : [SOS] symbol
    len(vocab)                : OOV tokens

    Attributes:
        vocab (dict): A dictionary mapping tokens to their indices. (token --> index)
        idx2token (list): A list mapping indices to tokens. (idx --> index)
        mode (str): The tokenization mode, either 'word' or 'char'.
    """
    def __init__(self, mode):
        """
        Initializes the TextVectorizer with the specified mode.

        Args:
            mode (str): The tokenization mode, either 'word' or 'char'.
        """
        assert mode in {"word", "char"}
        self.vocab = dict()
        self.idx2token = []
        self.mode = mode

    def build_vocab(self, corpus, max_size=25000):
        """
        Builds the vocabulary from a corpus of sentences. The words get encoded by
        count of appearances in the data.

        Args:
            corpus (str): A list of sentences as strings.
            max_size (int): The max size of words that can be encoded, excluding codes for <s> & OOV tokens.
        """
        pass



    def encode_dataset(self, corpus):
        """
        Takes as input a corpus of sentences, generates source/target training pairs
        and encodes them based on the vocabulary. Then it returns the pairs as tuples of tensors.

        Args:
            corpus (list): Array of sentences in the form of strings.

        Returns:
            dataset (GreekDataset): List of pairs of torch.LongTensor objects
        """
        pass

    def split_sequence(self, sequence):
        """
        Splits a sequence based on the tokenization mode configured, and returns it without indexing it.

        Args:
            sequence (str): The sentence to be split.
        
        Returns:
            sequence (str): The sentence split based on the tokenization mode.
        """
        pass

    def input_tensor(self, sequence):
        """
        Takes a sentence and returns its encoding, based on the vocabulary, to be used for inference.

        Args:
            sequence (String): The sentence to be encoded.

        Returns:
            vectorized_input (torch.LongTensor): Encoded sentence in form of a torch.Longtensor object.
        """
        pass
