import string
from collections import Counter
from torch.utils.data import Dataset
import torch
import torch.nn as nn

class TextVectorizer:
    """
    Used to vectorize given text based on a learned vocabulary.
    After training the vocabulary on a corpus, the resulting encoding is:
    1                         : Padding
    [1 to max_vocab_size+1]   : tokens learnt in the vocab. (This could be smaller than the actual max number provided)
    len(vocab)-1              : [SOS] symbol
    len(vocab)                : OOV tokens
    """
    def __init__(self, mode):
        """
        vocab: dictionary (token --> index)
        idx2token: list (idx --> index)
        :param mode:
        """
        assert mode in {"word", "char"}
        self.vocab = dict()
        self.idx2token = []
        self.mode = mode

    def build_vocab(self, corpus, max_size=25000):
        """
        Builds the vocabulary from a corpus of sentences. The words get encoded by
        count of appearances in the data.
        :param corpus: A list of sentences as strings.
        :param max_size: The max size of words that can be encoded, excluding codes for <s> & OOV tokens.
        """
        pass


    def encode_dataset(self, corpus):
        """
        Takes as input a corpus of sentences, generates source/target training pairs
        and encodes them based on the vocabulary. Then it returns the pairs as tuples of tensors.
        :param corpus: Array of sentences in the form of strings.
        :return: list of pairs of torch.LongTensor objects
        """
        pass

    def split_sequence(self, sequence):
        """
        Splits a sequence based on the tokenization mode configured, and returns it without indexing it.
        """
        pass

    def input_tensor(self, sequence):
        """
        Takes a sentence and returns its encoding, based on the vocabulary, to be used for inference.
        :param sequence: (String) The sentence to be encoded.
        :return: Encoded sentence in form of a torch.Longtensor object.
        """
        pass


class GreekDataset(Dataset):

    def __init__(self, source_vecs, target_vecs):
        """
        Gets two arrays of source and target vectors and outputs a Dataset object of those arrays
        :param source_vecs: array of source vectors
        :param target_vecs: array of target vectors
        """
        self.n_samples = source_vecs.size(0)
        self.x_data = source_vecs
        self.y_data = target_vecs


    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.n_samples