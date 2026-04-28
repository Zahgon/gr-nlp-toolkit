import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from gr_nlp_toolkit.configs.dictionary_tables import greeklish_to_greek_intonated

class LSTM_LangModel(nn.Module):
    """ 
    LSTM-based language model

    Attributes:
        hidden_size (int): The size of the hidden layer
        embed (nn.Embedding): The embedding layer
        lstm (nn.LSTM): The LSTM layer
        dense (nn.Linear): The dense layer
        dropout (nn.Dropout): The dropout layer
    """
    def __init__(self, input_size, embed_size, hidden_size, output_size):
        """
        Initializes the LSTM_LangModel with the specified parameters.

        Args:
            input_size (int): The size of the input layer
            embed_size (int): The size of the embedding layer
            hidden_size (int): The size of the hidden layer
            output_size (int): The size of the output layer
        """
        super(LSTM_LangModel, self).__init__()
        self.hidden_size = hidden_size

        self.embed = nn.Embedding(input_size, embed_size, padding_idx=0)
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.dense = nn.Linear(hidden_size, output_size)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, h0=None, c0=None):
        """
        Forward pass of the LSTM_LangModel

        Args:
            x (Tensor): The input tensor
            h0 (Tensor): The initial hidden state
            c0 (Tensor): The initial cell state
        
        Returns:
            output (Tensor): The output tensor
            h (Tensor): The hidden state
            c (Tensor): The cell state
        
        """
        pass


class State():
    """
    Container class for the attributes of each candidate replacement.

    Attributes:
        translated (list): List of tokens already translated to the desired language.
        remaining (str): The remaining sentence to be translated.
        out (tensor): The last output of the LSTM for that particular state. Contains
                    logits that will become probabilities with the application of a softmax.
        hidden (tuple): Contains the hidden states of the candidate.
        score (float): The score given to the translation based on the language model.
    """

    def __init__(self, translated, remaining, out, hidden, score):

        """
        Initializes the State object with the specified parameters.

        Args:
            translated (list): List of tokens already translated to the desired language.
            remaining (str): The remaining sentence to be translated.
            out (tensor): The last output of the LSTM for that particular state. Contains
                    logits that will become probabilities with the application of a softmax.
            hidden (tuple): Contains the hidden states of the candidate.
            score (float): The score given to the translation based on the language model.
        """
        self.translated = translated
        self.remaining = remaining
        self.hidden = hidden
        self.output = out
        self.score = score

    def __eq__(self, other):
        """
        Equality operator, needed for eliminating duplicate states.
        """
        if isinstance(other, State):
            if (self.translated == other.translated and
                    self.remaining == other.remaining and
                    self.score == other.score):
                return True

        return False

class LanguageModel:
    """
    Language model for Greeklish to Greek conversion.

    Attributes:
        vectorizer (TextVectorizer): The vectorizer used to convert tokens to indices.
        model (LSTM_LangModel): The language model used for translation.
        device (str): The device to run the model on.
        softmax (nn.LogSoftmax): The log version of the softmax function.
    """

    def __init__(self, vectorizer, model, device='cpu'):
        """
        Initializes the LanguageModel with the specified parameters.

        Args:
            vectorizer: (TextVectorizer) The vectorizer used to convert tokens to indices.
            model: (LSTM_LangModel) The language model used for translation.
            device: (str) The device to run the model on.
        """
        self.vectorizer = vectorizer
        self.model = model
        self.mode = vectorizer.mode
        self.device = torch.device(device)
        self.model.to(self.device)

        # Use the log version of Softmax to sum scores instead of multiplying them and avoid decay.
        self.softmax = nn.LogSoftmax(dim=1)

    def load_model(self, path):
        """
        Load a pre-trained model as a state dictionary.

        Args:
            path (str): The path to the pre-trained model.
        """
        pass

    def translate(self, sentences, beams):
        """
        Takes a list of sentences and translates them.

        Args:
            sentences: (list) Sentences you want to translate
            beams: (int) The number of parameters

        Returns:
         translated_sentences: (list) Translated sentences

        """
        pass

    def get_candidates(self, state):
        """
        Get the next candidates for the translation.

        Args:
            state (State): The current state of the translation.
        
        Returns:
            candidates (list): A list of the next candidates for the translation.

        """
        pass
