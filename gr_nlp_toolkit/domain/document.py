

class Document:
    """
    Document class that represents an annotated text
    """

    def __init__(self, text: str):
        """
        Create a Document object setting possible parameters other than the text as None

        Args:
            text: The text of the document
        """
        self._text = text

        self._input_ids = None
        self._token_mask = None

        self._tokens = None

        self._dataloader = None

        self._subword2word = None


    @property
    def text(self):
        """
        Return the original text of the document
        """
        pass

    @text.setter
    def text(self, value):
        pass


    @property
    def tokens(self):
        """
        A list of Tokens containing the tokens of the text as well as token level annotations
        """
        pass

    @tokens.setter
    def tokens(self, value):
        pass


    @property
    def input_ids(self):
        """
         A tensor of shape [1,mseq] containing the input ids created with the BERT tokenizer
        """
        pass

    @input_ids.setter
    def input_ids(self, value):
        pass


    @property
    def token_mask(self):
        """
        A tensor of shape [1,mseq] containing zeros at the positions of the input_ids tensor that map to subword tokens that are non first subword tokens
        """
        pass

    @token_mask.setter
    def token_mask(self, value):
        pass


    @property
    def dataloader(self):
        pass

    
    @dataloader.setter
    def dataloader(self, value):
        pass

    @property
    def subword2word(self):
        """
        A mapping for each subword to the word
        """
        pass

    @subword2word.setter
    def subword2word(self, value):
        pass
