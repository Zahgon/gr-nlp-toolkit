from typing import List


class Token:
    """
    Token class which represents a word/token
    """

    def __init__(self, subwords: List[str]):
        """
            Create a Token object setting possible parameters other than the text as None

            Keyword arguments:
            subwords: A list with the token's subwords
        """

        # the text
        self._text = ""

        # the subwords
        self._subwords = subwords

        # the ids
        self._ids = []

        # Named Entity Recognition parameters
        # the named entity
        self._ner = None

        # Part of Speech Tagging parameters
        # the universal pos tag
        self._upos = None
        # the universal morphological features
        self._feats = {}

        # Dependency Parsing parameters
        # the dependant word index in the sentence
        self._head = None
        # the label of the relation between the specific word and the dependant one
        self._deprel = None

    @property
    def text(self):
        """
        The text
        """
        pass

    @text.setter
    def text(self, value):
        pass

    @property
    def subwords(self):
        """
        A list with Token's subwords
        """
        pass

    @subwords.setter
    def subwords(self, value):
        pass

    @property
    def ids(self):
        pass

    @ids.setter
    def ids(self, value):
        pass

    @property
    def ner(self):
        """
        The Named Entity
        """
        pass

    @ner.setter
    def ner(self, value):
        pass

    @property
    def upos(self):
        """
        The universal pos tag
        """
        pass

    @upos.setter
    def upos(self, value):
        pass

    @property
    def feats(self):
        """
        The universal morphological features
        """
        pass

    @feats.setter
    def feats(self, value):
        pass

    @property
    def head(self):
        """
        The dependant word index in the sentence
        """
        pass

    @head.setter
    def head(self, value):
        pass

    @property
    def deprel(self):
        """
        The label of the relation between the specific word and the dependant one
        """
        pass

    @deprel.setter
    def deprel(self, value):
        pass
