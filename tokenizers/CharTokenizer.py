# I will put my character tokenizer in this

class CharTokenizer:

    def __init__(self, filename:str=None):
        """Initializes the CharTokenizer, loads in a built tokenizer if already made.

        Args:
            filename (str, optional): The file to load the tokenizer from. Defaults to None.
        """
        self.stoi = {}
        self.itos = {}
        self.vocab_size = 0
        pass

    def build(self, text: str):
        """Builds the tokenizer from the provided text.

        Args:
            text (str): Text to build tokenizer from.
        """
        characters = sorted(list(set(text)))
        for idx in range(len(characters)):
            self.stoi[characters[idx]] = idx 
            self.itos[idx] = characters[idx]
        self.vocab_size = len(self.stoi)

    def encode(self, text: str) -> list:
        """Converts text to its tokenized IDs.

        Args:
            text (str): Text to convert.

        Raises:
            KeyError: Raised if text has a character that is not tokenized.

        Returns:
            list: Tokenized character IDs for the text.
        """
        return [self.stoi[c] for c in text]

    def decode(self, ids: list) -> str:
        """Converts a list of tokenized IDs to its text.

        Args:
            ids (list): Tokenized IDs to convert.

        Raises:
            KeyError: Raised if the tokenized IDs do not match a character.

        Returns:
            str: Character corresponding to the tokenized ID.
        """
        return ''.join([self.itos[id] for id in ids])


