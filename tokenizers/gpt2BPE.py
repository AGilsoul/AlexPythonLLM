import tiktoken

class GPT2BPE:

    def __init__(self):
        """Initializes the GPT2 BPE tokenizer, loads in a built tokenizer if already made.

        """

        self.enc = tiktoken.get_encoding('gpt2')
        self.vocab_size = self.enc.n_vocab
        self.eot = self.enc.eot_token
        pass

    def encode(self, text: str) -> list:
        """Converts text to its tokenized IDs.

        Args:
            text (str): Text to convert.

        Raises:
            KeyError: Raised if text has a character that is not tokenized.

        Returns:
            list: Tokenized character IDs for the text.
        """
        return self.enc.encode_ordinary(text)

    def decode(self, ids: list) -> str:
        """Converts a list of tokenized IDs to its text.

        Args:
            ids (list): Tokenized IDs to convert.

        Raises:
            KeyError: Raised if the tokenized IDs do not match a character.

        Returns:
            str: Character corresponding to the tokenized ID.
        """
        return self.enc.decode(ids)

