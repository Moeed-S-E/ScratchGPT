class ByteTokenizer:
    """Universal UTF-8 byte-level tokenizer (vocab_size = 256, zero OOV errors)."""

    def __init__(self):
        self.vocab_size = 256

    def encode(self, text: str) -> list[int]:
        """Convert any UTF-8 string into a list of byte integers in [0, 255]."""
        return list(text.encode("utf-8"))

    def decode(self, tokens: list[int]) -> str:
        """Convert byte integers in [0, 255] back into a UTF-8 string safely."""
        # Clamp or filter values to valid byte range [0, 255]
        valid_bytes = bytes([t for t in tokens if 0 <= t <= 255])
        return valid_bytes.decode("utf-8", errors="replace")