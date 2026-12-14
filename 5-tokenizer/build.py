import tiktoken

# cl100k_base = GPT-4 tokenizer | o200k_base = GPT-4o tokenizer
enc = tiktoken.get_encoding("cl100k_base")

samples = {
    "English": "How many r's are in strawberry?",
    "Hindi": "स्ट्रॉबेरी में कितने 'r' हैं?",
    "Code": "def count_r(word: str) -> int:\n    return word.count('r')",
    "JSON": '{"fruit": "strawberry", "count": 3, "valid": true}',
    "Emoji": "🍓🍓🍓👨‍👩‍👧‍👦",
}

for label, text in samples.items():
    tokens = enc.encode(text)
    pieces = [enc.decode_single_token_bytes(t) for t in tokens]
    print(f"{label:8} | chars: {len(text):2} | tokens: {len(tokens):2} | {pieces}")