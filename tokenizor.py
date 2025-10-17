from transformers import AutoTokenizer
tokenizer_bert = AutoTokenizer.from_pretrained("bert-base-uncased")
tokenizer_gpt2 = AutoTokenizer.from_pretrained("gpt2")

text = "I love Hugging Face!"

print("BERT tokens:", tokenizer_bert.tokenize(text))
# Output: ['i', 'love', 'hugging', 'face', '!']

print("GPT-2 tokens:", tokenizer_gpt2.tokenize(text))
# Output: ['I', 'Ġlove', 'ĠHug', 'ging', 'ĠFace', '!']
# (Note: 'Ġ' represents a space in GPT-2's tokenizer)