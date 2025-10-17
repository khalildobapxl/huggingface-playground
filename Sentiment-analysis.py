from transformers import pipeline

# Load the sentiment analysis pipeline
classifier = pipeline("sentiment-analysis", 
                      model="distilbert-base-uncased-finetuned-sst-2-english",
                      top_k=None)  # ← This gives all class scores

result = classifier("I love Hugging Face, But sometimes it can be challenging. So, I hate it")

# Print all scores as percentages
for score_dict in result[0]:  # result[0] because input is a single sentence
    label = score_dict['label']
    confidence = score_dict['score']
    print(f"{label}: {confidence:.2%}")