import re
import nltk
from nltk.stem import WordNetLemmatizer

# Setup NLTK dependencies
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

class LemmaTokenizer:
    """
    Custom tokenizer for Scikit-Learn Pipeline.
    Cleans HTML tags/punctuation and reduces words to their lemma.
    """
    def __init__(self):
        self.wnl = WordNetLemmatizer()
        
    def __call__(self, doc):
        # Clean and normalize
        text = str(doc).lower()
        text = re.sub(r'<br />', ' ', text)
        text = re.sub(r'[^\w\s]', '', text)
        
        # Tokenize and lemmatize on the fly
        return [self.wnl.lemmatize(t) for t in text.split()]