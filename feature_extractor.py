import re
import sys
import os
import math
import string
import json
import spacy
from typing import List
from collections import Counter
from nltk import pos_tag as pos_tagger
from nltk.tokenize import word_tokenize
from tqdm import tqdm

plank_hovy_path = r'twitter_mbti-master/src'
if plank_hovy_path not in sys.path:
    sys.path.append(plank_hovy_path)
import sys

from features import Featurizer

class Feature_Extractor:
    MBTI_TYPES = [
        "INTJ", "INTP", "ENTJ", "ENTP",
        "INFJ", "INFP", "ENFJ", "ENFP",
        "ISTJ", "ISFJ", "ESTJ", "ESFJ",
        "ISTP", "ISFP", "ESTP", "ESFP"
    ]
    E_WORDS = {
        "development", "developments",
        "financial", "financially",
        "different",
        "implement",
        "discussion", "discussions",
        "personal",
        "solution",
        "responsible",
        "opportunity",
        "operation", "operations",
        "decision",
        "clear", "clearer",
        "need", "needs",
        "commitment",
        "concept", "concepts",
        "monitor", "monitored", "monitoring",
        "progress",
        "practical"
    }
    I_WORDS = {
        "focus", "focused",
        "determine", "determines",
        "basis",
        "purpose",
        "fact"
    }
    S_WORDS = {
        "opportunity",
        "determine", "determines",
        "purpose"
    }
    N_WORDS = {
        "resource", "resources", "resourced",
        "data",
        "future",
        "discussion", "discussions",
        "plan", "plans",
        "think", "thinking",
        "focus", "focused",
        "basis",
        "operation", "operations",
        "decision",
        "clear", "clearer",
        "need", "needs",
        "commitment",
        "fact",
        "concept", "concepts",
        "monitor", "monitored", "monitoring",
        "progress",
        "practical"
    }
    J_WORDS = {
        "implement",
        "ensure",
        "determine",
        "responsible",
        "commitment",
        "plan",
        "planned",
        "planning",
        "results",
        "must",
        "should",
        "decide",
        "decision",
        "organize",
        "schedule",
        "deadline",
        "goal",
        "target"
    }
    P_WORDS = {
        "maybe",
        "could",
        "sometimes",
        "explore",
        "exploring",
        "discussion",
        "discuss",
        "consider",
        "considering",
        "opportunity",
        "different",
        "possible",
        "perhaps",
        "might",
        "experiment",
        "try",
        "curious"
    }
###############################################################################################################
    def extract_pos_nltk(documents) -> List[str]:
        all_documents_pos = []
        
        for text in documents:
            tokens = word_tokenize(text)
            tagged_words = pos_tagger(tokens)
        
            pos_tags_for_one_document = []
        
            for word in tagged_words:
                pos_tag = word[1]
                pos_tags_for_one_document.append(pos_tag)
        
            all_documents_pos.append(pos_tags_for_one_document)
        
        return all_documents_pos
###############################################################################################################
    def extract_pos_tweetnlp(documents):
        """
        Extracts high-quality POS tags natively using local spaCy pipelines.
        Bypasses broken downloads, missing repositories, and old Java dependencies.
        """
        # Load the local core pipeline
        nlp = spacy.load("en_core_web_sm")
        
        all_documents_pos = []
    
        # Map spaCy's native tokens directly back to your downstream tracking tags
        tag_map = {
            "PROPN": "^",   # Proper Noun (Matches CMU's '^')
            "VERB": "V",    # Verb
            "NOUN": "N",    # Noun
            "PRON": "O",    # Pronoun
            "ADJ": "A",     # Adjective
            "ADV": "R",     # Adverb
            "DET": "D",     # Determiner
            "ADP": "P",     # Preposition
            "NUM": "$",     # Cardinal Number
            "PUNCT": ","    # Punctuation
        }
    
        for doc in tqdm(documents, desc="Extracting Native POS tags"):
            clean_text = str(doc).replace("\n", " ").strip()
            
            if not clean_text:
                all_documents_pos.append([])
                continue
                
            try:
                # Parse text safely offline
                parsed_doc = nlp(clean_text)
                
                # Map tag notations seamlessly
                pos_tags_for_one_document = [
                    tag_map.get(token.pos_, "N") for token in parsed_doc
                ]
                
                all_documents_pos.append(pos_tags_for_one_document)
                
            except Exception as e:
                print(f"ERROR processing document: {e}")
                all_documents_pos.append([])
    
        return all_documents_pos
###############################################################################################################
    def axis_lexicon_features(text, left_words, right_words, prefix):
        """
        Generic lexicon feature extractor for any MBTI axis.
    
        Example:
            EI: left_words=E_WORDS, right_words=I_WORDS, prefix="ei"
            JP: left_words=J_WORDS, right_words=P_WORDS, prefix="jp"
    
        left_words:
            words for the first class, e.g. E or J
    
        right_words:
            words for the second class, e.g. I or P
        """
    
        tokens = re.findall(r"\w+", str(text).lower())
    
        left_count = sum(t in left_words for t in tokens)
        right_count = sum(t in right_words for t in tokens)
    
        total = len(tokens)
    
        return {
            f"{prefix}_left_words": left_count,
            f"{prefix}_right_words": right_count,
    
            f"{prefix}_left_ratio": left_count / (total + 1),
            f"{prefix}_right_ratio": right_count / (total + 1),
    
            f"{prefix}_left_right_ratio": (left_count + 1) / (right_count + 1),
    
            f"{prefix}_difference": left_count - right_count,
    
            f"{prefix}_normalized_difference": (
                (left_count - right_count) /
                (left_count + right_count + 1)
            )
        }
###############################################################################################################
    def punctuation_entropy(text):
        puncts = [ch for ch in str(text) if ch in string.punctuation]
    
        if len(puncts) == 0:
            return 0.0
    
        counts = Counter(puncts)
        total = sum(counts.values())
    
        entropy = 0.0
    
        for count in counts.values():
            p = count / total
            entropy -= p * math.log2(p)
    
        return entropy
###############################################################################################################
    def extract_features(labels, genders, tweetcounts, texts, metafile=None):
        meta_features=[]
        features=[]
        
        if metafile is not None:
            meta_features = map(unicode.strip, codecs.open(metafile, encoding="utf-8").readlines())
            print(len(meta_features), "meta features")
    
        for line_no, (label, gender, tweetcount, text) in enumerate(zip(labels, genders, tweetcounts, texts)):
            f = Featurizer()
            f.word_ngrams(text, ngram="1-2-3")
            f.get_gender(gender)
            f.add_feature("tweetcount",tweetcount)
    
            if metafile is not None:
                try:
                    f.get_meta_features(meta_features[line_no])
                except IndexError:
                    print(line_no, line)
                    sys.exit()
    
            features.append(f.getDict())
            
        assert(len(features)==len(labels))
        print(Counter(labels))
        return features, labels