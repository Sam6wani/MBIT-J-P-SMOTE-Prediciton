import sys
import os
import gc
import json

plank_hovy_path = r'twitter_mbti-master/src'
if plank_hovy_path not in sys.path:
    sys.path.append(plank_hovy_path)
import sys

from nltk.tokenize import TweetTokenizer
# import smote_variants as sv
import random
import subprocess
import pandas as pd
import numpy as np
from collections import Counter
import nltk
from typing import List
from nltk import pos_tag as pos_tagger
from nltk.tokenize import word_tokenize
from scipy.sparse import hstack, issparse
from scipy.stats import pearsonr
import sklearn
import string
import math
import imblearn
import emoji
import re
import spacy
# import tweetnlp
from transformers import pipeline
from tqdm import tqdm
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.feature_selection import SelectFromModel, SelectKBest, chi2, f_classif
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn import model_selection as cross_validation
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN
from collections import Counter

# 1. Initialize original libraries
from features import Featurizer

MBTI_TYPES = [
    "INTJ", "INTP", "ENTJ", "ENTP",
    "INFJ", "INFP", "ENFJ", "ENFP",
    "ISTJ", "ISFJ", "ESTJ", "ESFJ",
    "ISTP", "ISFP", "ESTP", "ESFP"
]

mbti_pattern = re.compile(
    r"\b(?:" + "|".join(MBTI_TYPES) + r")s?\b",
    flags=re.IGNORECASE
)
###############################################################################################################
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
###############################################################################################################
I_WORDS = {
    "focus", "focused",
    "determine", "determines",
    "basis",
    "purpose",
    "fact"
}
###############################################################################################################
S_WORDS = {
    "opportunity",
    "determine", "determines",
    "purpose"
}
###############################################################################################################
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
###############################################################################################################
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
###############################################################################################################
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
def build_pos_ratio_features(pos_features):
    pos_ratio_features = []

    for pos_doc in pos_features:
        counts = Counter(pos_doc)
        total = sum(counts.values())

        feature_dict = {}

        if total > 0:
            for tag, count in counts.items():
                feature_dict[f"POS_RATIO_{tag}"] = count / total

        pos_ratio_features.append(feature_dict)

    return pos_ratio_features
###############################################################################################################
def clean_like_plank_hovy(text):
    text = str(text)

    # Personality Café separates posts using |||
    text = text.replace("|||", " ")

    # Replace URLs with @URL
    text = re.sub(r"https?://\S+|www\.\S+", " @URL ", text)

    # Replace usernames/mentions with @USER
    text = re.sub(r"@\w+", " @USER ", text)

    # Replace hashtags with @HASHTAG
    text = re.sub(r"#\w+", " @HASHTAG ", text)

    # Remove MBTI type mentions only
    text = re.sub(mbti_pattern, " ", text)

    # Optional: remove explicit MBTI/personality leakage words
    leakage_words = [
        "mbti", "myers", "briggs",
        "introvert", "introverted", "introversion",
        "extrovert", "extravert", "extroverted", "extraverted", "extraversion",
        "sensing", "intuitive", "intuition",
        "thinking", "feeling",
        "judging", "perceiving"
    ]

    leakage_pattern = r"\b(?:" + "|".join(leakage_words) + r")\b"
    text = re.sub(leakage_pattern, " ", text, flags=re.IGNORECASE)

    # Normalize spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text
###############################################################################################################
def load_dataset(datafile, datasetis="p&j"):
    match datasetis:
        case "p&j":
            labels = []
            genders = []
            tweetcounts = []
            texts = []
            for line_no, line in enumerate(open(datafile, encoding="utf-8", errors="ignore")):
                parts = line.strip().split("\t")
            
                if line and len(parts) == 4:
                    label, gender, tweetcount, text = parts
                    
                    labels.append(label)
                    genders.append(gender)
                    tweetcounts.append(tweetcount)
                    texts.append(text)
                    
            assert(len(labels) == len(genders) == len(tweetcounts) == len(texts))
            return labels, genders, tweetcounts, texts
        case "kaggle-csv":
            mbti_1 = pd.read_csv(datafile)
            mbti_1["clean_posts"] = mbti_1["posts"].apply(clean_like_plank_hovy)

            mbti_1["word_count"] = mbti_1["clean_posts"].str.split().str.len()
            mbti_1 = mbti_1[mbti_1["word_count"] >= 50].reset_index(drop=True)
            
            mbti_1[["type", "clean_posts", "word_count"]].to_csv(
                "dataset/mbti_kaggle_plank_hovy_style_clean.csv",
                index=False
            )
            
            mbti_1.head()
            labels = mbti_1["type"].tolist()
            texts = mbti_1["clean_posts"].tolist()
            
            # Dummy gender for all users
            genders = ["unknown"] * len(mbti_1)
            
            # Personality Café has 50 posts per user separated by |||
            tweetcounts = [50] * len(mbti_1)
            return labels, genders, tweetcounts, texts
###############################################################################################################
def extract_features_text_only(labels, texts):
    features = []

    for label, text in zip(labels, texts):
        f = Featurizer()

        # Same as Plank & Hovy linguistic features
        f.word_ngrams(text, ngram="1-2-3")

        # No gender
        # No tweetcount
        # No metadata

        features.append(f.getDict())

    assert len(features) == len(labels)
    print(Counter(labels))

    return features, labels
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
###############################################################################################################
def run_planknhovy_method(
    labels,
    genders,
    tweetcounts,
    texts,
    axes,
    metafile=None,
    resampling_method=None,
    k_features=4000,
    random_state=1234
):
    inputd, texts = extract_features(
        labels,
        genders,
        tweetcounts,
        texts,
        metafile=metafile
    )

    print("{} instances loaded.".format(len(inputd)), file=sys.stderr)

    np.random.seed(random_state)

    mbti_axes = ['E/I', 'S/N', 'T/F', 'J/P']

    vectorizer = DictVectorizer()
    X = vectorizer.fit_transform(inputd)

    for i, axis_name in enumerate(mbti_axes):

        if axis_name != axes:
            continue

        current_labels = [text[i] for text in texts]

        le_axis = LabelEncoder()
        y_axis = le_axis.fit_transform(current_labels)

        print(f"\nRunning axis: {axis_name}")
        print("Class mapping:", dict(zip(le_axis.classes_, le_axis.transform(le_axis.classes_))))
        print("Class distribution:", Counter(current_labels))

        skf = StratifiedKFold(
            n_splits=10,
            shuffle=True,
            random_state=random_state
        )

        cv_acc = []
        cv_f1 = []
        cv_recall = []

        for train_idx, test_idx in skf.split(X, y_axis):

            X_train = X[train_idx]
            X_test = X[test_idx]
            y_train = y_axis[train_idx]
            y_test = y_axis[test_idx]

            # ------------------------------------------------------------------
        # UPDATE: Separate the execution paths BEFORE running cross-validation
        # ------------------------------------------------------------------
        if resampling_method in ['smote', 'borderline_smote', 'adasyn']:
            
            # Keep the manual loop ONLY for SMOTE to prevent data leakage
            skf = StratifiedKFold(
                n_splits=10,
                shuffle=True,
                random_state=random_state
            )

            cv_acc = []
            cv_f1 = []
            cv_recall = []

            for train_idx, test_idx in skf.split(X, y_axis):
                X_train = X[train_idx]
                X_test = X[test_idx]
                y_train = y_axis[train_idx]
                y_test = y_axis[test_idx]

                if issparse(X_train):
                    has_negative = np.any(X_train.data < 0)
                else:
                    has_negative = np.any(X_train < 0)

                actual_k = min(k_features, X_train.shape[1])

                if not has_negative:
                    selector = SelectKBest(chi2, k=actual_k)
                else:
                    selector = SelectKBest(f_classif, k=actual_k)

                X_train_selected = selector.fit_transform(X_train, y_train)
                X_test_selected = selector.transform(X_test)

                class_counts = Counter(y_train)
                minority_count = min(class_counts.values())
                majority_count = max(class_counts.values())
                
                # Calculate the exact difference between classes
                class_difference = majority_count - minority_count

                # CRITICAL FIX: Only resample if there is a real minority class 
                # AND ADASYN/SMOTE actually has a positive number of samples to generate (> 0)
                if minority_count > 5 and class_difference > 0:
                    k_neighbors = min(5, minority_count - 1)
                    
                    if resampling_method == 'borderline_smote':
                        smote = BorderlineSMOTE(
                            sampling_strategy='minority',
                            random_state=random_state,
                            kind='borderline-1',
                            k_neighbors=k_neighbors,
                            m_neighbors=min(10, minority_count - 1)
                        )
                    elif resampling_method == 'adasyn':
                        # ADASYN is highly sensitive to small differences. 
                        # If the difference is too small, fallback safely to standard SMOTE
                        if class_difference < 3:
                            smote = SMOTE(
                                sampling_strategy='minority',
                                random_state=random_state,
                                k_neighbors=k_neighbors
                            )
                        else:
                            smote = ADASYN(
                                sampling_strategy='minority',
                                random_state=random_state,
                                n_neighbors=k_neighbors
                            )
                    else:
                        smote = SMOTE(
                            sampling_strategy='minority',
                            random_state=random_state,
                            k_neighbors=k_neighbors
                        )

                    # Wrap in a try-except to guarantee the script never crashes on edge cases
                    try:
                        X_train_final, y_train_final = smote.fit_resample(X_train_selected, y_train)
                    except ValueError:
                        # Fallback if imblearn still refuses ratio settings
                        X_train_final = X_train_selected
                        y_train_final = y_train
                else:
                    # Skip resampling if the classes are already balanced or too close
                    X_train_final = X_train_selected
                    y_train_final = y_train

                X_test_final = X_test_selected

                base_model = LogisticRegression(
                    solver='liblinear',
                    random_state=random_state
                )
                clf = OneVsRestClassifier(base_model)
                clf.fit(X_train_final, y_train_final)
                y_pred = clf.predict(X_test_final)

                # FIX: These MUST be indented inside the 'for' loop body!
                cv_acc.append(accuracy_score(y_test, y_pred))
                cv_f1.append(f1_score(y_test, y_pred, average='macro', zero_division=0))
                cv_recall.append(recall_score(y_test, y_pred, average='macro', zero_division=0))
                
            cv_acc = np.array(cv_acc)
            cv_f1 = np.array(cv_f1)
            cv_recall = np.array(cv_recall)

        else:
            # ------------------------------------------------------------------
            # ORIGINAL PATH: Replicate the original Plank & Hovy results exactly
            # ------------------------------------------------------------------
            base_model = LogisticRegression(
                class_weight='balanced',
                solver='liblinear'
            )
            clf = OneVsRestClassifier(base_model)

            # Re-introduce original separate shorthand functions (restoring the baseline numbers)
            cv_acc = cross_validation.cross_val_score(clf, X, y=y_axis, cv=10, n_jobs=10, scoring='accuracy')
            cv_f1 = cross_validation.cross_val_score(clf, X, y=y_axis, cv=10, n_jobs=10, scoring='f1_macro')
            cv_recall = cross_validation.cross_val_score(clf, X, y=y_axis, cv=10, n_jobs=10, scoring='recall_macro')

        majority_label = Counter(current_labels).most_common()[0][0]
        maj = [majority_label for _ in range(len(current_labels))]
        rand = [random.sample(current_labels, 1)[0] for _ in current_labels]

        maj_acc = accuracy_score(y_axis, le_axis.transform(maj))
        rand_acc = accuracy_score(y_axis, le_axis.transform(rand))

        print(f"Accuracy: {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")
        print(f"F1-macro: {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
        print(f"Recall-macro: {cv_recall.mean():.4f} ± {cv_recall.std():.4f}")
        print(f"Majority baseline: {maj_acc:.4f}")
        print(f"Random baseline: {rand_acc:.4f}")

        return {
            "accuracy_scores": cv_acc,
            "f1_scores": cv_f1,
            "accuracy_mean": cv_acc.mean(),
            "accuracy_std": cv_acc.std(),
            "f1_macro_mean": cv_f1.mean(),
            "f1_macro_std": cv_f1.std(),
            "recall_scores": cv_recall,
            "recall_macro_mean": cv_recall.mean(),
            "recall_macro_std": cv_recall.std(),
            "majority_label": majority_label,
            "majority_accuracy": maj_acc,
            "random_accuracy": rand_acc,
            "classes": None,
            "weights": [0, 0],
            "model_types": 'lr'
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
def extract_pos_gimpel(
    documents,
    tagger_path="ark-tweet-nlp/runTagger.sh",
    cwd=None
):
    all_documents_pos = []

    for doc in tqdm(documents, desc="Extracting Gimpel POS tags"):
        process = subprocess.run(
            [tagger_path],
            input=str(doc).replace("\n", " ") + "\n",
            text=True,
            capture_output=True,
            encoding="utf-8",
            cwd=cwd
        )

        if process.returncode != 0:
            print("ERROR:")
            print(process.stderr)
            all_documents_pos.append([])
            continue

        pos_tags_for_one_document = []

        for line in process.stdout.strip().split("\n"):
            parts = line.split("\t")

            if len(parts) >= 2:
                tags = parts[1].split()
                pos_tags_for_one_document.extend(tags)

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
def extract_punctuation_emoji(documents) -> List[str]:
    punctuations = []
    punc = set(string.punctuation)

    try:
        emj = set(emoji.UNICODE_EMOJI["en"])
    except AttributeError:
        emj = set(emoji.EMOJI_DATA.keys())

    keep_chars = punc | emj

    placeholder_pattern = r"@\w+"

    for doc in documents:
        doc = re.sub(placeholder_pattern, "", doc)
        extracted_punc = " ".join(ch for ch in doc if ch in keep_chars)
        punctuations.append(extracted_punc)

    return punctuations
###############################################################################################################
def run_feature_merge_method(
        pos_features,
        punc_emoji_features,
        stable_features,
        target,
        axes,
        weights=[0.80, 0.10, 0.10],
        model_type="lr"
    ):
    np.random.seed(1234)
    
    axes_names = ['E/I', 'S/N', 'T/F', 'J/P']
    data = {}

    print("Vectorizing features...")

    # Stable / Plank & Hovy features
    stable_vectorizer = DictVectorizer()
    data['stable_data'] = stable_vectorizer.fit_transform(stable_features)

    # POS ratio features
    pos_ratio_vectorizer = DictVectorizer()
    pos_ratio_features = build_pos_ratio_features(pos_features)
    data['pos_data'] = pos_ratio_vectorizer.fit_transform(pos_ratio_features)

    # Punctuation + emoji features
    punc_vectorizer = CountVectorizer(token_pattern=r"(?u)\S+")
    data['punc_data'] = punc_vectorizer.fit_transform(punc_emoji_features)

    X_ph = data['stable_data']
    X_pos = data['pos_data']
    X_punc = data['punc_data']
    
    results = []

    for i, axis_name in enumerate(axes_names):
        if(axis_name != axes):
            continue

        print(f"Running late fusion on {axis_name}...")
        
        current_labels = [text[i] for text in target]
        
        le_axis = LabelEncoder()
        y_axis = le_axis.fit_transform(current_labels)

        cv_acc = []
        cv_f1 = []
        
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=1234)
        
        for train_idx, test_idx in skf.split(X_ph, y_axis):
            X_ph_train, X_ph_test = X_ph[train_idx], X_ph[test_idx]
            X_pos_train, X_pos_test = X_pos[train_idx], X_pos[test_idx]
            X_punc_train, X_punc_test = X_punc[train_idx], X_punc[test_idx]
        
            y_train, y_test = y_axis[train_idx], y_axis[test_idx]
        
            ph_model = make_model(model_type)
            pos_model = make_model(model_type)
            punc_model = make_model(model_type)
        
            ph_model.fit(X_ph_train, y_train)
            pos_model.fit(X_pos_train, y_train)
            punc_model.fit(X_punc_train, y_train)
        
            ph_proba = ph_model.predict_proba(X_ph_test)
            pos_proba = pos_model.predict_proba(X_pos_test)
            punc_proba = punc_model.predict_proba(X_punc_test)
        
            # Late fusion: combine probabilities
            final_proba = (
                (weights[0] * ph_proba) +
                (weights[1] * pos_proba) +
                (weights[2] * punc_proba)
            )
        
            y_pred = np.argmax(final_proba, axis=1)
        
            cv_acc.append(accuracy_score(y_test, y_pred))
            cv_f1.append(f1_score(y_test, y_pred, average='macro', zero_division=0))
        
        cv_acc = np.array(cv_acc)
        cv_f1 = np.array(cv_f1)

        majority_label = Counter(current_labels).most_common()[0][0]
        maj = [majority_label for _ in range(len(current_labels))]
        rand = [random.sample(current_labels, 1)[0] for _ in current_labels]
        
        maj_acc = accuracy_score(y_axis, le_axis.transform(maj))
        rand_acc = accuracy_score(y_axis, le_axis.transform(rand))
        
        return cv_acc, cv_f1, majority_label, maj_acc, rand_acc
###############################################################################################################
def make_model(model_type="lr"):
    if model_type == "lr":
        return OneVsRestClassifier(
            sklearn.linear_model.LogisticRegression(
                class_weight='balanced',
                solver='liblinear'
            )
        )

    elif model_type == "svm":
        base_svm = LinearSVC(
            class_weight='balanced',
            random_state=1234
        )

        return CalibratedClassifierCV(
            base_svm,
            cv=3,
            method="sigmoid"
        )

    elif model_type == "lgbm":
        return OneVsRestClassifier(
            LGBMClassifier(
                objective="binary",
                class_weight="balanced",
                random_state=1234,
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                max_depth=-1,
                subsample=0.8,
                colsample_bytree=0.8,
                verbosity=-1
            )
        )

    else:
        raise ValueError("model_type must be 'lr' or 'svm'")
###############################################################################################################
def get_dimension_labels(target, dimension):
    dim_index = {"EI": 0, "SN": 1, "TF": 2, "JP": 3}
    return np.array([mbti[dim_index[dimension]] for mbti in target])
###############################################################################################################
def make_pos_correlation_table(X_pos, target, pos_feature_names):
    """
    X_pos: numeric POS feature matrix
    target: full MBTI labels, e.g. INTJ, ENFP
    pos_feature_names: POS tag names from vectorizer
    """

    dimensions = {
        "I/E": ("EI", {"I": 0, "E": 1}),
        "S/N": ("SN", {"S": 0, "N": 1}),
        "T/F": ("TF", {"T": 0, "F": 1}),
        "J/P": ("JP", {"J": 0, "P": 1}),
    }

    rows = []

    for i, pos_tag in enumerate(pos_feature_names):
        row = {"POS": pos_tag}

        x = X_pos[:, i]

        for col_name, (dim, mapping) in dimensions.items():
            y_labels = get_dimension_labels(target, dim)
            y = np.array([mapping[label] for label in y_labels])

            if np.std(x) == 0:
                corr = 0
                p_value = 1
            else:
                corr, p_value = pearsonr(x, y)

            stars = ""
            if p_value < 0.001:
                stars = "***"
            elif p_value < 0.01:
                stars = "**"
            elif p_value < 0.05:
                stars = "*"

            row[col_name] = f"{corr:.4f}{stars}"

        rows.append(row)

    corr_df = pd.DataFrame(rows)

    return corr_df
###############################################################################################################
def pos_to_matrix(pos_features):
    """
    Converts POS feature output into X_pos matrix.
    Works if each document is a list of POS tags.
    """

    pos_dicts = []

    for item in pos_features:
        # if already dictionary-like
        if isinstance(item, dict):
            pos_dicts.append(item)

        # if list of POS tags
        else:
            pos_dicts.append(dict(Counter(item)))

    vectorizer = DictVectorizer(sparse=False)
    X_pos = vectorizer.fit_transform(pos_dicts)
    pos_feature_names = vectorizer.get_feature_names_out()

    return X_pos, pos_feature_names
###############################################################################################################
def get_axis_labels(target, axis):
    """
    axis should be one character: E, I, S, N, T, F, J, or P axis group.
    Use:
        axis='E' or 'I' -> E/I dimension
        axis='S' or 'N' -> S/N dimension
        axis='T' or 'F' -> T/F dimension
        axis='J' or 'P' -> J/P dimension
    """

    axis_index = {
        "E": 0, "I": 0,
        "S": 1, "N": 1,
        "T": 2, "F": 2,
        "J": 3, "P": 3
    }

    idx = axis_index[axis]
    return [label[idx] for label in target]
###############################################################################################################
def run_late_fusion_method(
        feature_matrices,
        target,
        axis,
        model_types,
        weights=None,
        n_splits=10,
        random_state=1234,
        resampling_method=None
    ):

    np.random.seed(random_state)
    random.seed(random_state)

    if len(feature_matrices) != len(model_types):
        raise ValueError("feature_matrices and model_types must have the same length.")

    if weights is None:
        weights = [1 / len(feature_matrices)] * len(feature_matrices)

    weights = np.array(weights, dtype=float)
    weights = weights / weights.sum()

    current_labels = get_axis_labels(target, axis)
    le_axis = LabelEncoder()
    y_axis = le_axis.fit_transform(current_labels)

    cv_acc, cv_f1, cv_recall = [], [], []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    print(f"Running late fusion on {axis}-axis")
    
    for train_idx, test_idx in skf.split(feature_matrices[0], y_axis):
        gc.collect()
        y_train = y_axis[train_idx]
        y_test = y_axis[test_idx]

        if resampling_method in ['smote', 'borderline_smote']:
            # 1. Stack training folds and fit selector on the combined space
            X_train_list = [X[train_idx] for X in feature_matrices]
            X_combined = hstack(X_train_list).tocsr()

            if issparse(X_combined):
                has_negative = np.any(X_combined.data < 0)
            else:
                has_negative = np.any(X_combined < 0)
            if not has_negative:
                selector = SelectKBest(chi2, k=4000)
            else:
                selector = SelectKBest(f_classif, k=1000)
            X_reduced = selector.fit_transform(X_combined, y_train)
            
            # 2. Resample using chosen method
            if resampling_method == 'borderline_smote':
                smote = BorderlineSMOTE(random_state=random_state)
            elif resampling_method == 'adasyn':
                smote = ADASYN(random_state=random_state)
            else:  # 'smote'
                smote = SMOTE(random_state=random_state)
                
            X_resampled, y_resampled = smote.fit_resample(X_reduced, y_train)
            
            # 3. CRITICAL: Stack test folds BEFORE transforming
            X_test_combined = hstack([X[test_idx] for X in feature_matrices]).tocsr()
            X_test_reduced = selector.transform(X_test_combined)
            
            # 4. Prepare resampled training and transformed test sets
            X_train_resampled = [X_resampled for _ in feature_matrices]
            # Split the reduced test set back into the list
            start_idx = 0
            dims = [X_reduced.shape[1] // len(feature_matrices) for _ in feature_matrices] # Or keep simple:
            X_test_list = [X_test_reduced for _ in feature_matrices]
        else:
            y_resampled = y_train
            X_train_resampled = [X[train_idx] for X in feature_matrices]
            X_test_list = [X[test_idx] for X in feature_matrices]

        final_proba = None

        for X_train, X_test, model_type, weight in zip(X_train_resampled, X_test_list, model_types, weights):
            model = make_model(model_type)
            model.fit(X_train, y_resampled)

            if not hasattr(model, "predict_proba"):
                raise ValueError(f"Model {model_type} does not support predict_proba.")

            proba = model.predict_proba(X_test)
            if final_proba is None:
                final_proba = weight * proba
            else:
                final_proba += weight * proba

        y_pred = np.argmax(final_proba, axis=1)
        cv_acc.append(accuracy_score(y_test, y_pred))
        cv_f1.append(f1_score(y_test, y_pred, average="macro", zero_division=0))
        cv_recall.append(recall_score(y_test, y_pred, average="macro", zero_division=0))

    cv_acc, cv_f1, cv_recall = np.array(cv_acc), np.array(cv_f1), np.array(cv_recall)

    majority_label = Counter(current_labels).most_common()[0][0]
    maj = [majority_label for _ in range(len(current_labels))]
    rand = [random.sample(current_labels, 1)[0] for _ in current_labels]

    maj_acc = accuracy_score(y_axis, le_axis.transform(maj))
    rand_acc = accuracy_score(y_axis, le_axis.transform(rand))

    print(f"Accuracy: {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")
    print(f"F1-macro: {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
    print(f"Recall-macro: {cv_recall.mean():.4f} ± {cv_recall.std():.4f}")
    print(f"Majority baseline: {maj_acc:.4f}")
    print(f"Random baseline: {rand_acc:.4f}")

    return {
        "accuracy_scores": cv_acc,
        "f1_scores": cv_f1,
        "accuracy_mean": cv_acc.mean(),
        "accuracy_std": cv_acc.std(),
        "f1_macro_mean": cv_f1.mean(),
        "f1_macro_std": cv_f1.std(),
        "recall_scores": cv_recall,
        "recall_macro_mean": cv_recall.mean(),
        "recall_macro_std": cv_recall.std(),
        "majority_label": majority_label,
        "majority_accuracy": maj_acc,
        "random_accuracy": rand_acc,
        "classes": dict(zip(le_axis.classes_, le_axis.transform(le_axis.classes_))),
        "weights": weights,
        "model_types": model_types
    }
###############################################################################################################
def prepare_feature_matrix(feature_type, features):
    """
    Converts raw feature blocks into model-ready X matrices.
    """

    if feature_type == "stable":
        vectorizer = DictVectorizer()
        X = vectorizer.fit_transform(features)
        feature_names = vectorizer.get_feature_names_out()

    elif feature_type == "pos_ratio":
        vectorizer = DictVectorizer()
        pos_ratio_features = build_pos_ratio_features(features)
        X = vectorizer.fit_transform(pos_ratio_features)
        feature_names = vectorizer.get_feature_names_out()

    elif feature_type == "punctuation":
        vectorizer = CountVectorizer(token_pattern=r"(?u)\S+")
        X = vectorizer.fit_transform(features)
        feature_names = vectorizer.get_feature_names_out()

    elif feature_type == "numeric":
        vectorizer = None
        X = np.asarray(features).reshape(-1, 1)
        feature_names = np.array(["numeric_feature"])

    elif feature_type == "numeric_named":
        vectorizer = None
        names, values = features
        X = np.asarray(values)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        feature_names = np.array(names)

    else:
        raise ValueError(f"Unknown feature_type: {feature_type}")

    return X, vectorizer, feature_names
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
def jp_lexicon_features(text):

    tokens = re.findall(r"\w+", text.lower())

    j_count = sum(t in J_WORDS for t in tokens)
    p_count = sum(t in P_WORDS for t in tokens)

    total = len(tokens)

    return {
        "j_words": j_count,
        "p_words": p_count,
        "j_ratio": j_count / (total + 1),
        "p_ratio": p_count / (total + 1),
        "jp_ratio": (j_count + 1) / (p_count + 1)
    }
###############################################################################################################
def load_json(file_path):
   # Check if file exists
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    # Open and parse JSON
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)  # Parses JSON into Python dict/list
    return data
###############################################################################################################
def flatten_words(category_dict):
    """
    Converts:
    {
        "planning": ["plan", "schedule"],
        "certainty": ["must", "should"]
    }

    into:
    {"plan", "schedule", "must", "should"}
    """
    words = set()

    for category_words in category_dict.values():
        words.update(category_words)

    return words
###############################################################################################################
def jp_categorized_lexicon_features(text, lexicon):
    """
    Extracts J/P lexicon features using semantic categories.

    lexicon should be loaded from JSON using load_jp_lexicon().
    """

    tokens = re.findall(r"\w+", str(text).lower())
    token_counts = Counter(tokens)

    total_tokens = len(tokens)

    j_categories = lexicon["J_WORDS"]
    p_categories = lexicon["P_WORDS"]

    features = {}

    total_j_count = 0
    total_p_count = 0

    # J category features
    for category, words in j_categories.items():
        words = set(words)
        count = sum(token_counts[word] for word in words)

        total_j_count += count

        features[f"j_{category}_count"] = count
        features[f"j_{category}_ratio"] = count / (total_tokens + 1)

    # P category features
    for category, words in p_categories.items():
        words = set(words)
        count = sum(token_counts[word] for word in words)

        total_p_count += count

        features[f"p_{category}_count"] = count
        features[f"p_{category}_ratio"] = count / (total_tokens + 1)

    # Overall J/P features
    features["j_words_total"] = total_j_count
    features["p_words_total"] = total_p_count

    features["j_words_ratio"] = total_j_count / (total_tokens + 1)
    features["p_words_ratio"] = total_p_count / (total_tokens + 1)

    features["jp_count_ratio"] = (total_j_count + 1) / (total_p_count + 1)
    features["jp_difference"] = total_j_count - total_p_count
    features["jp_normalized_difference"] = (
        (total_j_count - total_p_count) /
        (total_j_count + total_p_count + 1)
    )

    return features
###############################################################################################################
def stability_select_features(
        X,
        y,
        feature_names,
        n_iterations=100,
        sample_fraction=0.75,
        C=0.1,
        threshold=0.5,
        random_state=1234
    ):
    """
    Modern replacement for old RandomizedLogisticRegression stability selection.

    X: vectorized feature matrix
    y: encoded labels
    feature_names: vectorizer.get_feature_names_out()
    threshold: minimum selection probability to keep feature
    """

    rng = np.random.RandomState(random_state)
    n_samples, n_features = X.shape

    selection_counts = np.zeros(n_features)

    for i in range(n_iterations):
        sample_idx = rng.choice(
            np.arange(n_samples),
            size=int(sample_fraction * n_samples),
            replace=True
        )

        X_sample = X[sample_idx]
        y_sample = y[sample_idx]

        model = LogisticRegression(
            penalty="l1",
            solver="liblinear",
            class_weight="balanced",
            C=C,
            max_iter=1000,
            random_state=random_state + i
        )

        model.fit(X_sample, y_sample)

        coef = model.coef_[0]
        selected = coef != 0

        selection_counts += selected.astype(int)

    selection_prob = selection_counts / n_iterations

    selected_mask = selection_prob >= threshold

    selected_features_df = pd.DataFrame({
        "feature": feature_names,
        "selection_probability": selection_prob
    }).sort_values(
        by="selection_probability",
        ascending=False
    ).reset_index(drop=True)

    X_selected = X[:, selected_mask]
    selected_feature_names = np.array(feature_names)[selected_mask]

    return X_selected, selected_feature_names, selected_features_df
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
def apply_smote(X_train, y_train, smote_type="borderline1"):
    """
    Applies Borderline SMOTE to the training set.
    
    X_train: Sparse matrix or numpy array of features
    y_train: Encoded labels (0 and 1)
    smote_type: "borderline1" or "borderline2"
    """
    
    # 1. Initialize the oversampler
    # Borderline_SMOTE1 focuses on samples near the decision boundary
    if smote_type == "borderline1":
        oversampler = sv.Borderline_SMOTE1(random_state=1234)
    else:
        oversampler = sv.Borderline_SMOTE2(random_state=1234)
        
    # 2. Resample
    # Note: smote_variants expects numpy arrays or standard sparse matrices
    X_resampled, y_resampled = oversampler.sample(X_train, y_train)
    
    print(f"Original shape: {X_train.shape}, Resampled shape: {X_resampled.shape}")
    
    return X_resampled, y_resampled
###############################################################################################################
#def run_late_fusion_method(
#        feature_matrices,
#        target,
#        axis,
#        model_types,
#        weights=None,
#        n_splits=10,
#        random_state=1234,
#        use_apply_smote = False
#    ):

#    np.random.seed(random_state)
#    random.seed(random_state)

#    if len(feature_matrices) != len(model_types):
#        raise ValueError("feature_matrices and model_types must have the same length.")

#    if weights is None:
#        weights = [1 / len(feature_matrices)] * len(feature_matrices)

#    if len(weights) != len(feature_matrices):
#        raise ValueError("weights and feature_matrices must have the same length.")

#    weights = np.array(weights, dtype=float)
#    weights = weights / weights.sum()

#    current_labels = get_axis_labels(target, axis)

#    le_axis = LabelEncoder()
#    y_axis = le_axis.fit_transform(current_labels)

#    cv_acc = []
#    cv_f1 = []

#    skf = StratifiedKFold(
#        n_splits=n_splits,
#        shuffle=True,
#        random_state=random_state
#    )

#    print(f"Running late fusion on {axis}-axis")
#    print("Classes:", dict(zip(le_axis.classes_, le_axis.transform(le_axis.classes_))))
#    print("Weights:", weights)
#    print("Models:", model_types)

#    for train_idx, test_idx in skf.split(feature_matrices[0], y_axis):

#        y_train = y_axis[train_idx]
#        y_test = y_axis[test_idx]

#        final_proba = None

#        for X, model_type, weight in zip(feature_matrices, model_types, weights):

#            X_train = X[train_idx]
#            X_test = X[test_idx]

#            model = make_model(model_type)
#            model.fit(X_train, y_train)

#            if not hasattr(model, "predict_proba"):
#                raise ValueError(
#                    f"Model type '{model_type}' does not support predict_proba. "
#                    "Use probability=True for SVM or use CalibratedClassifierCV."
#                )

#            proba = model.predict_proba(X_test)

#            if final_proba is None:
#                final_proba = weight * proba
#            else:
#                final_proba += weight * proba

#        y_pred = np.argmax(final_proba, axis=1)

#        cv_acc.append(accuracy_score(y_test, y_pred))
#        cv_f1.append(f1_score(y_test, y_pred, average="macro", zero_division=0))

#    cv_acc = np.array(cv_acc)
#    cv_f1 = np.array(cv_f1)

#    majority_label = Counter(current_labels).most_common()[0][0]
#    maj = [majority_label for _ in range(len(current_labels))]
#    rand = [random.sample(current_labels, 1)[0] for _ in current_labels]

#    maj_acc = accuracy_score(y_axis, le_axis.transform(maj))
#    rand_acc = accuracy_score(y_axis, le_axis.transform(rand))

#    print(f"Accuracy: {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")
#    print(f"F1-macro: {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
#    print(f"Majority baseline: {maj_acc:.4f}")
#    print(f"Random baseline: {rand_acc:.4f}")

#    return {
#        "accuracy_scores": cv_acc,
#        "f1_scores": cv_f1,
#        "accuracy_mean": cv_acc.mean(),
#        "accuracy_std": cv_acc.std(),
#        "f1_macro_mean": cv_f1.mean(),
#        "f1_macro_std": cv_f1.std(),
#        "majority_label": majority_label,
#        "majority_accuracy": maj_acc,
#        "random_accuracy": rand_acc,
#        "classes": dict(zip(le_axis.classes_, le_axis.transform(le_axis.classes_))),
#        "weights": weights,
#        "model_types": model_types
#    }