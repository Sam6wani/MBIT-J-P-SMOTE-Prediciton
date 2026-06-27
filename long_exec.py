import inspect
import os
import json
import importlib
import numpy as np
import pandas as pd
import function_initializer
import sys

def run_thread(data_iterator, model_setup):
    print(f"Loading and extracting features from {data_iterator}...")
    if(data_iterator == 'mbti_kaggle_plank_hovy_style_clean.csv'):
        mbti_1 = pd.read_csv(f"dataset/{data_iterator}")
        labels = mbti_1["type"].tolist()
        texts = mbti_1["clean_posts"].tolist()
        
        # Dummy gender for all users
        genders = ["unknown"] * len(mbti_1)
        
        # Personality Café has 50 posts per user separated by |||
        tweetcounts = [50] * len(mbti_1)
    else:
        labels, genders, tweetcounts, texts = function_initializer.load_dataset(f"dataset/{data_iterator}")
    
    # nltk_pos_features = function_initializer.extract_pos_nltk(texts)
    gimpel_pos_features = function_initializer.extract_pos_tweetnlp(texts)
    sn_features = [
        function_initializer.axis_lexicon_features(
            text,
            function_initializer.S_WORDS,
            function_initializer.N_WORDS,
            prefix="sn"
        )
        for text in texts
    ]
    ei_features = [
        function_initializer.axis_lexicon_features(
            text,
            function_initializer.E_WORDS,
            function_initializer.I_WORDS,
            prefix="ei"
        )
        for text in texts
    ]
    jp_features = [
        function_initializer.axis_lexicon_features(
            text,
            function_initializer.J_WORDS,
            function_initializer.P_WORDS,
            prefix="jp"
        )
        for text in texts
    ]
    punc_entropy = np.array([function_initializer.punctuation_entropy(text) for text in texts])
    
    if(data_iterator == 'mbti_kaggle_plank_hovy_style_clean.csv'):
        stable_features, target = function_initializer.extract_features_text_only(labels, texts)
    else:
        stable_features, target = function_initializer.extract_features(labels, genders, tweetcounts, texts)
    
    # VECTORIZER
    print(f"Vectorizing extracting features from {data_iterator}...")
    X_ph, vectorizer_ph, ph_feature_names = function_initializer.prepare_feature_matrix("stable", stable_features)
    X_pos, vectorizer_pos, pos_feature_names = function_initializer.prepare_feature_matrix("pos_ratio", gimpel_pos_features)
    X_jp_lexicon, vectorizer_jp_lex, jp_lex_feature_names = function_initializer.prepare_feature_matrix("stable", jp_features)
    X_sn_lexicon, vectorizer_sn_lex, sn_lex_feature_names = function_initializer.prepare_feature_matrix("stable", sn_features)
    X_ei_lexicon, vectorizer_ei_lex, ei_lex_feature_names = function_initializer.prepare_feature_matrix("stable", ei_features)
    X_entropy, vectorizer_ent, ent_feature_names = function_initializer.prepare_feature_matrix("numeric", punc_entropy)
    feature_lookup = {
        "X_ph": X_ph,
        "X_pos": X_pos,
        "X_entropy": X_entropy,
        "X_ei_lexicon": X_ei_lexicon,
        "X_sn_lexicon": X_sn_lexicon,
        "X_jp_lexicon": X_jp_lexicon
    }

    # REGRESSION
    print(f"Running regression on the {data_iterator} processed data...")
    
    all_experiment_results = {}
    
    for experiment in model_setup["experiments"]:
    
        result_name = experiment["result_name"]
        function_name = experiment["function"]
    
        print(f"\nRunning experiment: {result_name} - {experiment['model_label']}")
    
        axis_results = []
    
        if function_name == "run_late_fusion_method":
    
            for axis, axis_config in experiment["axes"].items():
    
                feature_matrices = [
                    feature_lookup[feature_name]
                    for feature_name in axis_config["feature_matrices"]
                ]
    
                model_types = [
                    experiment["model_type"]
                    for _ in feature_matrices
                ]
    
                result = function_initializer.run_late_fusion_method(
                    feature_matrices=feature_matrices,
                    target=target,
                    axis=axis,
                    model_types=model_types,
                    weights=axis_config["weights"],
                    resampling_method=experiment.get("resampling_method", None)
                )
    
                axis_results.append(result)
    
        elif function_name == "run_planknhovy_method":
    
            for axis in experiment["axes"]:
    
                result = function_initializer.run_planknhovy_method(
                    labels,
                    genders,
                    tweetcounts,
                    texts,
                    axis,
                    resampling_method=experiment.get("resampling_method", None)
                )
    
                axis_results.append(result)
    
        else:
            raise ValueError(f"Unknown function name in JSON: {function_name}")
    
        all_experiment_results[result_name] = {
            "model_label": experiment["model_label"],
            "results": axis_results
        }

    # RESULTS
    results = []
    
    axis_column_names = {
        0: "E/I (Extraversion)",
        1: "S/N (Sensing)",
        2: "T/F (Thinking)",
        3: "J/P (Judging)"
    }
    
    for result_name, experiment_output in all_experiment_results.items():
    
        model_label = experiment_output["model_label"]
        axis_results = experiment_output["results"]
    
        row = {
            "Model": model_label
        }
    
        for axis_index, axis_result in enumerate(axis_results):
    
            column_prefix = axis_column_names[axis_index]
    
            row[f"{column_prefix} Acc"] = axis_result["accuracy_mean"]
            row[f"{column_prefix} F1"] = axis_result["f1_macro_mean"]
            row[f"{column_prefix} Recall"] = axis_result["recall_macro_mean"]
    
        results.append(row)
            
    # 2. GENERATE FINAL COMPARISON TABLE
    comparison_df = pd.DataFrame(results)
    print("="*150)
    print(f"RESULTS FOR {data_iterator}")
    print("="*150)
    print(comparison_df.to_string(index=False, float_format=lambda x: "{:.4f}".format(x)))
    print("="*150)

    # 3. SAVE RESULTS TO CSV
    output_filename = f"outputs/checker/mbti_model_comparison_results_{data_iterator.split('.')[0]}.csv"
    comparison_df.to_csv(output_filename, index=False)
    
    print(f"\nResults successfully saved to: {output_filename}")

# dataset_list = ['50g.all', '100g.all', '200g.all', '500g.all', '1000g.all', '2000g.all', 'mbti_kaggle_plank_hovy_style_clean.csv']

if __name__ == "__main__":
    # Ensure a dataset argument was provided
    if len(sys.argv) < 2:
        print("Error: Missing dataset argument.", file=sys.stderr)
        print("Usage: python long_exec.py <dataset_name>", file=sys.stderr)
        sys.exit(1)

    # Capture the dataset from the first argument passed in terminal
    data_iterator = sys.argv[1]

    file_path = "model_setup.json"
    with open(file_path, "r", encoding="utf-8") as f:
        model_setup = json.load(f)

    # Directly run the logic for just this dataset
    run_thread(data_iterator, model_setup)