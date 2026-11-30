from submission.imports2 import *

class BestModel:

    def __init__(self):
        # Add any model initialization needed for your implementation.
        pass

    ### Begin your code
    def features(self, signal_file, idf, averages=None):
        from submission.smallest_window_score import SmallestWindowScorer
        from submission.params_window import params_window
        groups = load_train_data(signal_file)
        scorer = SmallestWindowScorer(idf, groups, params_window)
        if averages is not None:
            scorer.avg_length = averages
        rows = []
        sizes = []
        for query, documents in groups.items():
            sizes.append(len(documents))
            weights = scorer.get_query_vector(query, dict(tf='l', df='t', norm='c'))
            for doc in documents.values():
                counts = scorer.get_doc_vector(query, doc, dict(tf='n', df='n', norm=None))
                log_counts = {f: {t: scorer.term_weight(v, 'l') for t, v in values.items()}
                              for f, values in counts.items()}
                row = scorer.field_scores(weights, log_counts)
                normalized = scorer.bm25f_normalize_doc_vec(query, doc, counts.copy())
                bm25 = scorer.get_net_score(query, scorer.get_query_vector(query), doc, normalized)
                row.extend([bm25, scorer.get_boost_score(query, doc), doc.pagerank])
                row.extend(scorer.length[doc][f] for f in scorer.TFTYPES)
                row.extend(sum(v > 0 for v in counts[f].values()) / max(1, len(weights))
                           for f in scorer.TFTYPES)
                rows.append(row)
        return np.asarray(rows), sizes, scorer.avg_length
    ### End your code

    # You may choose to write other helper functions below 
    # (such as to augment feature array with additional features)

    ### Begin your code
    def fit(self, features, labels):
        from sklearn.ensemble import HistGradientBoostingRegressor
        model = HistGradientBoostingRegressor(max_iter=120, learning_rate=0.05,
                                              max_leaf_nodes=7, early_stopping=False, random_state=42)
        return model.fit(features, labels)
    ### End your code


    def train_and_predict(self, train_signal_file, train_rel_file, test_signal_file, idf):

        '''
        - Receives the training signal and relevance files as parameters
        - Creates a feature vector associated with the signal file
        - Trains the best possible model on the training data
        - Using the trained model, makes a prediction on the test_signal_file

        - 

        Args:
            train_signal_file: filename of training signal
            train_rel_file: filename of training relevance file
            test_signal_file: filename containing dev/test signal
            idf: object of class IDF, containing a fully built idf dictionary


        Returns: none
        '''
        test_predictions = []

        ### Begin your code
        from submission.features import get_relevance
        train, _, averages = self.features(train_signal_file, idf)
        labels, _ = get_relevance(train_rel_file)
        model = self.fit(train, labels)
        test, _, _ = self.features(test_signal_file, idf, averages)
        test_predictions = model.predict(test)
        ### End your code

        return test_predictions
