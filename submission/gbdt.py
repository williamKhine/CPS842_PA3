from submission.imports2 import *

class GBDTLearner:

    def __init__(self):
        self.params = None
        self.model = None

    def train_model (self, dtrain, evallist):

        '''
        - Specifies parameters for XGBoost training
        - Trains model

        Args:
                dtrain (type DMatrix): DMatrix is a internal data structure that used by XGBoost 
                which is optimized for both memory efficiency and training speed.

                evallist (array of tuples): The datasets on which the algorithm reports performance as training takes place


        Returns: none
        '''
        num_rounds = 10 #Experiment with different values of this parameter

        ### Begin your code
        self.params = dict(booster='gbtree', objective='rank:pairwise', eval_metric='ndcg',
                           eta=0.05, max_depth=3, subsample=0.85, gamma=0, nthread=2, seed=42)
        num_rounds = 100
        sizes = np.diff(dtrain.get_uint_info('group_ptr'))
        if len(sizes) > 1 and not any(matrix is not dtrain for matrix, _ in evallist):
            # Keep every fifth query intact for validation.
            valid = np.arange(len(sizes)) % 5 == 0
            def subset(mask):
                rows = np.flatnonzero(np.repeat(mask, sizes.astype(int)))
                matrix = dtrain.slice(rows, allow_groups=True)
                matrix.set_group(sizes[mask])
                return matrix
            validation = subset(valid)
            dtrain = subset(~valid)
            evallist = [(dtrain, 'train'), (validation, 'valid')]
        use_validation = bool(evallist and evallist[-1][0] is not dtrain)
        self.model = xgb.train(self.params, dtrain, num_rounds, evals=evallist,
                               early_stopping_rounds=15 if use_validation else None, verbose_eval=False)
        ### End your code

    def predict_model (self, dtest):

        '''
        - Output predicted scores based on the trained model.

        Args:
                dtest (type DMatrix): DMatrix that contains the dev/test signal data

        Returns:
                y_pred (numpy array of dimension (N,)): Predicted relevance scores for each query, document pair
                based on the trained  model.
        '''
        ### Begin your code
        rounds = getattr(self.model, 'best_iteration', self.model.num_boosted_rounds() - 1) + 1
        return self.model.predict(dtest, iteration_range=(0, rounds))
        ### End your code


