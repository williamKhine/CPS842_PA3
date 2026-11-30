from submission.cosine_score import * #modified
from submission.bm25f_score import * #modified
class SmallestWindowScorer(BM25FScorer): 
    """
     A skeleton for implementing the Smallest Window scorer in Task 3.
     Note: The class provided in the skeleton code extends BM25Scorer in Task 2. 
     However, you don't necessarily have to use Task 2. (You could also use Task 1, 
     in which case, you'd probably like to extend CosineSimilarityScorer instead.)
     Also, feel free to modify or add helpers inside this class.

     Note: If you plan to use cosine similarity scorer
             - change parent class to CosineSimilarityScorer 
             - change normalization method in get_sim_score 
    """
    def __init__(self, idf, query_dict, params, query_weight_scheme=None, doc_weight_scheme=None): #modified
        super().__init__(idf, query_dict, params, query_weight_scheme=query_weight_scheme, doc_weight_scheme=doc_weight_scheme) #modified
        self.query_dict = query_dict

        # smallest window specific weights
        self.B = params["B"]

    # Write helper functions here
    ### Begin your code
    def window_size(self, hits, terms):
        counts = Counter()
        left = 0
        best = math.inf
        for right, (position, term) in enumerate(hits):
            counts[term] += 1
            while terms and len(counts) == len(terms):
                start, first = hits[left]
                best = min(best, position - start + 1)
                counts[first] -= 1
                if not counts[first]:
                    del counts[first]
                left += 1
        return best
    ### End your code

    def get_boost_score(self, q, d):
        """ calculate boost score based on smallest window size"""
        ### Begin your code
        terms = set(q)
        if not terms:
            return 1.0
        body = sorted((pos, term) for term in terms for pos in (d.body_hits or {}).get(term, []))
        width = self.window_size(body, terms)
        texts = [self.parse_url(d.url, token=True), self.parse_title(d.title, token=True)]
        for text in [*(d.headers or []), *(d.anchors or {})]:
            texts.append(text.lower().split())
        for tokens in texts:
            hits = [(pos, term) for pos, term in enumerate(tokens) if term in terms]
            width = min(width, self.window_size(hits, terms))
        return 1 + (self.B - 1) * len(terms) / width
        ### End your code


    def get_sim_score(self, q, d):
        """ Get the similarity score between a document and a query.
        Args:
            d (Document) : the document
            q (Query) : the query

        Return:
            the raw similarity score times boost
        """
        boost = self.get_boost_score(q, d)
        query_vec = self.get_query_vector(q)
        # Define normalizattion functon here or directly pass in normalize_func as shown in below cell
        # Depends on which parent class you are using 
        self.doc_weight_scheme['norm'] = self.bm25f_normalize_doc_vec #modified
        norm_doc_vec = self.get_doc_vector(q, d, self.doc_weight_scheme) #modified
        raw_score = self.get_net_score(q, query_vec, d, norm_doc_vec)

        return boost * raw_score
