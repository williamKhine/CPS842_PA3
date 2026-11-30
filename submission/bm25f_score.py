from submission.imports import *
from submission.ascore import * #modified
class BM25FScorer(AScorer):

    def __init__(self, idf, query_dict, params, query_weight_scheme=None, doc_weight_scheme=None): #modified
        super().__init__(idf, query_weight_scheme=query_weight_scheme, doc_weight_scheme=doc_weight_scheme) #modified
        self.query_dict = query_dict

        self.url_weight = params['url_weight']
        self.title_weight  = params['title_weight']
        self.body_hits_weight = params['body_hits_weight']
        self.header_weight = params['header_weight']
        self.anchor_weight = params['anchor_weight']
        # bm25 specific weights
        self.b_url = params['b_url']
        self.b_title = params['b_title']
        self.b_header = params['b_header']
        self.b_body_hits = params['b_body_hits']
        self.b_anchor = params['b_anchor']
        self.k1 = params['k1']
        self.pagerank_lambda = params['pagerank_lambda']
        self.pagerank_lambda_prime = params['pagerank_lambda_prime']

        # BM25F data structures feel free to modify these
        # Document -> field -> length
        self.length = {}
        self.avg_length = {}
        self.pagerank_scores = {}

        self.calc_avg_length()

    def calc_avg_length(self):
        """ Set up average lengths for BM25F, also handling PageRank. 
        You need to 
        Initialize any data structures needed.
        Perform any preprocessing you would like to do on the fields.
        Handle pagerank
        Accumulate lengths of fields in documents. 
        Hint: You could use query_dict
        """
        ### Begin your code
        totals = Counter()
        seen = set()
        for documents in self.query_dict.values():
            for doc in documents.values():
                lengths = {
                    'url': len(self.parse_url(doc.url, token=True)),
                    'title': len((doc.title or '').split()), 'body_hits': doc.body_length,
                    'header': sum(len(h.split()) for h in doc.headers or []),
                    'anchor': sum(len(a.split()) * count for a, count in (doc.anchors or {}).items()),
                }
                self.length[doc] = lengths
                if doc.url not in seen:
                    totals.update(lengths)
                    seen.add(doc.url)
        self.avg_length = {f: totals[f] / max(1, len(seen)) for f in self.TFTYPES}
        ### End your code

    def get_net_score(self, q, query_vec, d, doc_vec):
        """ Compute the overall score using above equation
        Args:
            q (Query) : the query
            query_vec (dict) : the query vector
            d (Document) : the document
            doc_vec (dict) : the doc vector
        Return:
            score (float) : the net score
        """
        ### Begin your code
        score = self.pagerank_lambda * math.log(self.pagerank_lambda_prime + d.pagerank)
        for term, idf_weight in query_vec.items():
            weight = sum(getattr(self, f + '_weight') * doc_vec[f][term] for f in self.TFTYPES)
            if weight:
                score += idf_weight * weight / (self.k1 + weight)
        ### End your code
        return score


    def bm25f_normalize_doc_vec(self, q, d, doc_vec):
        """ Normalize the raw term frequencies in fields in document d 
            using above equation (1).
        Args:
            q (Query) : the query       
            d (Document) : the document
            doc_vec (dict) : the doc vector
        Return: 
            doc_vec (dict) : the doc vector after normalization
        """
        ### Begin your code
        for field, counts in doc_vec.items():
            average = self.avg_length[field]
            b = getattr(self, 'b_' + field)
            scale = 1 - b + b * self.length[d][field] / average if average else 0
            doc_vec[field] = {term: tf / scale if scale else 0 for term, tf in counts.items()}
        return doc_vec
        ### End your code    

    def get_sim_score(self, q, d):
        """ Get the similarity score between a document and a query.
        Args:
            d (Document) : the document
            q (Query) : the query

        Return:
            the similarity score
        """
        query_vec = self.get_query_vector(q)
        # Define normalizattion functon here or directly pass in normalize_func as shown in below cell
        self.doc_weight_scheme['norm'] = self.bm25f_normalize_doc_vec #modified
        norm_doc_vec = self.get_doc_vector(q, d, self.doc_weight_scheme) #modified
        # Normalization
        return self.get_net_score(q, query_vec, d, norm_doc_vec)
