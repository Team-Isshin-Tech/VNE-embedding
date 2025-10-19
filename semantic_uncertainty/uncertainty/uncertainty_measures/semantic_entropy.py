"""Implement semantic entropy."""
import os
import pickle
import logging

import numpy as np
import wandb
import torch
import torch.nn.functional as F

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from uncertainty.models.huggingface_models import HuggingfaceModel
from uncertainty.utils import openai as oai
from uncertainty.utils import utils
from sklearn.metrics.pairwise import cosine_similarity

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class BaseEntailment:
    def save_prediction_cache(self):
        pass


class EntailmentDeberta(BaseEntailment):
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v2-xlarge-mnli", use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            "microsoft/deberta-v2-xlarge-mnli").to(DEVICE)

    def check_implication(self, text1, text2, *args, **kwargs):
        inputs = self.tokenizer(text1, text2, return_tensors="pt").to(DEVICE)
        # The model checks if text1 -> text2, i.e. if text2 follows from text1.
        # check_implication('The weather is good', 'The weather is good and I like you') --> 1
        # check_implication('The weather is good and I like you', 'The weather is good') --> 2
        outputs = self.model(**inputs)
        logits = outputs.logits
        # Deberta-mnli returns `neutral` and `entailment` classes at indices 1 and 2.
        largest_index = torch.argmax(F.softmax(logits, dim=1))  # pylint: disable=no-member
        prediction = largest_index.cpu().item()
        if os.environ.get('DEBERTA_FULL_LOG', False):
            logging.info('Deberta Input: %s -> %s', text1, text2)
            logging.info('Deberta Prediction: %s', prediction)

        return prediction


class EntailmentLLM(BaseEntailment):

    entailment_file = 'entailment_cache.pkl'

    def __init__(self, entailment_cache_id, entailment_cache_only):
        self.prediction_cache = self.init_prediction_cache(entailment_cache_id)
        self.entailment_cache_only = entailment_cache_only

    def init_prediction_cache(self, entailment_cache_id):
        if entailment_cache_id is None:
            return dict()

        logging.info('Restoring prediction cache from %s', entailment_cache_id)

        api = wandb.Api()
        run = api.run(entailment_cache_id)
        run.file(self.entailment_file).download(
            replace=True, exist_ok=False, root=wandb.run.dir)

        with open(f'{wandb.run.dir}/{self.entailment_file}', "rb") as infile:
            return pickle.load(infile)

    def save_prediction_cache(self):
        # Write the dictionary to a pickle file.
        utils.save(self.prediction_cache, self.entailment_file)

    def check_implication(self, text1, text2, example=None):
        if example is None:
            raise ValueError
        prompt = self.equivalence_prompt(text1, text2, example['question'])

        logging.info('%s input: %s', self.name, prompt)

        hashed = oai.md5hash(prompt)
        if hashed in self.prediction_cache:
            logging.info('Restoring hashed instead of predicting with model.')
            response = self.prediction_cache[hashed]
        else:
            if self.entailment_cache_only:
                raise ValueError
            response = self.predict(prompt, temperature=0.02)
            self.prediction_cache[hashed] = response

        logging.info('%s prediction: %s', self.name, response)

        binary_response = response.lower()[:30]
        if 'entailment' in binary_response:
            return 2
        elif 'neutral' in binary_response:
            return 1
        elif 'contradiction' in binary_response:
            return 0
        else:
            logging.warning('MANUAL NEUTRAL!')
            return 1


class EntailmentGPT4(EntailmentLLM):

    def __init__(self, entailment_cache_id, entailment_cache_only):
        super().__init__(entailment_cache_id, entailment_cache_only)
        self.name = 'gpt-4'

    def equivalence_prompt(self, text1, text2, question):

        prompt = f"""We are evaluating answers to the question \"{question}\"\n"""
        prompt += "Here are two possible answers:\n"
        prompt += f"Possible Answer 1: {text1}\nPossible Answer 2: {text2}\n"
        prompt += "Does Possible Answer 1 semantically entail Possible Answer 2? Respond with entailment, contradiction, or neutral."""

        return prompt

    def predict(self, prompt, temperature):
        return oai.predict(prompt, temperature, model=self.name)


class EntailmentGPT35(EntailmentGPT4):

    def __init__(self, entailment_cache_id, entailment_cache_only):
        super().__init__(entailment_cache_id, entailment_cache_only)
        self.name = 'gpt-3.5'


class EntailmentGPT4Turbo(EntailmentGPT4):

    def __init__(self, entailment_cache_id, entailment_cache_only):
        super().__init__(entailment_cache_id, entailment_cache_only)
        self.name = 'gpt-4-turbo'


class EntailmentLlama(EntailmentLLM):

    def __init__(self, entailment_cache_id, entailment_cache_only, name):
        super().__init__(entailment_cache_id, entailment_cache_only)
        self.name = name
        self.model = HuggingfaceModel(
            name, stop_sequences='default', max_new_tokens=30)

    def equivalence_prompt(self, text1, text2, question):

        prompt = f"""We are evaluating answers to the question \"{question}\"\n"""
        prompt += "Here are two possible answers:\n"
        prompt += f"Possible Answer 1: {text1}\nPossible Answer 2: {text2}\n"
        prompt += "Does Possible Answer 1 semantically entail Possible Answer 2? Respond only with entailment, contradiction, or neutral.\n"""
        prompt += "Response:"""

        return prompt

    def predict(self, prompt, temperature):
        predicted_answer, _, _ = self.model.predict(prompt, temperature)
        return predicted_answer


def context_entails_response(context, responses, model):
    votes = []
    for response in responses:
        votes.append(model.check_implication(context, response))
    return 2 - np.mean(votes)

def get_semantic_ids_embedding(strings_list, sbert_model):
    """SBERT → KMedoids first. Returns (ids, embeddings, processing_info)."""
    from sklearn_extra.cluster import KMedoids
    from sklearn.metrics import silhouette_score
    import numpy as np
    import string

    logging.info('Started `embedding-clustering`!')

    # --- preprocess ---
    def preprocess(text):
        text = (text or "").lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        return text.strip()

    def count_tokens(text):
        return len((text or "").split())

    processed = [preprocess(s) for s in strings_list]
    token_counts = [count_tokens(s) for s in strings_list]
    n = len(processed)

    # Handle degenerate cases BEFORE encoding
    if n == 0:
        logging.info('FINISHED `embedding-clustering`!')
        processing_info = {
            'initial_clusters': 0,
            'postprocessing_enabled': False,
            'postprocessing_applied': False,
        }
        return [], np.zeros((0, 768), dtype=float), processing_info

    embeddings = sbert_model.encode(processed, convert_to_numpy=True)
    # embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)

    if n == 1:
        logging.info('FINISHED `embedding-clustering`!')
        processing_info = {
            'initial_clusters': 1,
            'postprocessing_enabled': False,
            'postprocessing_applied': False,
            'initial_silhouette': 1.0,
            'kmedoids_init': 'k-medoids++',
            'kmedoids_max_iter': 600,
            'kmedoids_n_iter': 0,
            'kmedoids_iter_per_k': {},            
        }
        return [0], embeddings, processing_info

    # --- Step 1: KMedoids model selection (PAM + random init) ---
    min_k, max_k = 1, min(10, n)
    if max_k < min_k:
        logging.info('FINISHED `embedding-clustering`!')
        processing_info = {
            'initial_clusters': 1,
            'postprocessing_enabled': False,
            'postprocessing_applied': False,
            'kmedoids_init': 'k-medoids++',
            'kmedoids_max_iter': 600,
            'kmedoids_n_iter': 0,
            'kmedoids_iter_per_k': {},            
        }
        return [0] * n, embeddings, processing_info

    best_k, best_score = None, -np.inf
    kmedoids_iter_per_k = {}

    for k in range(min_k, max_k + 1):
        kmedoids = KMedoids(n_clusters=k, metric='cosine', init='k-medoids++', random_state=42)
        labels = kmedoids.fit_predict(embeddings)
        kmedoids_iter_per_k[k] = int(getattr(kmedoids, 'n_iter_', -1))

        n_labels = len(set(labels))
        if n_labels < 2 or n_labels >= n:
            continue
        try:
            score = silhouette_score(embeddings, labels, metric='cosine')
        except ValueError:
            continue
        if score > best_score:
            best_score, best_k = score, k

    if best_k is None:
        logging.info('All candidate ks degenerated; falling back to K=1.')
        logging.info('FINISHED `embedding-clustering`!')
        processing_info = {
            'initial_clusters': 1,
            'postprocessing_enabled': False,
            'postprocessing_applied': False,
            'kmedoids_init': 'k-medoids++',
            'kmedoids_max_iter': 600,
            'kmedoids_n_iter': 0,
            'kmedoids_iter_per_k': kmedoids_iter_per_k,            
        }
        return [0] * n, embeddings, processing_info

    # --- final fit with best_k ---
    kmedoids = KMedoids(
        n_clusters=best_k,
        metric='cosine',
        init='k-medoids++',
        random_state=42,
        max_iter=600,
    )
    kmedoids_ids = kmedoids.fit_predict(embeddings)
    kmedoids_n_iter_final = int(getattr(kmedoids, 'n_iter_', -1))

    # Remap to 0..K-1
    uniq = sorted(set(int(x) for x in kmedoids_ids))
    remap = {old: new for new, old in enumerate(uniq)}
    kmedoids_ids = [remap[int(x)] for x in kmedoids_ids]

    logging.info(f'KMedoids clustering: {best_k} clusters, silhouette = {best_score:.3f}')

    processing_info = {
        'initial_clusters': len(set(kmedoids_ids)),
        'postprocessing_enabled': False,
        'postprocessing_applied': False,
        'initial_silhouette': best_score,
        'kmedoids_max_iter': 600,
        'kmedoids_init': 'k-medoids++',
        'kmedoids_n_iter': kmedoids_n_iter_final,
        'kmedoids_iter_per_k': kmedoids_iter_per_k,        
    }

    logging.info('Post-processing disabled: returning KMedoids clustering directly')
    logging.info('FINISHED `embedding-clustering ok`!')
    return kmedoids_ids, embeddings, processing_info





def get_semantic_ids_entailment(strings_list, model, strict_entailment=False, example=None):
    """Group list of predictions into semantic meaning."""

    def are_equivalent(text1, text2):

        implication_1 = model.check_implication(text1, text2, example=example)
        implication_2 = model.check_implication(text2, text1, example=example)  # pylint: disable=arguments-out-of-order
        assert (implication_1 in [0, 1, 2]) and (implication_2 in [0, 1, 2])

        if strict_entailment:
            semantically_equivalent = (implication_1 == 2) and (implication_2 == 2)

        else:
            implications = [implication_1, implication_2]
            # Check if none of the implications are 0 (contradiction) and not both of them are neutral.
            semantically_equivalent = (0 not in implications) and ([1, 1] != implications)

        return semantically_equivalent

    # Initialise all ids with -1.
    semantic_set_ids = [-1] * len(strings_list)
    # Keep track of current id.
    next_id = 0
    for i, string1 in enumerate(strings_list):
        # Check if string1 already has an id assigned.
        if semantic_set_ids[i] == -1:
            # If string1 has not been assigned an id, assign it next_id.
            semantic_set_ids[i] = next_id
            for j in range(i+1, len(strings_list)):
                # Search through all remaining strings. If they are equivalent to string1, assign them the same id.
                if are_equivalent(string1, strings_list[j]):
                    semantic_set_ids[j] = next_id
            next_id += 1

    assert -1 not in semantic_set_ids

    return semantic_set_ids

def logsumexp_by_id_silhouttee(semantic_ids, log_likelihoods, agg='sum_normalized', embeddings=None, lamda=0.1):
    """Sum probabilities with the same semantic id.

    Log-Sum-Exp because input and output probabilities in log space.
    """
    unique_ids = sorted(list(set(semantic_ids)))
    assert unique_ids == list(range(len(unique_ids)))
    log_likelihood_per_semantic_id = []

    for uid in unique_ids:
        # Find positions in `semantic_ids` which belong to the active `uid`.
        id_indices = [pos for pos, x in enumerate(semantic_ids) if x == uid]
        # Gather log likelihoods at these indices.
        id_log_likelihoods = np.array([log_likelihoods[i] for i in id_indices])
        if agg == 'sum_normalized':
            log_lik_norm = id_log_likelihoods - np.log(np.sum(np.exp(log_likelihoods)))
            logsumexp_value = np.log(np.sum(np.exp(log_lik_norm)))
        else:
            raise ValueError
        log_likelihood_per_semantic_id.append(logsumexp_value)

    # Convert log-likelihoods to probabilities (softmax)
    log_likelihood_arr = np.array(log_likelihood_per_semantic_id)
    probs = np.exp(log_likelihood_arr - np.max(log_likelihood_arr))
    probs = probs / probs.sum()

    # Integrate silhouette score
    # To do this, we need the embeddings and semantic_ids; so add optional args
    def integrate_with_silhouette(probs, semantic_ids, embeddings, lamda=0.1):
        from sklearn.metrics import silhouette_samples
        n_clusters = len(probs)
        n_samples = len(semantic_ids)
        # Only compute silhouette if at least 2 clusters and 3 samples
        if n_clusters < 2:
            sil_per_cluster = np.ones(n_clusters)
            integrated = probs + lamda * sil_per_cluster
            integrated /= integrated.sum()
            avg_silhouette = 1.0  # Perfect silhouette for single cluster
            return integrated, avg_silhouette
        if n_samples < 3:
            avg_silhouette = 0.0  # Can't compute silhouette with < 3 samples
            return probs, avg_silhouette
        try:
            sil_samples = silhouette_samples(embeddings, semantic_ids, metric='euclidean')
            avg_silhouette = np.mean(sil_samples)  # Overall average silhouette score
        except Exception:
            avg_silhouette = 0.0  # Failed to compute
            return probs, avg_silhouette
        sil_per_cluster = np.zeros(n_clusters)
        for k in range(n_clusters):
            mask = (np.array(semantic_ids) == k)
            if np.any(mask):
                sil_per_cluster[k] = sil_samples[mask].mean()
            else:
                sil_per_cluster[k] = 0.0
        integrated = probs + lamda * sil_per_cluster
        integrated /= integrated.sum()
        return integrated, avg_silhouette

    # If embeddings are provided, integrate silhouette score
    if embeddings is not None:
        integrated_probs, avg_silhouette_score = integrate_with_silhouette(probs, semantic_ids, embeddings, lamda)
        return integrated_probs, avg_silhouette_score
    else:
        return probs, None

    

def logsumexp_by_id(semantic_ids, log_likelihoods, agg='sum_normalized'):
    """Sum probabilities with the same semantic id.

    Log-Sum-Exp because input and output probabilities in log space.
    """
    unique_ids = sorted(list(set(semantic_ids)))
    assert unique_ids == list(range(len(unique_ids)))
    log_likelihood_per_semantic_id = []

    for uid in unique_ids:
        # Find positions in `semantic_ids` which belong to the active `uid`.
        id_indices = [pos for pos, x in enumerate(semantic_ids) if x == uid]
        # Gather log likelihoods at these indices.
        id_log_likelihoods = [log_likelihoods[i] for i in id_indices]
        if agg == 'sum_normalized':
            # log_lik_norm = id_log_likelihoods - np.prod(log_likelihoods)
            log_lik_norm = id_log_likelihoods - np.log(np.sum(np.exp(log_likelihoods)))
            logsumexp_value = np.log(np.sum(np.exp(log_lik_norm)))
        else:
            raise ValueError
        log_likelihood_per_semantic_id.append(logsumexp_value)

    return log_likelihood_per_semantic_id


def predictive_entropy(log_probs):
    """Compute MC estimate of entropy.

    `E[-log p(x)] ~= -1/N sum_i log p(x_i)`, i.e. the average token likelihood.
    """

    entropy = -np.sum(log_probs) / len(log_probs)

    return entropy

def predictive_entropy_rao_silhouette(log_probs):
    # Accepts a probability vector, not log_probs
    mask = log_probs > 0
    entropy = -np.sum(log_probs[mask] * np.log(log_probs[mask]))
    return entropy

def predictive_entropy_rao(log_probs):
    entropy = -np.sum(np.exp(log_probs) * log_probs)
    return entropy


def cluster_assignment_entropy(semantic_ids):
    """Estimate semantic uncertainty from how often different clusters get assigned.

    We estimate the categorical distribution over cluster assignments from the
    semantic ids. The uncertainty is then given by the entropy of that
    distribution. This estimate does not use token likelihoods, it relies soley
    on the cluster assignments. If probability mass is spread of between many
    clusters, entropy is larger. If probability mass is concentrated on a few
    clusters, entropy is small.

    Input:
        semantic_ids: List of semantic ids, e.g. [0, 1, 2, 1].
    Output:
        cluster_entropy: Entropy, e.g. (-p log p).sum() for p = [1/4, 2/4, 1/4].
    """

    n_generations = len(semantic_ids)
    counts = np.bincount(semantic_ids)
    probabilities = counts/n_generations
    assert np.isclose(probabilities.sum(), 1)
    entropy = - (probabilities * np.log(probabilities)).sum()
    return entropy
