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

try:
    import igraph as ig
    import leidenalg
    IGRAPH_AVAILABLE = True
except ImportError:
    IGRAPH_AVAILABLE = False
    logging.warning("igraph/leidenalg not available; multi-layer Leiden clustering disabled")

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
        # Run model in eval mode without gradient computation for determinism and efficiency
        self.model.eval()
        with torch.no_grad():
            inputs = self.tokenizer(text1, text2, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
            outputs = self.model(**inputs)
            logits = outputs.logits
            # DeBERTa-MNLI label order: [0=contradiction, 1=neutral, 2=entailment]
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
        prompt += "Does Possible Answer 1 semantically entail Possible Answer 2? Respond only with entailment, contradiction, or neutral.\n"
        prompt += "Response:"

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
        id_log_likelihoods = np.array([log_likelihoods[i] for i in id_indices])
        if agg == 'sum_normalized':
            # Normalize by total log probability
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


def get_semantic_ids_multiplex_leiden(
    strings_list,
    embeddings,
    deberta_model,
    example=None,
    layer_weights=(1.0, 1.0, 0.6, 1.0),
    seed=42
):
    """Multi-layer Leiden clustering using igraph.
    
    Builds a 4-layer multiplex graph:
    - Layer 0 (SBERT): cosine similarity of embeddings
    - Layer 1 (Entailment): probability of entailment from DeBERTa
    - Layer 2 (Neutral): probability of neutral from DeBERTa
    - Layer 3 (Non-contradiction): 1 - contradiction probability
    
    Uses Leiden algorithm for clustering. Fails if igraph/leidenalg unavailable.
    
    Args:
        strings_list: List of response strings
        embeddings: SBERT embeddings (n_samples, embedding_dim)
        deberta_model: Entailment model for computing probabilities
        example: Optional example for DeBERTa computation
        layer_weights: Tuple of weights for each layer (SBERT, Entailment, Neutral, Non-contradiction)
        seed: Random seed for reproducibility
        
    Returns:
        semantic_ids: cluster assignment [0..K-1]
        graph_info: dict with edges, weights, embeddings, partition info
    """
    
    if not IGRAPH_AVAILABLE:
        logging.error("igraph/leidenalg not available; multiplex Leiden clustering disabled")
        return None, {'error': 'igraph/leidenalg not available'}
    
    n = len(strings_list)
    if n < 2:
        return [0] * n, {'error': 'Too few samples for graph clustering'}
    
    np.random.seed(seed)
    
    try:
        # Layer 0: SBERT cosine similarity
        embeddings_normalized = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
        similarity_matrix = cosine_similarity(embeddings_normalized)
        np.fill_diagonal(similarity_matrix, 0)
        similarity_matrix = (similarity_matrix + 1) / 2.0  # Map [-1,1] to [0,1]
        
        # Layers 1-3: DeBERTa probabilities
        deberta_scores = np.zeros((n, n, 3))  # [entail, neutral, contradict]
        
        for i in range(n):
            for j in range(i+1, n):
                try:
                    if hasattr(deberta_model, 'get_implication_proba'):
                        pvec_ij = deberta_model.get_implication_proba(strings_list[i], strings_list[j], example=example)
                        pvec_ji = deberta_model.get_implication_proba(strings_list[j], strings_list[i], example=example)
                        p_e = float((pvec_ij[0] + pvec_ji[0]) / 2.0)
                        p_n = float((pvec_ij[1] + pvec_ji[1]) / 2.0)
                        p_c = float((pvec_ij[2] + pvec_ji[2]) / 2.0)
                    else:
                        score_ij = deberta_model.check_implication(strings_list[i], strings_list[j], example=example)
                        score_ji = deberta_model.check_implication(strings_list[j], strings_list[i], example=example)
                        p_e = (1.0 if score_ij == 2 else 0.0) + (1.0 if score_ji == 2 else 0.0)
                        p_e /= 2.0
                        p_n = (1.0 if score_ij == 1 else 0.0) + (1.0 if score_ji == 1 else 0.0)
                        p_n /= 2.0
                        p_c = (1.0 if score_ij == 0 else 0.0) + (1.0 if score_ji == 0 else 0.0)
                        p_c /= 2.0
                    
                    deberta_scores[i, j] = [p_e, p_n, p_c]
                    deberta_scores[j, i] = [p_e, p_n, p_c]
                except Exception as e:
                    logging.warning(f"DeBERTa check_implication failed for ({i},{j}): {e}")
                    deberta_scores[i, j] = [0.0, 0.0, 0.0]
                    deberta_scores[j, i] = [0.0, 0.0, 0.0]
        
        # Prepare layer weights
        w0 = similarity_matrix
        w1 = deberta_scores[:, :, 0]  # Entailment
        w2 = deberta_scores[:, :, 1]  # Neutral
        w3 = 1.0 - deberta_scores[:, :, 2]  # Non-contradiction
        
        # Handle NaN/inf
        w0 = np.nan_to_num(w0, nan=0.0, posinf=1.0, neginf=0.0)
        w1 = np.nan_to_num(w1, nan=0.0, posinf=1.0, neginf=0.0)
        w2 = np.nan_to_num(w2, nan=0.0, posinf=1.0, neginf=0.0)
        w3 = np.nan_to_num(w3, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Build igraph multiplex
        graph = ig.Graph(n, directed=False)
        edges_list = []
        edge_weights_list = [[], [], [], []]
        
        # Create fully connected graph
        for i in range(n):
            for j in range(i+1, n):
                edges_list.append((i, j))
                edge_weights_list[0].append(float(w0[i, j]))
                edge_weights_list[1].append(float(w1[i, j]))
                edge_weights_list[2].append(float(w2[i, j]))
                edge_weights_list[3].append(float(w3[i, j]))
        
        graph.add_edges(edges_list)
        
        # Store edge weights for each layer
        for layer_idx, weights in enumerate(edge_weights_list):
            graph.es[f'weight_layer{layer_idx}'] = weights
        
        logging.info(f"Multi-layer Leiden graph: {n} nodes, {len(edges_list)} edges")
        
        # Compute weighted edge weights across layers
        total_layer_weight = float(sum(layer_weights)) if sum(layer_weights) > 0 else 1.0
        weighted_weights = []
        for edge_idx in range(graph.ecount()):
            w = (
                layer_weights[0] * graph.es[edge_idx]['weight_layer0'] +
                layer_weights[1] * graph.es[edge_idx]['weight_layer1'] +
                layer_weights[2] * graph.es[edge_idx]['weight_layer2'] +
                layer_weights[3] * graph.es[edge_idx]['weight_layer3']
            ) / total_layer_weight
            weighted_weights.append(float(w))
        
        graph.es['weight'] = weighted_weights
        
        # Try multiplex Leiden if available
        semantic_ids = None
        try:
            if hasattr(leidenalg, 'find_partition_multiplex'):
                # Build one igraph.Graph per layer
                layer_graphs = []
                for layer_idx in range(4):
                    g_layer = ig.Graph(n, edges=edges_list)
                    g_layer.es['weight'] = [float(v) for v in edge_weights_list[layer_idx]]
                    layer_graphs.append(g_layer)
                
                # Run multiplex Leiden
                partition = leidenalg.find_partition_multiplex(
                    layer_graphs,
                    leidenalg.RBConfigurationVertexPartition,
                    layer_weights=layer_weights,
                    seed=seed
                )
                semantic_ids = partition.membership
        except Exception:
            semantic_ids = None
        
        # Fallback to single-layer weighted Leiden
        if semantic_ids is None:
            partition = leidenalg.find_partition(
                graph,
                leidenalg.RBConfigurationVertexPartition,
                weights='weight',
                seed=seed
            )
            semantic_ids = partition.membership
        
        # Remap cluster IDs to contiguous [0..K-1]
        unique_ids = sorted(set(semantic_ids))
        remap = {old: new for new, old in enumerate(unique_ids)}
        semantic_ids = [remap[cid] for cid in semantic_ids]
        
        graph_info = {
            'graph': graph,
            'embeddings': embeddings,
            'similarity_matrix': similarity_matrix,
            'deberta_scores': deberta_scores,
            'semantic_ids': semantic_ids,
            'edge_weights': [edge_weights_list[i] for i in range(4)],
            'edges': edges_list,
            'layer_weights': layer_weights,
            'n_clusters': len(unique_ids),
        }
        
        return semantic_ids, graph_info
        
    except Exception as e:
        logging.error(f"Multi-layer Leiden clustering failed: {e}")
        import traceback
        traceback.print_exc()
        return None, {'error': str(e)}


def _get_entailment_probability(model, text1, text2, example=None):
    """Extract entailment probability from DeBERTa model.
    
    Args:
        model: Entailment model (EntailmentDeberta, EntailmentGPT4, etc.)
        text1: First text
        text2: Second text
        example: Optional example for LLM-based models
        
    Returns:
        Probability of entailment (float in [0, 1])
    """
    try:
        if isinstance(model, EntailmentDeberta):
            # For DeBERTa, extract softmax probability of entailment class (index 2)
            model.model.eval()
            with torch.no_grad():
                inputs = model.tokenizer(text1, text2, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
                outputs = model.model(**inputs)
                logits = outputs.logits
                probs = F.softmax(logits, dim=1)[0]  # Softmax over classes
                # DeBERTa label order: [0=contradiction, 1=neutral, 2=entailment]
                p_entail = float(probs[2].cpu().item())
                return p_entail
        else:
            # For LLM-based models, fall back to binary score interpretation
            score = model.check_implication(text1, text2, example=example)
            return 1.0 if score == 2 else (0.5 if score == 1 else 0.0)
    except Exception as e:
        logging.warning(f"_get_entailment_probability failed: {e}")
        return 0.0


def _get_deberta_probabilities(model, text1, text2, example=None):
    """Extract all three DeBERTa classification probabilities.
    
    Args:
        model: Entailment model (EntailmentDeberta, EntailmentGPT4, etc.)
        text1: First text
        text2: Second text
        example: Optional example for LLM-based models
        
    Returns:
        Tuple of (p_contradiction, p_neutral, p_entailment) each in [0, 1]
    """
    try:
        if isinstance(model, EntailmentDeberta):
            # For DeBERTa, extract all softmax probabilities
            model.model.eval()
            with torch.no_grad():
                inputs = model.tokenizer(text1, text2, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
                outputs = model.model(**inputs)
                logits = outputs.logits
                probs = F.softmax(logits, dim=1)[0]  # Softmax over classes
                # DeBERTa label order: [0=contradiction, 1=neutral, 2=entailment]
                p_contradiction = float(probs[0].cpu().item())
                p_neutral = float(probs[1].cpu().item())
                p_entailment = float(probs[2].cpu().item())
                return p_contradiction, p_neutral, p_entailment
        else:
            # For LLM-based models, fall back to binary score interpretation
            score = model.check_implication(text1, text2, example=example)
            if score == 2:
                return 0.0, 0.0, 1.0
            elif score == 1:
                return 0.0, 1.0, 0.0
            else:
                return 1.0, 0.0, 0.0
    except Exception as e:
        logging.warning(f"_get_deberta_probabilities failed: {e}")
        return 0.0, 0.0, 0.0


def compute_von_neumann_entropy(embeddings, deberta_model, strings_list, example=None):
    """Compute graph von Neumann entropy using embedding projection.
    
    Method:
    1. Build adjacency matrix A from DeBERTa entailment scores
    2. Form embedding matrix E (n×d) from SBERT embeddings
    3. Compute P = E^T A E (projects adjacency through embedding space)
    4. Normalize P by dividing by trace: P_norm = P / Tr(P)
    5. Extract eigenvalues λ_i of P_norm
    6. Von Neumann entropy: S = -∑ λ_i log λ_i
    
    Args:
        embeddings: SBERT embeddings (n_samples, embedding_dim)
        deberta_model: Entailment model with check_implication() method
        strings_list: List of response strings
        example: Optional example for DeBERTa computation
        
    Returns:
        von_neumann_entropy: float, or NaN on error
        graph_info: dict with adjacency, P matrix, eigenvalues, and computation details
    """
    n = len(strings_list)
    if n < 2:
        return np.nan, {'error': 'Too few samples for graph'}
    
    try:
        # Step 1: Build adjacency matrix A using DeBERTa entailment probabilities
        adjacency_matrix = np.zeros((n, n))
        pairwise_scores = []  # Store detailed pairwise information
        
        for i in range(n):
            for j in range(i+1, n):
                try:
                    # Get all three DeBERTa probabilities both directions
                    p_contra_ij, p_neut_ij, p_entail_ij = _get_deberta_probabilities(deberta_model, strings_list[i], strings_list[j], example)
                    p_contra_ji, p_neut_ji, p_entail_ji = _get_deberta_probabilities(deberta_model, strings_list[j], strings_list[i], example)
                    
                    # Average bidirectional probabilities
                    p_entail = (p_entail_ij + p_entail_ji) / 2.0
                    p_neut = (p_neut_ij + p_neut_ji) / 2.0
                    p_contra = (p_contra_ij + p_contra_ji) / 2.0
                    
                    adjacency_matrix[i, j] = p_entail
                    adjacency_matrix[j, i] = p_entail  # Symmetric
                    
                    # Store pairwise information with all three scores
                    pairwise_scores.append({
                        'pair': (i, j),
                        'response_i': strings_list[i],
                        'response_j': strings_list[j],
                        'entail_ij': float(p_entail_ij),
                        'neutral_ij': float(p_neut_ij),
                        'contradict_ij': float(p_contra_ij),
                        'entail_ji': float(p_entail_ji),
                        'neutral_ji': float(p_neut_ji),
                        'contradict_ji': float(p_contra_ji),
                        'entail_avg': float(p_entail),
                        'neutral_avg': float(p_neut),
                        'contradict_avg': float(p_contra)
                    })
                    
                except Exception as e:
                    logging.warning(f"DeBERTa probability extraction failed for ({i},{j}): {e}")
                    adjacency_matrix[i, j] = 0.0
                    adjacency_matrix[j, i] = 0.0
                    pairwise_scores.append({
                        'pair': (i, j),
                        'response_i': strings_list[i],
                        'response_j': strings_list[j],
                        'entail_ij': 0.0,
                        'neutral_ij': 0.0,
                        'contradict_ij': 0.0,
                        'entail_ji': 0.0,
                        'neutral_ji': 0.0,
                        'contradict_ji': 0.0,
                        'entail_avg': 0.0,
                        'neutral_avg': 0.0,
                        'contradict_avg': 0.0,
                        'error': str(e)
                    })
        
        # Ensure no self-loops
        np.fill_diagonal(adjacency_matrix, 0.0)
        
        # Handle NaN/inf in adjacency matrix
        adjacency_matrix = np.nan_to_num(adjacency_matrix, nan=0.0, posinf=1.0, neginf=0.0)
        
        logging.info(f"Adjacency matrix built: {n}×{n}, density={float(adjacency_matrix.sum() / (n*(n-1))):.4f}")
        
        # Check if graph is empty
        if float(adjacency_matrix.sum()) < 1e-12:
            logging.warning("Von Neumann entropy: adjacency matrix is empty (no edges); returning NaN")
            return np.nan, {
                'adjacency_matrix': adjacency_matrix,
                'error': 'empty_graph'
            }
        
        # Step 2: Form embedding matrix E as pairwise cosine similarity (n×n)
        # This keeps matrix dimensions aligned with number of responses, not embedding dim.
        embeddings_normalized = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
        similarity_matrix = cosine_similarity(embeddings_normalized)
        # Ensure self-similarity is 1 and handle numerical issues
        np.fill_diagonal(similarity_matrix, 1.0)
        similarity_matrix = np.nan_to_num(similarity_matrix, nan=0.0, posinf=1.0, neginf=-1.0)
        E = similarity_matrix.astype(np.float64)
        d = E.shape[1]
        
        # Step 3: Compute P = E^T A E
        P = E.T @ adjacency_matrix @ E  # Shape: (d, d)
        
        logging.info(f"Projection matrix P computed: {P.shape}")
        
        # Step 4: Normalize P by dividing by trace
        trace_P = np.trace(P)
        
        if np.abs(trace_P) < 1e-12:
            logging.warning("Von Neumann entropy: P has near-zero trace; returning NaN")
            return np.nan, {
                'adjacency_matrix': adjacency_matrix,
                'P_matrix': P,
                'trace_P': trace_P,
                'error': 'zero_trace'
            }
        
        P_normalized = P / trace_P
        
        logging.info(f"Normalized P: trace(P)={trace_P:.6f}, trace(P_norm)={np.trace(P_normalized):.6f}")
        
        # Step 5: Extract eigenvalues of P_normalized
        eigenvalues = np.linalg.eigvalsh(P_normalized)  # Real eigenvalues only (symmetric matrix)
        
        # Ensure eigenvalues are non-negative (numerical tolerance)
        eigenvalues = np.clip(eigenvalues, 0.0, None)
        
        # Normalize eigenvalues to form probability distribution
        # (they should already sum to trace=1, but enforce it)
        eigenvalues = eigenvalues / (eigenvalues.sum() + 1e-12)
        
        logging.info(f"Eigenvalues: min={eigenvalues.min():.6f}, max={eigenvalues.max():.6f}, sum={eigenvalues.sum():.6f}")
        
        # Step 6: Compute von Neumann entropy: S = -∑ λ_i log λ_i
        epsilon = 1e-12
        valid_eigenvalues = eigenvalues[eigenvalues > epsilon]
        
        if len(valid_eigenvalues) == 0:
            von_neumann_entropy = 0.0
        else:
            von_neumann_entropy = -np.sum(valid_eigenvalues * np.log(valid_eigenvalues))
        
        graph_info = {
            'adjacency_matrix': adjacency_matrix,
            'pairwise_deberta_scores': pairwise_scores,
            'embedding_matrix': E,
            'P_matrix': P,
            'P_normalized': P_normalized,
            'trace_P': trace_P,
            'eigenvalues': eigenvalues,
            'von_neumann_entropy': float(von_neumann_entropy),
            'n_nodes': n,
            'embedding_dim': d,
            'is_psd': np.all(eigenvalues >= -1e-10),
        }
        
        logging.info(f"Von Neumann entropy: {von_neumann_entropy:.4f}")
        
        return float(von_neumann_entropy), graph_info
        
    except Exception as e:
        logging.error(f"Von Neumann entropy computation failed: {e}")
        import traceback
        traceback.print_exc()
        return np.nan, {'error': str(e)}


def compute_embedding_backup_von_neumann_entropy(embeddings, deberta_model, strings_list, example=None):
    """Compute adaptive von Neumann entropy: embedding-based if DeBERTa scores are weak.
    
    Decision logic:
    1. Compute DeBERTa probabilities for all pairs
    2. For each pair, find max score across (entailment, neutral, contradiction)
    3. Count pairs with max_score < 0.6 (weak confidence)
    4. If ≥20% of pairs are weak: use embedding cosine similarity matrix directly
    5. Otherwise: use DeBERTa adjacency matrix directly
    6. Compute von Neumann entropy directly from eigenvalues: S = -∑ λ_i log λ_i
    
    Args:
        embeddings: SBERT embeddings (n_samples, embedding_dim)
        deberta_model: Entailment model with check_implication() method
        strings_list: List of response strings
        example: Optional example for DeBERTa computation
        
    Returns:
        von_neumann_entropy: float, or NaN on error
        graph_info: dict with computation details and method used
    """
    n = len(strings_list)
    
    if n < 2:
        return np.nan, {'error': 'Too few samples for graph'}
    
    try:
        # Step 1: Compute DeBERTa scores for all pairs to assess confidence
        max_scores = []
        
        for i in range(n):
            for j in range(i+1, n):
                try:
                    p_contra_ij, p_neut_ij, p_entail_ij = _get_deberta_probabilities(deberta_model, strings_list[i], strings_list[j], example)
                    p_contra_ji, p_neut_ji, p_entail_ji = _get_deberta_probabilities(deberta_model, strings_list[j], strings_list[i], example)
                    
                    # Average bidirectional probabilities
                    p_entail = (p_entail_ij + p_entail_ji) / 2.0
                    p_neut = (p_neut_ij + p_neut_ji) / 2.0
                    p_contra = (p_contra_ij + p_contra_ji) / 2.0
                    
                    # Find max score for this pair
                    max_score = max(p_entail, p_neut, p_contra)
                    max_scores.append(max_score)
                    
                except Exception as e:
                    logging.warning(f"DeBERTa probability extraction failed for ({i},{j}): {e}")
                    max_scores.append(0.0)
        
        # Step 2: Check if >= 20% of pairs have weak confidence (max_score < 0.7)
        if len(max_scores) > 0:
            weak_pairs = sum(1 for score in max_scores if score < 0.7)
            weak_ratio = weak_pairs / len(max_scores)
        else:
            weak_ratio = 0.0
        
        logging.info(f"Weak DeBERTa scores: {weak_pairs}/{len(max_scores)} pairs ({weak_ratio*100:.1f}%)")
        
        # Step 3: Decide which matrix to use and build it
        use_embedding = weak_ratio >= 0.2
        
        if use_embedding:
            # Use embedding cosine similarity matrix directly
            logging.info("Using embedding cosine similarity (DeBERTa scores weak)")
            
            embeddings_normalized = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
            matrix = cosine_similarity(embeddings_normalized)
            np.fill_diagonal(matrix, 1.0)
            # Map cosine similarity from [-1, 1] to [0, 1]
            matrix = (matrix + 1.0) / 2.0
            matrix = np.nan_to_num(matrix, nan=0.0, posinf=1.0, neginf=0.0)
            
            method_label = 'embedding_backup'
            
        else:
            # Use DeBERTa entailment adjacency matrix directly
            logging.info("Using DeBERTa adjacency matrix (sufficient confidence)")
            
            matrix = np.zeros((n, n))
            for i in range(n):
                for j in range(i+1, n):
                    try:
                        p_contra_ij, p_neut_ij, p_entail_ij = _get_deberta_probabilities(deberta_model, strings_list[i], strings_list[j], example)
                        p_contra_ji, p_neut_ji, p_entail_ji = _get_deberta_probabilities(deberta_model, strings_list[j], strings_list[i], example)
                        
                        p_entail = (p_entail_ij + p_entail_ji) / 2.0
                        matrix[i, j] = p_entail
                        matrix[j, i] = p_entail
                    except Exception as e:
                        logging.warning(f"DeBERTa probability extraction failed for ({i},{j}): {e}")
                        matrix[i, j] = 0.0
                        matrix[j, i] = 0.0
            
            np.fill_diagonal(matrix, 1.0)
            matrix = np.nan_to_num(matrix, nan=0.0, posinf=1.0, neginf=0.0)
            
            method_label = 'deberta'
        
        # Check if matrix is empty
        if float(matrix.sum()) < 1e-12:
            logging.warning("Matrix is empty (no edges); returning NaN")
            return np.nan, {
                'matrix': matrix,
                'error': 'empty_graph',
                'method': method_label,
                'weak_ratio': weak_ratio
            }
        
        # Normalize matrix by trace (density matrix normalization)
        trace_matrix = np.trace(matrix)
        if trace_matrix > 1e-12:
            matrix_normalized = matrix / trace_matrix
        else:
            logging.warning("Matrix has near-zero trace; using unnormalized matrix")
            matrix_normalized = matrix
        
        logging.info(f"Matrix trace: {trace_matrix:.6f}, trace(normalized): {np.trace(matrix_normalized):.6f}")
        
        # Step 4: Compute von Neumann entropy from eigenvalues of normalized matrix
        eigenvalues = np.linalg.eigvalsh(matrix_normalized)
        
        # Eigenvalues should be non-negative (small negative values are numerical noise from density matrix)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        
        # Normalize eigenvalues to form probability distribution
        # eigenvalues_sum = eigenvalues.sum()
        # if eigenvalues_sum < 1e-12:
        #     eigenvalues_normalized = eigenvalues
        # else:
        #     eigenvalues_normalized = eigenvalues / eigenvalues_sum
        
        # logging.info(f"Eigenvalues: min={eigenvalues_normalized.min():.6f}, max={eigenvalues_normalized.max():.6f}, sum={eigenvalues_normalized.sum():.6f}")
        
        # Compute von Neumann entropy: S = -∑ λ_i log λ_i
        epsilon = 1e-12
        valid_eigenvalues = eigenvalues[eigenvalues > epsilon]
        
        if len(valid_eigenvalues) == 0:
            von_neumann_entropy = 0.0
        else:
            von_neumann_entropy = -np.sum(valid_eigenvalues * np.log(valid_eigenvalues))
        
        graph_info = {
            'matrix': matrix,
            'eigenvalues': eigenvalues,
            'von_neumann_entropy': float(von_neumann_entropy),
            'n_nodes': n,
            'method': method_label,
            'weak_pair_ratio': weak_ratio,
            'weak_pair_count': weak_pairs if len(max_scores) > 0 else 0,
            'total_pairs': len(max_scores),
            'deberta_max_scores': max_scores
        }
        
        logging.info(f"Embedding-backup von Neumann entropy ({method_label}): {von_neumann_entropy:.4f}")
        
        return float(von_neumann_entropy), graph_info
        
    except Exception as e:
        logging.error(f"Embedding-backup von Neumann entropy computation failed: {e}")
        import traceback
        traceback.print_exc()
        return np.nan, {'error': str(e)}


def compute_embedding_von_neumann_entropy(embeddings, strings_list, example=None):
    """Compute von Neumann entropy using only embedding cosine similarity matrix.
    
    Method:
    1. Build cosine similarity matrix from SBERT embeddings (n×n)
    2. Map cosine values from [-1, 1] to [0, 1] range
    3. Normalize by trace (density matrix normalization)
    4. Extract eigenvalues of normalized matrix
    5. Compute von Neumann entropy: S = -∑ λ_i log λ_i
    
    This approach uses pure embedding similarity without any entailment scoring.
    
    Args:
        embeddings: SBERT embeddings (n_samples, embedding_dim)
        strings_list: List of response strings
        example: Optional example for future extensions (unused currently)
        
    Returns:
        von_neumann_entropy: float, or NaN on error
        graph_info: dict with matrix, eigenvalues, and computation details
    """
    n = len(strings_list)
    
    if n < 2:
        return np.nan, {'error': 'Too few samples for graph'}
    
    try:
        # Step 1: Build cosine similarity matrix from SBERT embeddings
        logging.info('Computing embedding cosine similarity matrix')
        
        embeddings_normalized = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12)
        matrix = cosine_similarity(embeddings_normalized)
        
        # Set diagonal to 1.0 (self-similarity)
        np.fill_diagonal(matrix, 1.0)
        
        # Step 2: Map cosine values from [-1, 1] to [0, 1] range
        # cosine_similarity ranges in [-1, 1], map to [0, 1]
        matrix = (matrix + 1.0) / 2.0
        
        # Handle NaN/inf values
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=1.0, neginf=0.0)
        
        logging.info(f"Cosine similarity matrix: shape={matrix.shape}, min={matrix.min():.6f}, max={matrix.max():.6f}, mean={matrix.mean():.6f}")
        
        # Check if matrix is empty
        if float(matrix.sum()) < 1e-12:
            logging.warning("Matrix is empty (no edges); returning NaN")
            return np.nan, {
                'matrix': matrix,
                'error': 'empty_graph',
                'n_nodes': n
            }
        
        # Step 3: Normalize matrix by trace (density matrix normalization)
        trace_matrix = np.trace(matrix)
        if trace_matrix > 1e-12:
            matrix_normalized = matrix / trace_matrix
        else:
            logging.warning("Matrix has near-zero trace; using unnormalized matrix")
            matrix_normalized = matrix
        
        logging.info(f"Matrix trace: {trace_matrix:.6f}, trace(normalized): {np.trace(matrix_normalized):.6f}")
        
        # Step 4: Extract eigenvalues of normalized matrix
        eigenvalues = np.linalg.eigvalsh(matrix_normalized)
        
                
        # Step 5: Compute von Neumann entropy: S = -∑ λ_i log λ_i
        epsilon = 1e-12
        valid_eigenvalues = eigenvalues[eigenvalues > epsilon]
        
        if len(valid_eigenvalues) == 0:
            von_neumann_entropy = 0.0
        else:
            von_neumann_entropy = -np.sum(valid_eigenvalues * np.log(valid_eigenvalues))
        
        graph_info = {
            'matrix': matrix,
            'matrix_normalized': matrix_normalized,
            'eigenvalues': eigenvalues,
            'von_neumann_entropy': float(von_neumann_entropy),
            'n_nodes': n,
            'embedding_dim': embeddings.shape[1],
            'trace': trace_matrix,
            'method': 'embedding_only'
        }
        
        logging.info(f"Embedding von Neumann entropy: {von_neumann_entropy:.4f}")
        
        return float(von_neumann_entropy), graph_info
        
    except Exception as e:
        logging.error(f"Embedding von Neumann entropy computation failed: {e}")
        import traceback
        traceback.print_exc()
        return np.nan, {'error': str(e)}


def compute_deberta_von_neumann_entropy(deberta_model, strings_list, example=None):
    """Compute von Neumann entropy using only DeBERTa entailment probabilities.
    
    Method:
    1. Build adjacency matrix A from DeBERTa entailment probabilities (bidirectional averaging)
    2. Normalize by trace (density matrix normalization)
    3. Extract eigenvalues of normalized matrix
    4. Compute von Neumann entropy: S = -∑ λ_i log λ_i
    
    This approach uses pure DeBERTa classification without any embedding similarity.
    
    Args:
        deberta_model: Entailment model with check_implication() or get_implication_proba() method
        strings_list: List of response strings
        example: Optional example for DeBERTa computation
        
    Returns:
        von_neumann_entropy: float, or NaN on error
        graph_info: dict with adjacency matrix, eigenvalues, and computation details
    """
    n = len(strings_list)
    
    if n < 2:
        return np.nan, {'error': 'Too few samples for graph'}
    
    try:
        # Step 1: Build adjacency matrix from DeBERTa entailment probabilities
        logging.info('Building DeBERTa adjacency matrix')
        
        adjacency_matrix = np.zeros((n, n))
        pairwise_scores = []
        
        for i in range(n):
            for j in range(i+1, n):
                try:
                    # Get DeBERTa entailment probabilities both directions
                    p_contra_ij, p_neut_ij, p_entail_ij = _get_deberta_probabilities(deberta_model, strings_list[i], strings_list[j], example)
                    p_contra_ji, p_neut_ji, p_entail_ji = _get_deberta_probabilities(deberta_model, strings_list[j], strings_list[i], example)
                    
                    # Average bidirectional entailment probabilities
                    p_entail = (p_entail_ij + p_entail_ji) / 2.0
                    p_neut = (p_neut_ij + p_neut_ji) / 2.0
                    p_contra = (p_contra_ij + p_contra_ji) / 2.0
                    
                    # Use entailment probability as edge weight
                    adjacency_matrix[i, j] = p_entail
                    adjacency_matrix[j, i] = p_entail  # Symmetric
                    
                    # Store pairwise information
                    pairwise_scores.append({
                        'pair': (i, j),
                        'response_i': strings_list[i],
                        'response_j': strings_list[j],
                        'entail_ij': float(p_entail_ij),
                        'neutral_ij': float(p_neut_ij),
                        'contradict_ij': float(p_contra_ij),
                        'entail_ji': float(p_entail_ji),
                        'neutral_ji': float(p_neut_ji),
                        'contradict_ji': float(p_contra_ji),
                        'entail_avg': float(p_entail),
                        'neutral_avg': float(p_neut),
                        'contradict_avg': float(p_contra)
                    })
                    
                except Exception as e:
                    logging.warning(f"DeBERTa probability extraction failed for ({i},{j}): {e}")
                    adjacency_matrix[i, j] = 0.0
                    adjacency_matrix[j, i] = 0.0
                    pairwise_scores.append({
                        'pair': (i, j),
                        'response_i': strings_list[i],
                        'response_j': strings_list[j],
                        'entail_ij': 0.0,
                        'neutral_ij': 0.0,
                        'contradict_ij': 0.0,
                        'entail_ji': 0.0,
                        'neutral_ji': 0.0,
                        'contradict_ji': 0.0,
                        'entail_avg': 0.0,
                        'neutral_avg': 0.0,
                        'contradict_avg': 0.0,
                        'error': str(e)
                    })
        
        # Ensure no self-loops
        np.fill_diagonal(adjacency_matrix, 1.0)
        
        # Handle NaN/inf
        adjacency_matrix = np.nan_to_num(adjacency_matrix, nan=0.0, posinf=1.0, neginf=0.0)
        
        logging.info(f"DeBERTa adjacency matrix: shape={adjacency_matrix.shape}, density={float(adjacency_matrix.sum() / (n*(n-1))):.4f}")
        
        # Check if matrix is empty
        if float(adjacency_matrix.sum()) < 1e-12:
            logging.warning("DeBERTa matrix is empty (no edges); returning NaN")
            return np.nan, {
                'adjacency_matrix': adjacency_matrix,
                'error': 'empty_graph',
                'n_nodes': n
            }
        
        # Step 2: Normalize matrix by trace (density matrix normalization)
        trace_matrix = np.trace(adjacency_matrix)
        if trace_matrix > 1e-12:
            matrix_normalized = adjacency_matrix / trace_matrix
        else:
            logging.warning("Matrix has near-zero trace; using unnormalized matrix")
            matrix_normalized = adjacency_matrix
        
        logging.info(f"Matrix trace: {trace_matrix:.6f}, trace(normalized): {np.trace(matrix_normalized):.6f}")
        
        # Step 3: Extract eigenvalues of normalized matrix
        eigenvalues = np.linalg.eigvalsh(matrix_normalized)
        
        # # Eigenvalues should be non-negative (small negative values are numerical noise)
        # eigenvalues = np.maximum(eigenvalues, 0.0)
        
        # # Normalize eigenvalues to form probability distribution
        # eigenvalues_sum = eigenvalues.sum()
        # if eigenvalues_sum < 1e-12:
        #     eigenvalues_normalized = eigenvalues
        # else:
        #     eigenvalues_normalized = eigenvalues / eigenvalues_sum
        
        # logging.info(f"Eigenvalues: min={eigenvalues_normalized.min():.6f}, max={eigenvalues_normalized.max():.6f}, sum={eigenvalues_normalized.sum():.6f}")
        
        # Step 4: Compute von Neumann entropy: S = -∑ λ_i log λ_i
        epsilon = 1e-12
        valid_eigenvalues = eigenvalues[eigenvalues > epsilon]
        
        if len(valid_eigenvalues) == 0:
            von_neumann_entropy = 0.0
        else:
            von_neumann_entropy = -np.sum(valid_eigenvalues * np.log(valid_eigenvalues))
        
        graph_info = {
            'adjacency_matrix': adjacency_matrix,
            'matrix_normalized': matrix_normalized,
            'pairwise_deberta_scores': pairwise_scores,
            'eigenvalues': eigenvalues,
            'von_neumann_entropy': float(von_neumann_entropy),
            'n_nodes': n,
            'trace': trace_matrix,
            'method': 'deberta_only'
        }
        
        logging.info(f"DeBERTa von Neumann entropy: {von_neumann_entropy:.4f}")
        
        return float(von_neumann_entropy), graph_info
        
    except Exception as e:
        logging.error(f"DeBERTa von Neumann entropy computation failed: {e}")
        import traceback
        traceback.print_exc()
        return np.nan, {'error': str(e)}


