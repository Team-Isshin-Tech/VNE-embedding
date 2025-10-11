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
    """SBERT → KMedoids first, then adaptive threshold clustering if silhouette < 0.4. Returns (ids, embeddings)."""
    from sklearn_extra.cluster import KMedoids
    from sklearn.metrics import silhouette_score
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    import string

    logging.info('Started `embedding-clustering (hybrid approach)`!')

    # Preprocess and count tokens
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
        return [], np.zeros((0, 768), dtype=float)  # dummy embedding matrix
    
    # encode once we know n>0
    embeddings = sbert_model.encode(processed, convert_to_numpy=True)

    if n == 1:
        logging.info('FINISHED `embedding-clustering`!')
        return [0], embeddings

    # Step 1: Try KMedoids with automatic K selection
    min_k, max_k = 2, min(10, n - 1)
    if max_k < min_k:
        logging.info('FINISHED `embedding-clustering`!')
        return [0] * n, embeddings

    best_k, best_score = None, -np.inf
    for k in range(min_k, max_k + 1):
        kmedoids = KMedoids(n_clusters=k, metric='cosine', init='k-medoids++', random_state=42)
        labels = kmedoids.fit_predict(embeddings)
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
        return [0] * n, embeddings

    # Get initial KMedoids clustering
    kmedoids = KMedoids(n_clusters=best_k, metric='cosine', init='k-medoids++', random_state=42)
    kmedoids_ids = kmedoids.fit_predict(embeddings)
    
    # Remap KMedoids labels to 0..K-1
    uniq = sorted(set(int(x) for x in kmedoids_ids))
    remap = {old: new for new, old in enumerate(uniq)}
    kmedoids_ids = [remap[int(x)] for x in kmedoids_ids]

    logging.info(f'KMedoids clustering: {best_k} clusters, silhouette = {best_score:.3f}')

    # Step 2: Check if we need adaptive threshold re-clustering
    if best_score >= 0.4:
        logging.info('KMedoids silhouette ≥ 0.4, keeping original clustering')
        logging.info('FINISHED `embedding-clustering`!')
        return kmedoids_ids, embeddings
    
    # Step 3: Apply adaptive threshold clustering for poor silhouette
    logging.info(f'KMedoids silhouette ({best_score:.3f}) < 0.4, applying adaptive threshold clustering')
    
    # Calculate cosine similarity matrix
    similarity_matrix = cosine_similarity(embeddings)
    
    # Adaptive threshold-based clustering
    cluster_ids = [-1] * n  # -1 means unassigned
    next_cluster_id = 0
    
    for i in range(n):
        if cluster_ids[i] == -1:  # If not yet assigned
            # Create new cluster
            cluster_ids[i] = next_cluster_id
            
            # Find similar strings to add to this cluster
            for j in range(i + 1, n):
                if cluster_ids[j] == -1:  # If not yet assigned
                    tokens_i = token_counts[i]
                    tokens_j = token_counts[j]
                    # Use stricter threshold if either string is short
                    adaptive_threshold = 0.90 if (tokens_i <= 3 or tokens_j <= 3) else 0.80
                    
                    if similarity_matrix[i, j] >= adaptive_threshold:
                        cluster_ids[j] = next_cluster_id
                        logging.debug(f'Adaptive clustered "{strings_list[i][:30]}..." with "{strings_list[j][:30]}..." '
                                    f'(sim={similarity_matrix[i, j]:.3f}, threshold={adaptive_threshold:.2f})')
            
            next_cluster_id += 1
    
    # Ensure no unassigned samples
    assert -1 not in cluster_ids
    
    # Remap to ensure contiguous labels (0, 1, 2, ...)
    unique_labels = sorted(set(cluster_ids))
    label_mapping = {old: new for new, old in enumerate(unique_labels)}
    final_ids = [label_mapping[cid] for cid in cluster_ids]
    
    n_clusters_adaptive = len(unique_labels)
    
    # Calculate new silhouette score
    try:
        adaptive_silhouette = silhouette_score(embeddings, final_ids, metric='cosine')
    except:
        adaptive_silhouette = 0.0
    
    logging.info(f'Adaptive clustering: {n_clusters_adaptive} clusters, silhouette = {adaptive_silhouette:.3f}')
    
    
    # Log threshold usage statistics
    short_answers = sum(1 for tc in token_counts if tc <= 3)
    long_answers = n - short_answers
    logging.info(f'Applied strict threshold (0.90) to {short_answers} short answers (≤3 tokens)')
    logging.info(f'Applied lenient threshold (0.80) to {long_answers} long answers (>3 tokens)')
    logging.info('FINISHED `embedding-clustering`!')
    
    return final_ids, embeddings


def get_semantic_ids_embedding_kmedoids(strings_list, sbert_model):
    """SBERT → KMedoids with automatic K (silhouette). Returns (ids, embeddings)."""
    from sklearn_extra.cluster import KMedoids
    from sklearn.metrics import silhouette_score
    import numpy as np
    import string

    logging.info('Started `embedding-clustering (KMedoids)`!')

    # Preprocess
    def preprocess(text):
        text = (text or "").lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        return text.strip()

    processed = [preprocess(s) for s in strings_list]
    n = len(processed)

    # Handle degenerate cases BEFORE encoding
    if n == 0:
        logging.info('FINISHED `embedding-clustering`!')
        return [], np.zeros((0, 768), dtype=float)  # dummy embedding matrix
    # encode once we know n>0
    embeddings = sbert_model.encode(processed, convert_to_numpy=True)

    if n == 1:
        logging.info('FINISHED `embedding-clustering`!')
        return [0], embeddings

    min_k, max_k = 2, min(10, n - 1)
    if max_k < min_k:
        logging.info('FINISHED `embedding-clustering`!')
        return [0] * n, embeddings

    best_k, best_score = None, -np.inf
    for k in range(min_k, max_k + 1):
        kmedoids = KMedoids(n_clusters=k, metric='cosine', init='k-medoids++', random_state=42)
        labels = kmedoids.fit_predict(embeddings)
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
        return [0] * n, embeddings

    kmedoids = KMedoids(n_clusters=best_k, metric='cosine', init='k-medoids++', random_state=42)
    raw_ids = kmedoids.fit_predict(embeddings)

    # Remap labels to 0..K-1
    uniq = sorted(set(int(x) for x in raw_ids))
    remap = {old: new for new, old in enumerate(uniq)}
    ids = [remap[int(x)] for x in raw_ids]

    logging.info('FINISHED `embedding-clustering`!')
    return ids, embeddings


def post_process_low_silhouette_clusters(semantic_ids, embeddings, silhouette_threshold=0.4, 
                                       min_cluster_size=2, max_iterations=3, aggressive_threshold=0.2):
    """
    Post-process clustering results to improve clusters with low silhouette scores.
    
    Args:
        semantic_ids: List of cluster IDs for each sample
        embeddings: Embeddings matrix (n_samples, n_features)
        silhouette_threshold: Minimum acceptable silhouette score (default: 0.4)
        min_cluster_size: Minimum samples required in a cluster
        max_iterations: Maximum number of post-processing iterations
        
    Returns:
        improved_ids: Updated cluster IDs
        improvement_log: Dictionary with improvement statistics
    """
    from sklearn.metrics import silhouette_samples, silhouette_score
    from sklearn_extra.cluster import KMedoids
    from sklearn.cluster import DBSCAN
    import numpy as np
    
    logging.info(f'Starting post-processing for clusters with silhouette < {silhouette_threshold}')
    
    n_samples = len(semantic_ids)
    if n_samples < 3:
        logging.info('Not enough samples for post-processing')
        return semantic_ids, {'iterations': 0, 'improvements': 0}
    
    improved_ids = semantic_ids.copy()
    improvement_log = {'iterations': 0, 'improvements': 0, 'strategies_used': []}
    
    for iteration in range(max_iterations):
        improvement_log['iterations'] += 1
        n_clusters = len(set(improved_ids))
        
        if n_clusters < 2:
            break
            
        # Calculate per-sample silhouette scores
        try:
            sil_samples = silhouette_samples(embeddings, improved_ids, metric='cosine')
            overall_silhouette = np.mean(sil_samples)
            logging.info(f'Iteration {iteration + 1}: Overall silhouette = {overall_silhouette:.3f}')
        except Exception as e:
            logging.warning(f'Could not compute silhouette scores: {e}')
            break
        
        # Calculate per-cluster average silhouette scores
        cluster_silhouettes = {}
        for cluster_id in set(improved_ids):
            mask = np.array(improved_ids) == cluster_id
            if np.sum(mask) > 1:  # Need at least 2 samples
                cluster_silhouettes[cluster_id] = np.mean(sil_samples[mask])
        
        # Find clusters with low silhouette scores
        low_quality_clusters = [
            cluster_id for cluster_id, score in cluster_silhouettes.items()
            if score < silhouette_threshold
        ]
        
        # Find very poor quality clusters that need aggressive treatment
        very_poor_clusters = [
            cluster_id for cluster_id, score in cluster_silhouettes.items()
            if score < aggressive_threshold
        ]
        
        if not low_quality_clusters:
            logging.info('All clusters meet silhouette threshold')
            break
            
        logging.info(f'Found {len(low_quality_clusters)} low-quality clusters: {low_quality_clusters}')
        if very_poor_clusters:
            logging.info(f'Found {len(very_poor_clusters)} very poor clusters (< {aggressive_threshold}): {very_poor_clusters}')
        
        made_improvement = False
        
        # Strategy 1: Split low-quality clusters (any size >= 2)
        # Prioritize very poor clusters first
        clusters_to_split = very_poor_clusters + [c for c in low_quality_clusters if c not in very_poor_clusters]
        
        for cluster_id in clusters_to_split:
            cluster_mask = np.array(improved_ids) == cluster_id
            cluster_size = np.sum(cluster_mask)
            
            if cluster_size >= 2:  # Split any cluster with at least 2 samples
                cluster_embeddings = embeddings[cluster_mask]
                cluster_indices = np.where(cluster_mask)[0]
                
                # Try to split into 2 subclusters
                try:
                    kmedoids = KMedoids(n_clusters=2, metric='cosine', init='k-medoids++', random_state=42)
                    subcluster_labels = kmedoids.fit_predict(cluster_embeddings)
                    
                    # Check if split improves silhouette
                    try:
                        new_silhouette = silhouette_score(cluster_embeddings, subcluster_labels, metric='cosine')
                        current_cluster_silhouette = cluster_silhouettes[cluster_id]
                        
                        # More aggressive splitting for very poor clusters
                        improvement_needed = 0.05 if cluster_id in very_poor_clusters else 0.0
                        
                        if new_silhouette > current_cluster_silhouette + improvement_needed:
                            # Assign new cluster IDs
                            max_cluster_id = max(improved_ids)
                            for i, sublabel in enumerate(subcluster_labels):
                                if sublabel == 1:  # Second subcluster gets new ID
                                    improved_ids[cluster_indices[i]] = max_cluster_id + 1
                            
                            improvement_log['improvements'] += 1
                            improvement_log['strategies_used'].append(f'split_cluster_{cluster_id}')
                            made_improvement = True
                            logging.info(f'Split cluster {cluster_id}: {current_cluster_silhouette:.3f} → {new_silhouette:.3f}')
                    except Exception:
                        continue
                except Exception:
                    continue
        
        # Strategy 2: Merge similar clusters with low silhouette (any size)
        mergeable_clusters = low_quality_clusters.copy()  # Consider all low-quality clusters for merging
        
        if len(mergeable_clusters) >= 2:
            # Find pairs of clusters to potentially merge based on similarity
            from scipy.spatial.distance import cdist
            
            for i, cluster_a in enumerate(mergeable_clusters):
                for cluster_b in mergeable_clusters[i+1:]:
                    mask_a = np.array(improved_ids) == cluster_a
                    mask_b = np.array(improved_ids) == cluster_b
                    
                    embeddings_a = embeddings[mask_a]
                    embeddings_b = embeddings[mask_b]
                    
                    # Calculate average distance between clusters
                    distances = cdist(embeddings_a, embeddings_b, metric='cosine')
                    avg_distance = np.mean(distances)
                    
                    # Calculate distance threshold dynamically based on all pairwise distances
                    all_distances = cdist(embeddings, embeddings, metric='cosine')
                    # Use median distance as threshold for "close" clusters
                    distance_threshold = np.median(all_distances[all_distances > 0])
                    
                    # If clusters are closer than median distance, try merging
                    if avg_distance < distance_threshold:
                        # Temporarily merge and check silhouette
                        temp_ids = improved_ids.copy()
                        for idx in range(len(temp_ids)):
                            if temp_ids[idx] == cluster_b:
                                temp_ids[idx] = cluster_a
                        
                        try:
                            # Calculate silhouette for merged cluster
                            merged_mask = np.array(temp_ids) == cluster_a
                            if np.sum(merged_mask) >= 2:
                                merged_silhouette = silhouette_score(embeddings, temp_ids, metric='cosine')
                                current_silhouette = silhouette_score(embeddings, improved_ids, metric='cosine')
                                
                                # More lenient merging criterion
                                if merged_silhouette >= current_silhouette - 0.05:  # Allow slight decrease if clusters are very similar
                                    improved_ids = temp_ids
                                    improvement_log['improvements'] += 1
                                    improvement_log['strategies_used'].append(f'merge_clusters_{cluster_a}_{cluster_b}')
                                    made_improvement = True
                                    logging.info(f'Merged clusters {cluster_a} and {cluster_b}: avg_dist={avg_distance:.3f}, threshold={distance_threshold:.3f}')
                                    break
                        except Exception:
                            continue
                if made_improvement:
                    break
        
        # Strategy 3: Use DBSCAN for outlier detection and reclassification
        if not made_improvement and len(low_quality_clusters) > 0:
            try:
                # Apply DBSCAN to identify outliers
                dbscan = DBSCAN(eps=0.5, min_samples=2)
                dbscan_labels = dbscan.fit_predict(embeddings)
                
                # Find outliers (label = -1)
                outlier_mask = dbscan_labels == -1
                if np.any(outlier_mask):
                    # Reassign outliers to nearest cluster centroid
                    cluster_centroids = {}
                    for cluster_id in set(improved_ids):
                        cluster_mask = np.array(improved_ids) == cluster_id
                        if np.sum(cluster_mask) > 0:
                            cluster_centroids[cluster_id] = np.mean(embeddings[cluster_mask], axis=0)
                    
                    outlier_indices = np.where(outlier_mask)[0]
                    for outlier_idx in outlier_indices:
                        outlier_embedding = embeddings[outlier_idx]
                        
                        # Find closest cluster centroid
                        min_distance = float('inf')
                        closest_cluster = improved_ids[outlier_idx]
                        
                        for cluster_id, centroid in cluster_centroids.items():
                            # Use cosine distance for consistency
                            from sklearn.metrics.pairwise import cosine_distances
                            distance = cosine_distances([outlier_embedding], [centroid])[0][0]
                            if distance < min_distance:
                                min_distance = distance
                                closest_cluster = cluster_id
                        
                        if closest_cluster != improved_ids[outlier_idx]:
                            improved_ids[outlier_idx] = closest_cluster
                            made_improvement = True
                    
                    if made_improvement:
                        improvement_log['improvements'] += 1
                        improvement_log['strategies_used'].append('outlier_reassignment')
                        logging.info('Reassigned outliers to nearest clusters')
            except Exception as e:
                logging.warning(f'DBSCAN outlier detection failed: {e}')
        
        if not made_improvement:
            logging.info('No further improvements possible')
            break
    
    # Remap labels to ensure contiguity (0, 1, 2, ..., K-1)
    # This is critical because downstream logsumexp_by_id() expects contiguous labels
    unique_labels = sorted(set(improved_ids))
    label_mapping = {old_label: new_label for new_label, old_label in enumerate(unique_labels)}
    improved_ids = [label_mapping[label] for label in improved_ids]
    
    logging.info(f'Remapped labels to ensure contiguity: {len(unique_labels)} clusters, labels 0-{len(unique_labels)-1}')
    
    # Final silhouette score (after remapping)
    try:
        final_silhouette = silhouette_score(embeddings, improved_ids, metric='cosine')
        original_silhouette = silhouette_score(embeddings, semantic_ids, metric='cosine')
        improvement_log['original_silhouette'] = original_silhouette
        improvement_log['final_silhouette'] = final_silhouette
        improvement_log['silhouette_improvement'] = final_silhouette - original_silhouette
        improvement_log['final_clusters'] = len(unique_labels)
        
        logging.info(f'Post-processing complete: {original_silhouette:.3f} → {final_silhouette:.3f} '
                    f'(+{improvement_log["silhouette_improvement"]:.3f})')
    except Exception:
        pass
    
    return improved_ids, improvement_log


def get_semantic_ids_embedding_with_postprocessing(strings_list, sbert_model, 
                                                  silhouette_threshold=0.4, 
                                                  enable_postprocessing=True,
                                                  aggressive_threshold=0.2):
    """
    Enhanced version of get_semantic_ids_embedding with post-processing for low-quality clusters.
    
    Args:
        strings_list: List of strings to cluster
        sbert_model: Sentence transformer model
        silhouette_threshold: Minimum acceptable silhouette score for post-processing
        enable_postprocessing: Whether to apply post-processing
        
    Returns:
        semantic_ids: Cluster IDs (potentially improved)
        embeddings: Embeddings matrix  
        processing_info: Dictionary with clustering and post-processing statistics
    """
    # Get initial clustering using adaptive threshold approach
    initial_ids, embeddings = get_semantic_ids_embedding(strings_list, sbert_model)
    
    processing_info = {
        'initial_clusters': len(set(initial_ids)),
        'postprocessing_enabled': enable_postprocessing,
        'postprocessing_applied': False
    }
    
    if not enable_postprocessing or len(embeddings) < 3:
        return initial_ids, embeddings, processing_info
    
    # Calculate initial silhouette score
    try:
        from sklearn.metrics import silhouette_score
        if len(set(initial_ids)) > 1:
            initial_silhouette = silhouette_score(embeddings, initial_ids, metric='cosine')
            processing_info['initial_silhouette'] = initial_silhouette
            
            # Apply post-processing if overall silhouette is low
            if initial_silhouette < silhouette_threshold:
                logging.info(f'Initial silhouette ({initial_silhouette:.3f}) below threshold ({silhouette_threshold}), applying post-processing')
                improved_ids, improvement_log = post_process_low_silhouette_clusters(
                    initial_ids, embeddings, silhouette_threshold, aggressive_threshold=aggressive_threshold
                )
                
                processing_info['postprocessing_applied'] = True
                processing_info['improvement_log'] = improvement_log
                processing_info['final_clusters'] = len(set(improved_ids))
                
                return improved_ids, embeddings, processing_info
    except Exception as e:
        logging.warning(f'Could not calculate initial silhouette score: {e}')
    
    return initial_ids, embeddings, processing_info

# def get_semantic_ids_embedding(strings_list, sbert_model, *, 
#                                use_pca=True, pca_dims=256, 
#                                min_k=2, max_k_cap=10, 
#                                random_state=42):
#     """
#     SBERT → (optional PCA) → L2 normalize → K-Medoids (cosine) with automatic K via silhouette.
#     Returns (ids, emb_used) where emb_used are the vectors actually clustered.
#     """
#     import numpy as np
#     import string
#     from sklearn.preprocessing import normalize
#     from sklearn.decomposition import PCA
#     from sklearn.metrics import silhouette_score
#     from sklearn_extra.cluster import KMedoids

#     logging.info('Started `embedding-clustering (KMedoids)`!')

#     # --- preprocess ---
#     def preprocess(text):
#         text = (text or "").lower()
#         text = text.translate(str.maketrans('', '', string.punctuation))
#         return text.strip()

#     processed = [preprocess(s) for s in strings_list]
#     n = len(processed)
#     if n == 0:
#         logging.info('FINISHED `embedding-clustering` (empty).')
#         return [], np.zeros((0, 768), dtype=float)

#     # --- embeddings ---
#     emb = sbert_model.encode(processed, convert_to_numpy=True)  # shape (n, 768)

#     if n == 1:
#         logging.info('FINISHED `embedding-clustering` (n=1).')
#         return [0], emb

#     # --- optional PCA (safe bounds) ---
#     emb_used = emb
#     if use_pca:
#         d = emb.shape[1]
#         # cannot keep more components than n-1
#         kmax = min(pca_dims, d, max(n - 1, 1))
#         if kmax < d and kmax >= 2:
#             pca = PCA(n_components=kmax, svd_solver='auto', random_state=random_state)
#             emb_used = pca.fit_transform(emb)

#     # --- L2 normalize for cosine ---
#     emb_used = normalize(emb_used, norm='l2', axis=1)

#     # --- search K via silhouette (cosine) ---
#     k_min = min_k
#     k_max = min(max_k_cap, n - 1)
#     if k_max < k_min:
#         logging.info('Not enough points for K>=2; falling back to single cluster.')
#         return [0] * n, emb_used

#     best_k, best_score = None, -np.inf
#     for k in range(k_min, k_max + 1):
#         try:
#             model = KMedoids(n_clusters=k, metric='cosine', init='heuristic',
#                              method='pam', random_state=random_state)
#             labels = model.fit_predict(emb_used)
#             # skip degenerate labelings
#             if len(set(labels)) < 2:
#                 continue
#             score = silhouette_score(emb_used, labels, metric='cosine')
#             if score > best_score:
#                 best_score, best_k = score, k
#         except Exception as e:
#             logging.debug(f'K={k} failed in KMedoids or silhouette: {e}')
#             continue

#     if best_k is None:
#         logging.info('All candidate Ks degenerated; falling back to K=1.')
#         return [0] * n, emb_used

#     # --- final fit with best_k ---
#     model = KMedoids(n_clusters=best_k, metric='cosine', init='heuristic',
#                      method='pam', random_state=random_state)
#     raw_ids = model.fit_predict(emb_used)

#     # remap to 0..K-1
#     uniq = sorted(set(int(x) for x in raw_ids))
#     remap = {old: new for new, old in enumerate(uniq)}
#     ids = [remap[int(x)] for x in raw_ids]

#     logging.info(f'FINISHED `embedding-clustering`! best_k={best_k}, silhouette={best_score:.3f}')
#     return ids, emb_used

# def get_semantic_ids_embedding(strings_list, sbert_model, *,
#                                k_min=1, k_max_cap=10, max_iter=100):
#     """
#     Match the Colab behavior exactly with preprocessing:
#     - text preprocessing to remove punctuations
#     - SBERT encode with normalize_embeddings=True
#     - cosine distance matrix D = 1 - cosine_similarity
#     - PAM (K-Medoids) on precomputed D
#     - choose K via silhouette on precomputed D
#     Returns (ids, emb_used) where emb_used are the normalized embeddings.
#     """
#     import numpy as np
#     import string
#     from sklearn.metrics.pairwise import cosine_similarity
#     from sklearn.metrics import silhouette_score
#     logging.info('Started `embedding-clustering-preprocessed-version (KMedoids)`!')
    
#     # --- preprocessing function ---
#     def preprocess(text):
#         import re
#         text = (text or "").lower()
#         # Keep important punctuation like apostrophes, but remove others
#         text = re.sub(r'[^\w\s\']', ' ', text)
#         # Normalize whitespace
#         text = re.sub(r'\s+', ' ', text)
#         return text.strip()
    
#     # --- helpers (identical to your Colab cell) ---
#     def _assign(D: np.ndarray, medoids: list[int]):
#         M = np.array(medoids, dtype=int)
#         dist_to_m = D[:, M]                     # (n, k)
#         labels = dist_to_m.argmin(axis=1)       # nearest medoid index (0..k-1)
#         cost = float(dist_to_m[np.arange(D.shape[0]), labels].sum())
#         return labels, cost

#     def pam(D: np.ndarray, k: int, max_iter: int = 100):
#         n = D.shape[0]
#         # init: most-central + farthest heuristic
#         medoids = [int(np.argmin(D.sum(axis=1)))]
#         while len(medoids) < k:
#             min_d = np.min(D[:, medoids], axis=1)
#             for idx in np.argsort(-min_d):
#                 if idx not in medoids:
#                     medoids.append(int(idx)); break
#         labels, cost = _assign(D, medoids)
#         it, improved = 0, True
#         while improved and it < max_iter:
#             improved = False
#             best_cost, best_swap = cost, None
#             non_medoids = [i for i in range(n) if i not in medoids]
#             for mi_idx, mi in enumerate(medoids):
#                 for cand in non_medoids:
#                     trial = medoids.copy(); trial[mi_idx] = cand
#                     _, new_cost = _assign(D, trial)
#                     if new_cost + 1e-9 < best_cost:
#                         best_cost, best_swap = new_cost, (mi_idx, cand)
#             if best_swap is not None:
#                 mi_idx, cand = best_swap
#                 medoids[mi_idx] = cand
#                 labels, cost = _assign(D, medoids)
#                 improved = True
#             it += 1
#         return np.array(medoids, dtype=int), labels

#     # --- preprocess and encode (normalized like Colab) ---
#     processed_strings = [preprocess(s) for s in strings_list]
#     n = len(processed_strings)
#     if n == 0:
#         return [], np.zeros((0, 768), dtype=float)
#     emb_used = sbert_model.encode(
#         processed_strings, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
#     )

#     if n == 1:
#         return [0], emb_used

#     # --- distance matrix like Colab ---
#     sim = cosine_similarity(emb_used)   # since normalized, this is dot product
#     D = 1.0 - sim
#     np.fill_diagonal(D, 0.0)

#     # --- choose K via silhouette on precomputed distances ---
#     k_max = min(k_max_cap, n - 1)
#     if k_max < max(2, k_min):
#         return [0] * n, emb_used

#     best_k, best_sil = None, -1.0
#     for k in range(max(2, k_min), k_max + 1):
#         medoids, labels = pam(D, k, max_iter=max_iter)
#         # skip degenerate labelings
#         if len(set(labels)) < 2:
#             continue
#         try:
#             sil = silhouette_score(D, labels, metric="precomputed")
#         except Exception:
#             sil = -1.0
#         if sil > best_sil:
#             best_k, best_sil = k, sil

#     if best_k is None:
#         return [0] * n, emb_used

#     # --- final fit with best_k ---
#     medoids, labels = pam(D, best_k, max_iter=max_iter)

#     # remap to 0..K-1 to be safe
#     uniq = sorted(set(int(x) for x in labels))
#     remap = {old: new for new, old in enumerate(uniq)}
#     ids = [remap[int(x)] for x in labels]
#     return ids, emb_used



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

def logsumexp_by_id_silhouttee(semantic_ids, log_likelihoods, agg='sum_normalized', embeddings=None, lamda=0.2):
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
            sil_samples = silhouette_samples(embeddings, semantic_ids, metric='cosine')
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
