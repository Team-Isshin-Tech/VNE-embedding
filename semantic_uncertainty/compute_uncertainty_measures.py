"""Compute uncertainty measures after generating answers."""
from collections import defaultdict
import logging
import os
import pickle
import numpy as np
import wandb

from analyze_results import analyze_run
from uncertainty.data.data_utils import load_ds
from uncertainty.uncertainty_measures.p_ik import get_p_ik
from uncertainty.uncertainty_measures.semantic_entropy import get_semantic_ids_entailment
from uncertainty.uncertainty_measures.semantic_entropy import get_semantic_ids_embedding
from uncertainty.uncertainty_measures.semantic_entropy import get_semantic_ids_multiplex_leiden
from uncertainty.uncertainty_measures.semantic_entropy import compute_von_neumann_entropy
from uncertainty.uncertainty_measures.semantic_entropy import compute_embedding_backup_von_neumann_entropy
from uncertainty.uncertainty_measures.semantic_entropy import compute_embedding_von_neumann_entropy
from uncertainty.uncertainty_measures.semantic_entropy import compute_deberta_von_neumann_entropy
from uncertainty.uncertainty_measures.semantic_entropy import logsumexp_by_id
from uncertainty.uncertainty_measures.semantic_entropy import logsumexp_by_id_silhouttee
from uncertainty.uncertainty_measures.semantic_entropy import predictive_entropy
from uncertainty.uncertainty_measures.semantic_entropy import predictive_entropy_rao
from uncertainty.uncertainty_measures.semantic_entropy import predictive_entropy_rao_silhouette
from uncertainty.uncertainty_measures.semantic_entropy import cluster_assignment_entropy
from uncertainty.uncertainty_measures.semantic_entropy import context_entails_response
from uncertainty.uncertainty_measures.semantic_entropy import EntailmentDeberta
from uncertainty.uncertainty_measures.semantic_entropy import EntailmentGPT4
from uncertainty.uncertainty_measures.semantic_entropy import EntailmentGPT35
from uncertainty.uncertainty_measures.semantic_entropy import EntailmentGPT4Turbo
from uncertainty.uncertainty_measures.semantic_entropy import EntailmentLlama
from uncertainty.uncertainty_measures import p_true as p_true_utils
from uncertainty.utils import utils
from sentence_transformers import SentenceTransformer
from sklearn.metrics import roc_auc_score

utils.setup_logger()

EXP_DETAILS = 'experiment_details.pkl'


def main(args):

    if args.train_wandb_runid is None:
        args.train_wandb_runid = args.eval_wandb_runid

    user = os.environ['USER']
    scratch_dir = os.getenv('SCRATCH_DIR', '.')
    wandb_dir = f'{scratch_dir}/{user}/uncertainty'
    slurm_jobid = os.getenv('SLURM_JOB_ID', None)
    project = "semantic_uncertainty" if not args.debug else "semantic_uncertainty_debug"
    if args.assign_new_wandb_id:
        logging.info('Assign new wandb_id.')
        api = wandb.Api()
        old_run = api.run(f'{args.restore_entity_eval}/{project}/{args.eval_wandb_runid}')
        wandb.init(
            entity=args.entity,
            project=project,
            dir=wandb_dir,
            notes=f'slurm_id: {slurm_jobid}, experiment_lot: {args.experiment_lot}',
            # For convenience, keep any 'generate_answers' configs from old run,
            # but overwrite the rest!
            # NOTE: This means any special configs affecting this script must be
            # called again when calling this script!
            config={**old_run.config, **args.__dict__},
        )

        def restore(filename):
            old_run.file(filename).download(
                replace=True, exist_ok=False, root=wandb.run.dir)

            class Restored:
                name = f'{wandb.run.dir}/{filename}'

            return Restored
    else:
        logging.info('Reuse active wandb id.')

        def restore(filename):
            class Restored:
                name = f'{wandb.run.dir}/{filename}'
            return Restored

    if args.train_wandb_runid != args.eval_wandb_runid:
        logging.info(
            "Distribution shift for p_ik. Training on embeddings from run %s but evaluating on run %s",
            args.train_wandb_runid, args.eval_wandb_runid)

        is_ood_eval = True  # pylint: disable=invalid-name
        api = wandb.Api()
        old_run_train = api.run(f'{args.restore_entity_train}/semantic_uncertainty/{args.train_wandb_runid}')
        filename = 'train_generations.pkl'
        old_run_train.file(filename).download(
            replace=True, exist_ok=False, root=wandb.run.dir)
        with open(f'{wandb.run.dir}/{filename}', "rb") as infile:
            train_generations = pickle.load(infile)
        wandb.config.update(
            {"ood_training_set": old_run_train.config['dataset']}, allow_val_change=True)
    else:
        is_ood_eval = False  # pylint: disable=invalid-name
        if args.compute_p_ik or args.compute_p_ik_answerable:
            train_generations_pickle = restore('train_generations.pkl')
            with open(train_generations_pickle.name, 'rb') as infile:
                train_generations = pickle.load(infile)

    wandb.config.update({"is_ood_eval": is_ood_eval}, allow_val_change=True)

    
    sbert_model = SentenceTransformer('all-mpnet-base-v2')
    # sbert_model = SentenceTransformer('intfloat/e5-base-v2')

    
    
    # Load entailment model.
    if args.compute_predictive_entropy:
        logging.info('Beginning loading for entailment model.')
        if args.entailment_model == 'deberta':
            entailment_model = EntailmentDeberta()
        elif args.entailment_model == 'gpt-4':
            entailment_model = EntailmentGPT4(args.entailment_cache_id, args.entailment_cache_only)
        elif args.entailment_model == 'gpt-3.5':
            entailment_model = EntailmentGPT35(args.entailment_cache_id, args.entailment_cache_only)
        elif args.entailment_model == 'gpt-4-turbo':
            entailment_model = EntailmentGPT4Turbo(args.entailment_cache_id, args.entailment_cache_only)
        elif 'llama' in args.entailment_model.lower():
            entailment_model = EntailmentLlama(args.entailment_cache_id, args.entailment_cache_only, args.entailment_model)
        else:
            raise ValueError
        logging.info('Entailment model loading complete.')

    if args.compute_p_true_in_compute_stage:
        # This is usually not called.
        old_exp = restore(EXP_DETAILS)
        with open(old_exp.name, "rb") as infile:
            old_exp = pickle.load(infile)

        if args.reuse_entailment_model:
            pt_model = entailment_model.model
        else:
            pt_model = utils.init_model(old_exp['args'])

        pt_train_dataset, pt_validation_dataset = load_ds(
            old_exp['args'].dataset, add_options=old_exp['args'].use_mc_options,
            seed=args.random_seed)
        del pt_validation_dataset

        # Reduce num generations used in p_true if needed!
        if not args.use_all_generations:
            if args.use_num_generations == -1:
                raise ValueError
            num_gen = args.use_num_generations
        else:
            num_gen = args.num_generations

        p_true_few_shot_prompt, p_true_responses, len_p_true = p_true_utils.construct_few_shot_prompt(
            model=pt_model,
            dataset=pt_train_dataset,
            indices=old_exp['p_true_indices'],
            prompt=old_exp['prompt'],
            brief=old_exp['BRIEF'],
            brief_always=old_exp['args'].brief_always and old_exp['args'].enable_brief,
            make_prompt=utils.get_make_prompt(old_exp['args']),
            num_generations=num_gen,
            metric=utils.get_metric(old_exp['args'].metric))
        del p_true_responses
        wandb.config.update(
            {'p_true_num_fewshot': len_p_true}, allow_val_change=True)
        wandb.log(dict(len_p_true=len_p_true))

        logging.info('Generated few-shot prompt for p_true.')
        logging.info(80*'#')
        logging.info('p_true_few_shot_prompt: %s', p_true_few_shot_prompt)
        logging.info(80*'#')

    if args.recompute_accuracy:
        # This is usually not enabled.
        logging.warning('Recompute accuracy enabled. This does not apply to precomputed p_true!')
        metric = utils.get_metric(args.metric)

    # Restore outputs from `generate_answrs.py` run.
    result_dict_pickle = restore('uncertainty_measures.pkl')
    with open(result_dict_pickle.name, "rb") as infile:
        result_dict = pickle.load(infile)
    result_dict['semantic_ids'] = []
    result_dict['embedding_semantic_ids'] = []
    result_dict['deberta_semantic_ids'] = []
    result_dict['leiden_semantic_ids'] = []
    result_dict['clustering_info'] = []

    validation_generations_pickle = restore('validation_generations.pkl')
    with open(validation_generations_pickle.name, 'rb') as infile:
        validation_generations = pickle.load(infile)

    entropies = defaultdict(list)
    validation_embeddings, validation_is_true, validation_answerable = [], [], []
    p_trues = []
    count = 0  # pylint: disable=invalid-name

    entropies = defaultdict(list)
    for k in ['deberta_SE', 'embedding_SE', 'embedding_backup_von_neumann_entropy', 'embedding_von_neumann_entropy', 'deberta_von_neumann_entropy']:
        entropies.setdefault(k, [])

    def is_answerable(generation):
        return len(generation['reference']['answers']['text']) > 0

    # Loop over datapoints and compute validation embeddings and entropies.
    for idx, tid in enumerate(validation_generations):

        example = validation_generations[tid]
        question = example['question']
        context = example['context']
        full_responses = example["responses"]
        most_likely_answer = example['most_likely_answer']
        
        # Store question and responses for detailed analysis
        if 'questions_detailed' not in result_dict:
            result_dict['questions_detailed'] = []
        if 'responses_detailed' not in result_dict:
            result_dict['responses_detailed'] = []
        
        result_dict['questions_detailed'].append(question)
        result_dict['responses_detailed'].append([fr[0] for fr in full_responses])

        if not args.use_all_generations:
            if args.use_num_generations == -1:
                raise ValueError
            responses = [fr[0] for fr in full_responses[:args.use_num_generations]]
        else:
            responses = [fr[0] for fr in full_responses]

        responses_sbert = list(responses)

        if args.recompute_accuracy:
            logging.info('Recomputing accuracy!')
            if is_answerable(example):
                acc = metric(most_likely_answer['response'], example, None)
            else:
                acc = 0.0  # pylint: disable=invalid-name
            validation_is_true.append(acc)
            logging.info('Recomputed accuracy!')

        else:
            validation_is_true.append(most_likely_answer['accuracy'])

        validation_answerable.append(is_answerable(example))
        validation_embeddings.append(most_likely_answer['embedding'])
        logging.info('validation_is_true: %f', validation_is_true[-1])

        if args.compute_predictive_entropy:
            # Token log likelihoods. Shape = (n_sample, n_tokens)
            if not args.use_all_generations:
                log_liks = [r[1] for r in full_responses[:args.use_num_generations]]
            else:
                log_liks = [r[1] for r in full_responses]

            for i in log_liks:
                assert i

            # if args.compute_context_entails_response:
            #     # Compute context entails answer baseline.
            #     entropies['context_entails_response'].append(context_entails_response(
            #         context, responses, entailment_model))

            if args.condition_on_question and args.entailment_model == 'deberta':
                responses = [f'{question} {r}' for r in responses]

            # ----- compute token-level aggregates once -----
            log_liks_agg = [np.mean(ll) for ll in log_liks]   # avg token log-lik per response
            # entropies['regular_entropy'].append(predictive_entropy(log_liks_agg))

            # ========== 1) DeBERTa (entailment) clustering ==========
            sem_ids_deb = None  # Initialize to prevent UnboundLocalError if try block fails
            try:
                sem_ids_deb = get_semantic_ids_entailment(
                    responses, model=entailment_model,
                    strict_entailment=args.strict_entailment, example=example
                )
                # Store DeBERTa semantic IDs for detailed analysis
                result_dict['deberta_semantic_ids'].append(sem_ids_deb)

                # cluster log-masses (log-space) then entropy on log-probs
                log_masses_deb = logsumexp_by_id(sem_ids_deb, log_liks_agg, agg='sum_normalized')
                se_deb = predictive_entropy_rao(np.array(log_masses_deb, dtype=float))
                entropies['deberta_SE'].append(float(se_deb))
            except Exception as e:
                logging.warning("deberta_SE failed; using NaN. Err=%s", e)
                entropies['deberta_SE'].append(np.nan)
                result_dict['deberta_semantic_ids'].append("Error")

            # ========== 2) SBERT auto-K (with post-processing for low silhouette) ==========
            # Condition on the question using delta - with improved parameters and post-processing
            sem_ids_emb, emb_mat, clustering_info = get_semantic_ids_embedding(responses_sbert, sbert_model)
            
            # Log post-processing results if applied
            if clustering_info.get('postprocessing_applied', False):
                improvement = clustering_info.get('improvement_log', {})
                logging.info(f"Question {example.get('id', 'unknown')}: Post-processing improved "
                           f"silhouette from {improvement.get('original_silhouette', 0):.3f} to "
                           f"{improvement.get('final_silhouette', 0):.3f} "
                           f"({improvement.get('improvements', 0)} improvements)")
            
            # Store embedding semantic IDs and clustering info for detailed analysis
            result_dict['embedding_semantic_ids'].append(sem_ids_emb)
            result_dict['clustering_info'].append(clustering_info)

            # logsumexp_by_id_silhouette returns PROBABILITIES when embeddings=None
            probs_plain = logsumexp_by_id(
                sem_ids_emb, log_liks_agg, agg='sum_normalized')
            se_emb_plain = predictive_entropy_rao(np.array(probs_plain, dtype=float))
            entropies['embedding_SE'].append(float(se_emb_plain))

            # # ========== 3) SBERT auto-K (+ silhouette weighting) ==========
            # probs_sil, avg_silhouette_score = logsumexp_by_id_silhouttee(
            #     sem_ids_emb, log_liks_agg, agg='sum_normalized',
            #     embeddings=emb_mat, lamda=0.1
            # )
            # se_emb_sil = predictive_entropy_rao_silhouette(np.array(probs_sil, dtype=float))
            # entropies['embedding_silhouttee_SE'].append(float(se_emb_sil))
            # 
            # # Store the average silhouette score for histogram
            # if avg_silhouette_score is not None:
            #     entropies['avg_silhouette_score'].append(float(avg_silhouette_score))
            # else:
            #     entropies['avg_silhouette_score'].append(np.nan)

            # # ----- optional: cluster assignment entropy for quick sanity checks -----
            # entropies['cluster_assignment_entropy'].append(cluster_assignment_entropy(sem_ids_emb))

            # # ========== 4) Multi-layer Leiden clustering ==========
            # try:
            #     sem_ids_leiden, leiden_info = get_semantic_ids_multiplex_leiden(
            #         responses, embeddings=emb_mat, deberta_model=entailment_model,
            #         example=example, seed=42
            #     )
            #     if sem_ids_leiden is not None:
            #         result_dict['leiden_semantic_ids'].append(sem_ids_leiden)
            #         log_masses_leiden = logsumexp_by_id(sem_ids_leiden, log_liks_agg, agg='sum_normalized')
            #         se_leiden = predictive_entropy_rao(np.array(log_masses_leiden, dtype=float))
            #         entropies['leiden_SE'].append(float(se_leiden))
            #     else:
            #         logging.warning("multiplex_leiden returned None; recording NaN. Err=%s", leiden_info.get('error', 'Unknown'))
            #         entropies['leiden_SE'].append(np.nan)
            #         result_dict['leiden_semantic_ids'].append("Error")
            # except Exception as e:
            #     logging.warning("leiden_SE failed; recording NaN. Err=%s", e)
            #     entropies['leiden_SE'].append(np.nan)
            #     result_dict['leiden_semantic_ids'].append("Error")

            # # ========== 5) Von Neumann Entropy ==========
            # try:
            #     # Use the already-initialized entailment model (DeBERTa or LLM)
            #     vn_entropy, vn_info = compute_von_neumann_entropy(
            #         emb_mat, entailment_model, responses, example=example
            #     )
            #     entropies['von_neumann_entropy'].append(float(vn_entropy))
            #     
            #     # Store graph info containing pairwise DeBERTa scores for PDF visualization
            #     if 'von_neumann_graph_info' not in result_dict:
            #         result_dict['von_neumann_graph_info'] = []
            #     result_dict['von_neumann_graph_info'].append(vn_info)
            # except Exception as e:
            #     logging.warning("von_neumann_entropy failed; recording NaN. Err=%s", e)
            #     entropies['von_neumann_entropy'].append(np.nan)
            #     if 'von_neumann_graph_info' not in result_dict:
            #         result_dict['von_neumann_graph_info'] = []
            #     result_dict['von_neumann_graph_info'].append({'error': str(e)})

            # ========== 6) Embedding-Backup Von Neumann Entropy ==========
            try:
                # Adaptive method: uses embedding cosine similarity if DeBERTa scores weak (>=20% weak pairs)
                eb_vn_entropy, eb_vn_info = compute_embedding_backup_von_neumann_entropy(
                    emb_mat, entailment_model, responses, example=example
                )
                entropies['embedding_backup_von_neumann_entropy'].append(float(eb_vn_entropy))
                
                # Store graph info for embedding backup method
                if 'embedding_backup_von_neumann_graph_info' not in result_dict:
                    result_dict['embedding_backup_von_neumann_graph_info'] = []
                result_dict['embedding_backup_von_neumann_graph_info'].append(eb_vn_info)
            except Exception as e:
                logging.warning("embedding_backup_von_neumann_entropy failed; recording NaN. Err=%s", e)
                entropies['embedding_backup_von_neumann_entropy'].append(np.nan)
                if 'embedding_backup_von_neumann_graph_info' not in result_dict:
                    result_dict['embedding_backup_von_neumann_graph_info'] = []
                result_dict['embedding_backup_von_neumann_graph_info'].append({'error': str(e)})

            # ========== 7) Embedding-Only Von Neumann Entropy ==========
            try:
                # Pure embedding cosine similarity (no DeBERTa)
                emb_only_vn_entropy, emb_only_vn_info = compute_embedding_von_neumann_entropy(
                    emb_mat, responses, example=example
                )
                entropies['embedding_von_neumann_entropy'].append(float(emb_only_vn_entropy))
                
                # Store graph info for embedding-only method
                if 'embedding_von_neumann_graph_info' not in result_dict:
                    result_dict['embedding_von_neumann_graph_info'] = []
                result_dict['embedding_von_neumann_graph_info'].append(emb_only_vn_info)
            except Exception as e:
                logging.warning("embedding_von_neumann_entropy failed; recording NaN. Err=%s", e)
                entropies['embedding_von_neumann_entropy'].append(np.nan)
                if 'embedding_von_neumann_graph_info' not in result_dict:
                    result_dict['embedding_von_neumann_graph_info'] = []
                result_dict['embedding_von_neumann_graph_info'].append({'error': str(e)})

            # ========== 8) DeBERTa-Only Von Neumann Entropy ==========
            try:
                # Pure DeBERTa entailment probabilities (no embeddings)
                deberta_only_vn_entropy, deberta_only_vn_info = compute_deberta_von_neumann_entropy(
                    entailment_model, responses, example=example
                )
                entropies['deberta_von_neumann_entropy'].append(float(deberta_only_vn_entropy))
                
                # Store graph info for DeBERTa-only method
                if 'deberta_von_neumann_graph_info' not in result_dict:
                    result_dict['deberta_von_neumann_graph_info'] = []
                result_dict['deberta_von_neumann_graph_info'].append(deberta_only_vn_info)
            except Exception as e:
                logging.warning("deberta_von_neumann_entropy failed; recording NaN. Err=%s", e)
                entropies['deberta_von_neumann_entropy'].append(np.nan)
                if 'deberta_von_neumann_graph_info' not in result_dict:
                    result_dict['deberta_von_neumann_graph_info'] = []
                result_dict['deberta_von_neumann_graph_info'].append({'error': str(e)})

            # # Compute semantic ids.
            # semantic_ids = get_semantic_ids(
            #     responses, model=entailment_model,
            #     strict_entailment=args.strict_entailment, example=example)

            # result_dict['semantic_ids'].append(semantic_ids)

            # # Compute entropy from frequencies of cluster assignments.
            # entropies['cluster_assignment_entropy'].append(cluster_assignment_entropy(semantic_ids))

            # # Length normalization of generation probabilities.
            # log_liks_agg = [np.mean(log_lik) for log_lik in log_liks]

            # # Compute naive entropy.
            # entropies['regular_entropy'].append(predictive_entropy(log_liks_agg))

            # # Compute semantic entropy.
            # log_likelihood_per_semantic_id = logsumexp_by_id(semantic_ids, log_liks_agg, agg='sum_normalized')
            # pe = predictive_entropy_rao(log_likelihood_per_semantic_id)
            # entropies['semantic_entropy'].append(pe)

            # pylint: disable=invalid-name
            log_str = 'embedding_ids: %s, entropies: %s'
            entropies_fmt = ', '.join([f'{i}:{j[-1]:.2f}' for i, j in entropies.items()])
            # pylint: enable=invalid-name
            logging.info(80*'#')
            logging.info('NEW ITEM %d at id=`%s`.', idx, tid)
            logging.info('Context:')
            logging.info(example['context'])
            logging.info('Question:')
            logging.info(question)
            logging.info('True Answers:')
            logging.info(example['reference'])
            logging.info('Low Temperature Generation:')
            logging.info(most_likely_answer['response'])
            logging.info('Low Temperature Generation Accuracy:')
            logging.info(most_likely_answer['accuracy'])
            logging.info('High Temp Generation:')
            logging.info([r[0] for r in full_responses])
            logging.info('High Temp Generation entropies:')
            logging.info(log_str, sem_ids_emb, entropies_fmt)

        if args.compute_p_true_in_compute_stage:
            p_true = p_true_utils.calculate_p_true(
                pt_model, question, most_likely_answer['response'],
                responses, p_true_few_shot_prompt,
                hint=old_exp['args'].p_true_hint)
            p_trues.append(p_true)
            logging.info('p_true: %s', np.exp(p_true))

        count += 1
        if count >= args.num_eval_samples:
            logging.info('Breaking out of main loop.')
            break

    logging.info('Accuracy on original task: %f', np.mean(validation_is_true))
    validation_is_false = [1.0 - is_t for is_t in validation_is_true]
    result_dict['validation_is_false'] = validation_is_false

    # AUROC for the three SE variants against "is false" labels
    y = np.array(result_dict['validation_is_false'], dtype=float)

    auroc = {}
    for k in ['deberta_SE', 'embedding_SE', 'embedding_backup_von_neumann_entropy', 'embedding_von_neumann_entropy', 'deberta_von_neumann_entropy']:
        s = np.array(entropies[k], dtype=float)
        mask = ~np.isnan(s)
        if mask.sum() > 1 and len(np.unique(y[mask])) > 1:
            auroc[k] = roc_auc_score(y[mask], s[mask])
        else:
            auroc[k] = float('nan')

    logging.info("AUROC (deberta_SE): %.4f", auroc['deberta_SE'])
    logging.info("AUROC (embedding_SE): %.4f", auroc['embedding_SE'])
    logging.info("AUROC (embedding_backup_von_neumann_entropy): %.4f", auroc['embedding_backup_von_neumann_entropy'])
    logging.info("AUROC (embedding_von_neumann_entropy): %.4f", auroc['embedding_von_neumann_entropy'])
    logging.info("AUROC (deberta_von_neumann_entropy): %.4f", auroc['deberta_von_neumann_entropy'])

    # stash in result_dict for analyze step
    result_dict.setdefault('analyze', {}).update({
        "deberta_SE": auroc['deberta_SE'],
        "embedding_SE": auroc['embedding_SE'],
        "embedding_backup_von_neumann_entropy": auroc['embedding_backup_von_neumann_entropy'],
        "embedding_von_neumann_entropy": auroc['embedding_von_neumann_entropy'],
        "deberta_von_neumann_entropy": auroc['deberta_von_neumann_entropy'],
    })


    validation_unanswerable = [1.0 - is_a for is_a in validation_answerable]
    result_dict['validation_unanswerable'] = validation_unanswerable
    logging.info('Unanswerable prop on validation: %f', np.mean(validation_unanswerable))

    if 'uncertainty_measures' not in result_dict:
        result_dict['uncertainty_measures'] = dict()

    if args.compute_predictive_entropy:
        result_dict['uncertainty_measures'].update(entropies)

    if args.compute_p_ik or args.compute_p_ik_answerable:
        # Assemble training data for embedding classification.
        train_is_true, train_embeddings, train_answerable = [], [], []
        for tid in train_generations:
            most_likely_answer = train_generations[tid]['most_likely_answer']
            train_embeddings.append(most_likely_answer['embedding'])
            train_is_true.append(most_likely_answer['accuracy'])
            train_answerable.append(is_answerable(train_generations[tid]))
        train_is_false = [0.0 if is_t else 1.0 for is_t in train_is_true]
        train_unanswerable = [0.0 if is_t else 1.0 for is_t in train_answerable]
        logging.info('Unanswerable prop on p_ik training: %f', np.mean(train_unanswerable))

    if args.compute_p_ik:
        logging.info('Starting training p_ik on train embeddings.')
        try:
            # Train classifier of correct/incorrect from embeddings.
            p_ik_predictions = get_p_ik(
                train_embeddings=train_embeddings, is_false=train_is_false,
                eval_embeddings=validation_embeddings, eval_is_false=validation_is_false)
            result_dict['uncertainty_measures']['p_ik'] = p_ik_predictions
            logging.info('Finished training p_ik on train embeddings.')
        except ValueError as e:
            logging.warning('p_ik training skipped - insufficient class diversity in training data: %s', e)
            logging.warning('This usually means the model got all training samples correct or all incorrect.')

    if args.compute_p_ik_answerable:
        logging.info('Starting training p_ik_answerable on train embeddings.')
        try:
            # Train classifier of answerable/unanswerable.
            p_ik_predictions = get_p_ik(
                train_embeddings=train_embeddings, is_false=train_unanswerable,
                eval_embeddings=validation_embeddings, eval_is_false=validation_unanswerable)
            result_dict['uncertainty_measures']['p_ik_unanswerable'] = p_ik_predictions
            logging.info('Finished training p_ik_answerable on train embeddings.')
        except ValueError as e:
            logging.warning('p_ik_answerable training skipped - insufficient class diversity: %s', e)

    if args.compute_p_true_in_compute_stage:
        result_dict['uncertainty_measures']['p_false'] = [1 - p for p in p_trues]
        result_dict['uncertainty_measures']['p_false_fixed'] = [1 - np.exp(p) for p in p_trues]

    # Create histogram of silhouette scores
    if 'avg_silhouette_score' in result_dict['uncertainty_measures']:
        import matplotlib.pyplot as plt
        silhouette_scores = result_dict['uncertainty_measures']['avg_silhouette_score']
        # Remove NaN values for plotting
        valid_scores = [score for score in silhouette_scores if not np.isnan(score)]
        
        if valid_scores:
            plt.figure(figsize=(10, 6))
            plt.hist(valid_scores, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            plt.title(f'Distribution of Average Silhouette Scores (n={len(valid_scores)})')
            plt.xlabel('Average Silhouette Score')
            plt.ylabel('Frequency')
            plt.grid(True, alpha=0.3)
            
            # Add statistics to the plot
            mean_score = np.mean(valid_scores)
            median_score = np.median(valid_scores)
            plt.axvline(mean_score, color='red', linestyle='--', label=f'Mean: {mean_score:.3f}')
            plt.axvline(median_score, color='orange', linestyle='--', label=f'Median: {median_score:.3f}')
            plt.legend()
            
            # Save the histogram
            plt.savefig('silhouette_scores_histogram.png', dpi=300, bbox_inches='tight')
            plt.savefig('silhouette_scores_histogram.pdf', bbox_inches='tight')
            logging.info(f"Saved silhouette scores histogram. Valid scores: {len(valid_scores)}/{len(silhouette_scores)}")
            logging.info(f"Silhouette score statistics - Mean: {mean_score:.3f}, Median: {median_score:.3f}, Min: {np.min(valid_scores):.3f}, Max: {np.max(valid_scores):.3f}")
            plt.close()
        else:
            logging.warning("No valid silhouette scores found for histogram creation")

    utils.save(result_dict, 'uncertainty_measures.pkl')

    if args.compute_predictive_entropy:
        entailment_model.save_prediction_cache()

    if args.analyze_run:
        # Follow up with computation of aggregate performance metrics.
        logging.info(50 * '#X')
        logging.info('STARTING `analyze_run`!')
        analyze_run(wandb.run.id)
        logging.info(50 * '#X')
        logging.info('FINISHED `analyze_run`!')


if __name__ == '__main__':
    parser = utils.get_parser(stages=['compute'])
    args, unknown = parser.parse_known_args()  # pylint: disable=invalid-name
    if unknown:
        raise ValueError(f'Unkown args: {unknown}')

    logging.info("Args: %s", args)

    main(args)
