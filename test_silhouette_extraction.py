#!/usr/bin/env python3
"""
Test script to verify that silhouette score extraction works correctly.
"""
import numpy as np
from sentence_transformers import SentenceTransformer

# Add the local modules to path
import sys
import os
sys.path.append(os.path.join(os.getcwd(), 'semantic_uncertainty'))

from uncertainty.uncertainty_measures.semantic_entropy import (
    get_semantic_ids_embedding, 
    logsumexp_by_id_silhouttee
)

def test_silhouette_extraction():
    """Test that we can extract silhouette scores from the modified function."""
    
    # Create some sample data
    responses = [
        "The sky is blue and beautiful.",
        "The ocean is blue and vast.", 
        "The grass is green and lush.",
        "Plants are green and healthy.",
        "Red roses are beautiful flowers.",
        "Apples can be red and sweet."
    ]
    
    print("Testing silhouette score extraction...")
    print(f"Sample responses: {len(responses)} items")
    
    # Load SBERT model
    print("Loading SBERT model...")
    sbert_model = SentenceTransformer('Muennighoff/SBERT-base-nli-v2')
    
    # Get semantic IDs and embeddings
    print("Getting semantic clusters...")
    semantic_ids, embeddings, processing_info = get_semantic_ids_embedding(responses, sbert_model)
    
    print(f"Found {len(set(semantic_ids))} clusters: {semantic_ids}")
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Processing info: {processing_info}")
    
    # Create some mock log likelihoods
    log_likelihoods = np.random.normal(0, 1, len(responses))
    print(f"Mock log likelihoods: {log_likelihoods}")
    
    # Test the modified function
    print("\nTesting logsumexp_by_id_silhouttee function...")
    result = logsumexp_by_id_silhouttee(
        semantic_ids, log_likelihoods, 
        agg='sum_normalized', 
        embeddings=embeddings, 
        lamda=0.1
    )
    
    if isinstance(result, tuple) and len(result) == 2:
        probs, silhouette_score = result
        print(f"✓ Function returned tuple: (probs, silhouette_score)")
        print(f"  Probabilities shape: {np.array(probs).shape}")
        print(f"  Probabilities: {probs}")
        print(f"  Silhouette score: {silhouette_score}")
        print(f"  Silhouette score type: {type(silhouette_score)}")
        
        if silhouette_score is not None:
            print(f"✓ Successfully extracted silhouette score: {silhouette_score:.4f}")
            return True
        else:
            print("✗ Silhouette score is None")
            return False
    else:
        print(f"✗ Function returned unexpected result: {result}")
        return False

if __name__ == "__main__":
    try:
        success = test_silhouette_extraction()
        if success:
            print("\n🎉 Test passed! Silhouette score extraction is working correctly.")
        else:
            print("\n❌ Test failed! Check the implementation.")
    except Exception as e:
        print(f"\n💥 Test crashed with error: {e}")
        import traceback
        traceback.print_exc()