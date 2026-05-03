"""
Phoneme processing utilities for brain-to-text decoding.
Includes converting logits to phonemes, text to phonemes, and error rate calculations.
"""

import numpy as np
import re
from g2p_en import G2p


# Phoneme definitions for 41-class output (0-40)
LOGIT_PHONE_DEF = [
    'BLANK', 'SIL',  # 0: blank (CTC), 1: silence
    'AA', 'AE', 'AH', 'AO', 'AW',  # 2-6
    'AY', 'B', 'CH', 'D', 'DH',  # 7-11
    'EH', 'ER', 'EY', 'F', 'G',  # 12-16
    'HH', 'IH', 'IY', 'JH', 'K',  # 17-21
    'L', 'M', 'N', 'NG', 'OW',  # 22-26
    'OY', 'P', 'R', 'S', 'SH',  # 27-31
    'T', 'TH', 'UH', 'UW', 'V',  # 32-36
    'W', 'Y', 'Z', 'ZH'  # 37-40
]

SIL_DEF = ['SIL']


def remove_punctuation(sentence):
    """
    Remove punctuation from a sentence and normalize whitespace.
    
    Args:
        sentence (str): Input text
        
    Returns:
        str: Cleaned sentence in lowercase
    """
    # Remove punctuation (keep alphanumeric, hyphens, and apostrophes)
    sentence = re.sub(r'[^a-zA-Z\- \']', '', sentence)
    sentence = sentence.replace('--', '').lower()
    sentence = sentence.replace(" '", "'").lower()
    
    # Normalize whitespace
    sentence = sentence.strip()
    sentence = ' '.join(sentence.split())
    
    return sentence


def logits_to_phonemes(logits):
    """
    Convert RNN logits to phoneme sequence.
    Applies argmax, removes BLANK tokens, and removes consecutive duplicates.
    
    Args:
        logits (np.ndarray): Shape [time, n_classes] with class logits/probabilities
        
    Returns:
        list: Sequence of phoneme strings (e.g., ['AA', 'E', 'SIL', 'B', ...])
    """
    # Argmax over class dimension
    seq = np.argmax(logits, axis=1)
    
    # Remove consecutive duplicates (standard CTC post-processing)
    seq2 = np.array(
        [seq[0]] + [seq[i] for i in range(1, len(seq)) if seq[i] != seq[i-1]]
    )
    
    # Convert class indices to phoneme strings
    phones = []
    for idx in seq2:
        phones.append(LOGIT_PHONE_DEF[idx])
    
    # Remove BLANK tokens (CTC blank class)
    phones = [p for p in phones if p != 'BLANK']
    
    # Remove duplicate phonemes (in case any remain after blank removal)
    if len(phones) > 0:
        phones = [phones[0]] + [phones[i] for i in range(1, len(phones)) if phones[i] != phones[i-1]]
    
    return phones


def sentence_to_phonemes(transcription, g2p_instance=None):
    """
    Convert text transcription to phoneme sequence using grapheme-to-phoneme conversion.
    
    Args:
        transcription (str): Text to convert to phonemes
        g2p_instance (G2p, optional): Pre-instantiated G2p converter. If None, creates new instance.
        
    Returns:
        tuple: (phoneme_list, cleaned_transcription)
            - phoneme_list (list): List of phoneme strings
            - cleaned_transcription (str): Cleaned input text
    """
    if not g2p_instance:
        g2p_instance = G2p()
    
    # Clean transcription
    transcription = remove_punctuation(transcription)
    
    # Convert to phonemes
    phonemes = []
    if len(transcription) == 0:
        phonemes = SIL_DEF.copy()
    else:
        for p in g2p_instance(transcription):
            if p == ' ':
                # Word boundary marker becomes silence
                phonemes.append('SIL')
            else:
                # Remove stress markers (digits)
                p = re.sub(r'[0-9]', '', p)
                # Keep only valid phonemes (uppercase letters)
                if re.match(r'[A-Z]+', p):
                    phonemes.append(p)
        
        # Add final silence marker
        phonemes.append('SIL')
    
    return phonemes, transcription


def calculate_error_rate(reference, hypothesis):
    """
    Calculate Word Error Rate (WER) or Phoneme Error Rate (PER) using Levenshtein distance.
    
    Args:
        reference (list): Ground truth sequence (words or phonemes)
        hypothesis (list): Predicted sequence (words or phonemes)
        
    Returns:
        int: Edit distance (number of errors)
        
    Notes:
        - Works for sequences up to 254 elements (uint8 limit)
        - O(nm) time and space complexity
    """
    # Initialize DP table
    d = np.zeros((len(reference) + 1) * (len(hypothesis) + 1), dtype=np.uint8)
    d = d.reshape((len(reference) + 1, len(hypothesis) + 1))
    
    # Base cases: distance from/to empty sequence
    for i in range(len(reference) + 1):
        for j in range(len(hypothesis) + 1):
            if i == 0:
                d[0][j] = j
            elif j == 0:
                d[i][0] = i
    
    # Fill DP table
    for i in range(1, len(reference) + 1):
        for j in range(1, len(hypothesis) + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                # Match: no cost
                d[i][j] = d[i - 1][j - 1]
            else:
                # Mismatch: take minimum of substitution, insertion, deletion
                substitution = d[i - 1][j - 1] + 1
                insertion = d[i][j - 1] + 1
                deletion = d[i - 1][j] + 1
                d[i][j] = min(substitution, insertion, deletion)
    
    return d[len(reference)][len(hypothesis)]


def calculate_aggregate_error_rate(references, hypotheses):
    """
    Calculate aggregate error rate across multiple sequences with confidence intervals.
    Uses bootstrapping (10,000 resamples) to estimate 95% CI.
    
    Args:
        references (list of list): Ground truth sequences
        hypotheses (list of list): Predicted sequences
        
    Returns:
        tuple: (aggregate_error_rate, ci_lower, ci_upper, individual_error_rates)
            - aggregate_error_rate (float): Overall error rate (0-1)
            - ci_lower (float): 2.5th percentile of bootstrap distribution
            - ci_upper (float): 97.5th percentile of bootstrap distribution
            - individual_error_rates (list): Per-sequence error rate
    """
    err_count = []
    item_count = []
    error_rate_ind = []
    
    # Calculate individual error rates
    for ref, hyp in zip(references, hypotheses):
        n_err = calculate_error_rate(ref, hyp)
        n_items = len(ref)
        
        item_count.append(n_items)
        err_count.append(n_err)
        
        if n_items > 0:
            error_rate_ind.append(n_err / n_items)
        else:
            error_rate_ind.append(0.0)
    
    # Calculate aggregate error rate
    total_errors = np.sum(err_count)
    total_items = np.sum(item_count)
    error_rate_agg = total_errors / total_items if total_items > 0 else 0.0
    
    # Bootstrap for 95% confidence interval
    item_count_arr = np.array(item_count)
    err_count_arr = np.array(err_count)
    n_resamples = 10000
    resampled_error_rates = np.zeros(n_resamples)
    
    for n in range(n_resamples):
        # Resample with replacement
        resample_idx = np.random.randint(0, len(item_count), size=len(item_count))
        resampled_errors = np.sum(err_count_arr[resample_idx])
        resampled_items = np.sum(item_count_arr[resample_idx])
        resampled_error_rates[n] = resampled_errors / resampled_items if resampled_items > 0 else 0.0
    
    # Calculate 95% CI (2.5th and 97.5th percentiles)
    ci_lower, ci_upper = np.percentile(resampled_error_rates, [2.5, 97.5])
    
    return error_rate_agg, ci_lower, ci_upper, error_rate_ind
