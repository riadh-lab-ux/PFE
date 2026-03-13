"""
Inference Utilities for CV Parsing
Contains: OCR extraction, sliding window processing, entity prediction
"""
import torch
import numpy as np
import re
import pytesseract
from pdf2image import convert_from_path


def preprocess_data(file_path):
    """
    Extract text from PDF using OCR (Tesseract)
    
    Args:
        file_path: Path to PDF file
    
    Returns:
        Cleaned text string
    """
    print(f"[OCR] Converting PDF to images: {file_path}")
    
    try:
        # Convert PDF pages to images
        images = convert_from_path(file_path)
        
        # OCR each page
        full_text = ""
        for i, image in enumerate(images, 1):
            print(f"[OCR] Scanning page {i}/{len(images)}...")
            page_text = pytesseract.image_to_string(image)
            full_text += page_text + " "
        
        # Clean text
        full_text = full_text.replace("\n", " ").replace("\f", " ")
        full_text = re.sub(r'\s+', ' ', full_text).strip()
        
        print(f"[Success] Extracted {len(full_text)} characters")
        return full_text
        
    except Exception as e:
        print(f"[Error] OCR failed: {e}")
        return ""


def tokenize_resume(text, tokenizer, max_len):
    tok = tokenizer(
        text, 
        max_length=max_len, 
        return_offsets_mapping=True, 
        padding='max_length', 
        truncation=True
    )

    result = {
        'input_ids': torch.tensor(tok['input_ids'], dtype=torch.long),
        'attention_mask': torch.tensor(tok['attention_mask'], dtype=torch.long),
        'offset_mapping': tok['offset_mapping']
    }

    # RoBERTa does not produce token_type_ids — only include if present (e.g. BERT)
    if 'token_type_ids' in tok:
        result['token_type_ids'] = torch.tensor(tok['token_type_ids'], dtype=torch.long)

    return result


def split_text_into_chunks(text, tokenizer, max_len=450, overlap=50):
    """
    Split long text into overlapping chunks for processing
    
    Algorithm:
    1. Tokenize full text to get token count
    2. If fits in max_len, return as single chunk
    3. Otherwise, split into overlapping chunks
    4. Use offset_mapping to get character positions
    
    Args:
        text: Full CV text
        tokenizer: BERT tokenizer
        max_len: Maximum tokens per chunk (default 450, leaving room for special tokens)
        overlap: Number of overlapping tokens between chunks (default 50)
    
    Returns:
        List of (chunk_text, start_char_offset) tuples
    """
    # Tokenize without special tokens to count real tokens
    full_tokens = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    token_count = len(full_tokens['input_ids'])
    
    # If text fits in one chunk, return it
    if token_count <= max_len:
        return [(text, 0)]
    
    chunks = []
    offset_mapping = full_tokens['offset_mapping']
    
    start_idx = 0
    
    while start_idx < token_count:
        # Calculate end index for this chunk
        end_idx = min(start_idx + max_len, token_count)
        
        # Get character positions from offset mapping
        char_start = offset_mapping[start_idx][0]
        char_end = offset_mapping[end_idx - 1][1]
        
        # Extract chunk text
        chunk_text = text[char_start:char_end]
        chunks.append((chunk_text, char_start))
        
        # Move to next chunk with overlap
        start_idx += (max_len - overlap)
    
    return chunks


def merge_overlapping_entities(entities, threshold=5):
    """
    Merge duplicate entities from overlapping chunks
    
    Algorithm:
    1. Sort entities by start position
    2. Compare consecutive entities
    3. If same type and positions overlap/close → merge
    4. Otherwise → keep as separate
    
    Args:
        entities: List of entity dicts with 'start', 'end', 'entity' keys
        threshold: Maximum character distance to consider as duplicate (default 5)
    
    Returns:
        Deduplicated list of entities
    """
    if not entities:
        return []
    
    # Sort by start position
    sorted_entities = sorted(entities, key=lambda x: x['start'])
    
    merged = []
    current = sorted_entities[0].copy()
    
    for next_ent in sorted_entities[1:]:
        # Check if same entity type and overlapping or very close
        if (current['entity'] == next_ent['entity'] and 
            next_ent['start'] - current['end'] <= threshold):
            # Merge - extend the current entity to cover both
            current['end'] = max(current['end'], next_ent['end'])
        else:
            # No overlap - save current and start new
            merged.append(current)
            current = next_ent.copy()
    
    # Don't forget the last entity
    merged.append(current)
    
    return merged


# Entity labels
tags_vals = [
    "UNKNOWN", "O", "Name", "Degree", "Skills", "College Name", 
    "Email Address", "Designation", "Companies worked at", 
    "Graduation Year", "Years of Experience", "Location"
]
idx2tag = {i: t for i, t in enumerate(tags_vals)}
restricted_labels = ["UNKNOWN", "O"]


def predict(model, tokenizer, idx2tag, device, test_resume, max_len=500):
    """
    Predict entities from CV text using sliding window
    
    Pipeline:
    1. Split text into overlapping chunks (if longer than max_len)
    2. Process each chunk with BERT model
    3. Extract entities from each chunk
    4. Merge overlapping entities from different chunks
    5. Add text content to entities
    
    Args:
        model: BERT NER model
        tokenizer: BERT tokenizer
        idx2tag: Index to tag mapping dictionary
        device: torch device (cpu or cuda)
        test_resume: Full CV text string
        max_len: Maximum tokens per chunk (default 500)
    
    Returns:
        List of entity dictionaries with 'entity', 'start', 'end', 'text'
    """
    model.eval()
    
    # Split text into overlapping chunks
    chunks = split_text_into_chunks(test_resume, tokenizer, max_len=450, overlap=50)
    
    if len(chunks) > 1:
        print(f"[Info] Processing {len(chunks)} chunks for long CV")
    
    all_entities = []
    
    # Process each chunk
    for i, (chunk_text, char_offset) in enumerate(chunks):
        if len(chunks) > 1:
            print(f"[Processing] Chunk {i+1}/{len(chunks)} (char offset: {char_offset})")
        
        # Tokenize this chunk
        data = tokenize_resume(chunk_text, tokenizer, max_len)
        
        # Prepare inputs
        input_ids = data['input_ids'].unsqueeze(0).to(device)
        input_mask = data['attention_mask'].unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(
                input_ids, 
                token_type_ids=None, 
                attention_mask=input_mask, 
                return_dict=True
            )
            logits = outputs.logits

        # Get predictions
        logits = logits.cpu().detach().numpy()
        label_ids = np.argmax(logits, axis=2)

        # Extract entities from this chunk
        chunk_entities = []
        for label_id, offset in zip(label_ids[0], data['offset_mapping']):
            curr_label = idx2tag[label_id]
            curr_start = offset[0]
            curr_end = offset[1]
            
            # Skip padding tokens
            if curr_start == 0 and curr_end == 0:
                continue
            
            # Skip restricted labels (O, UNKNOWN)
            if curr_label not in restricted_labels:
                # Adjust positions to global text coordinates
                global_start = char_offset + curr_start
                global_end = char_offset + curr_end
                
                # Merge consecutive tokens of same entity type
                if (len(chunk_entities) > 0 and 
                    chunk_entities[-1]['entity'] == curr_label and 
                    (global_start - chunk_entities[-1]['end']) <= 1):
                    # Extend previous entity
                    chunk_entities[-1]['end'] = global_end
                else:
                    # New entity
                    chunk_entities.append({
                        'entity': curr_label, 
                        'start': global_start, 
                        'end': global_end
                    })
        
        all_entities.extend(chunk_entities)
    
    # Merge overlapping entities from different chunks
    if len(chunks) > 1:
        print(f"[Merging] Deduplicating {len(all_entities)} entities from chunks")
    
    merged_entities = merge_overlapping_entities(all_entities, threshold=5)
    
    # Add text content to entities
    final_results = []
    for ent in merged_entities:
        ent['text'] = test_resume[ent['start']:ent['end']]
        final_results.append(ent)
    
    print(f"[Done] Extracted {len(final_results)} unique entities")
    
    return final_results