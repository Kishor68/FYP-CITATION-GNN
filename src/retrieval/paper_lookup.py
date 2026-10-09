import re
from typing import Dict, Any, Optional, List
from src.utils.text_utils import clean_block, normalize_ws, clean_reference_text

def normalize_title(title: str) -> str:
    """Normalizes title string for exact comparison (lowercase, alphanumeric only)."""
    if not title:
        return ""
    normalized = re.sub(r'[^a-zA-Z0-9\s]', '', title.lower())
    return re.sub(r'\s+', ' ', normalized).strip()

def _split_into_sentences(text: str) -> List[str]:
    """
    Splits reference text by periods, ignoring periods in author initials (e.g. 'T. N.'),
    abbreviations ('et al.', 'ed.', 'pp.', 'Vol.', 'No.'), and numbers ('v1.0').
    """
    # Temporarily mask initials and common abbreviations
    masked = text
    # Mask single capital letter initials like " T. " or " T. N. "
    masked = re.sub(r'\b([A-Z])\.', r'\1___DOT___', masked)
    # Mask journal category tags like [J]., [C]., [M]., [D]., [R]., [P].
    masked = re.sub(r'\[([A-Z])\]\.', r'[\1]___DOT___', masked)
    # Mask common reference abbreviations
    abbrevs = ["et al", "ed", "eds", "vol", "no", "pp", "p", "fig", "dr", "prof", "vs", "ie", "eg", "dept"]
    for abb in abbrevs:
        masked = re.sub(rf'\b({abb})\.', r'\1___DOT___', masked, flags=re.IGNORECASE)
        
    # Split by period followed by whitespace or end of string
    raw_parts = re.split(r'\.\s+|\.$', masked)
    
    parts = []
    for p in raw_parts:
        # Restore dots
        unmasked = p.replace('___DOT___', '.').strip()
        if unmasked:
            parts.append(unmasked)
            
    return parts

def extract_all_authors_from_ref(raw_text: str) -> List[str]:
    """
    Extracts all author and co-author names from a raw reference string.
    e.g. '[1] Justin Gilmer, Samuel S. Schoenholz, Patrick Riley, Oriol Vinyals. 2017.'
    -> ['Justin Gilmer', 'Samuel S. Schoenholz', 'Patrick Riley', 'Oriol Vinyals']
    """
    cleaned = clean_reference_text(raw_text)
    cleaned_no_label = re.sub(r'^\s*(\[\d+\]|\(\d+\)|\d+\.|C\d+)\s*', '', cleaned)
    
    # Isolate author text segment before 4-digit year or quoted title
    clean_txt = re.split(r'\b(19\d\d|20[0-2]\d)\b', cleaned_no_label)[0]
    clean_txt = re.split(r'["“‘]', clean_txt)[0]
    
    parts = re.split(r',|\band\b|\&|;| et al', clean_txt, flags=re.IGNORECASE)
    authors = []
    seen = set()
    
    for p in parts:
        p_clean = re.sub(r'^\s*[\.\:\,]+|\s*[\.\:\,]+$', '', p).strip()
        if (
            p_clean
            and 2 <= len(p_clean) <= 45
            and not re.search(r'\b(arxiv|doi|vol|pp|journal|press|proceedings|https?|page|no|edition)\b', p_clean, re.I)
            and re.search(r'[a-zA-Z]', p_clean)
        ):
            norm_key = p_clean.lower()
            if norm_key not in seen:
                seen.add(norm_key)
                authors.append(p_clean)
                
    return authors

def parse_reference_fields(raw_text: str) -> Dict[str, Any]:
    """
    Parses a raw reference string into candidate fields:
    - title
    - lead_author
    - all_authors
    - year
    - venue
    """
    cleaned = clean_reference_text(raw_text)
    
    # Strip leading label like [1], (1), 1., C001, etc.
    cleaned_no_label = re.sub(r'^\s*(\[\d+\]|\(\d+\)|\d+\.|C\d+)\s*', '', cleaned)
    
    # Extract year (4 digit number 1900-2029)
    year_match = re.search(r'\b(19\d\d|20[0-2]\d)\b', cleaned_no_label)
    year = int(year_match.group(1)) if year_match else None

    # Title extraction strategies:
    title = None
    
    # Strategy 1: Title inside quotes "..." or “...” or ‘...’
    quote_match = re.search(r'["“‘](.*?)["”’]', cleaned_no_label)
    if quote_match and len(quote_match.group(1).strip()) > 5:
        title = quote_match.group(1).strip()

    # Strategy 2: Year-boundary extraction [Authors]. [Year]. [Title]. [Venue]
    if not title:
        year_boundary = re.search(r'\b\(?(19\d\d|20[0-2]\d)\)?\b\.?\s*(.*)', cleaned_no_label)
        if year_boundary:
            after_year = year_boundary.group(2).strip()
            if len(after_year) > 5:
                # Isolate title before venue/period/arXiv/DOI/URL
                cand = re.split(r'\.\s+|[\s,]+(in\s+|Proc|IEEE|ACM|Trans|Journal|Conference|International|arXiv|vol\.|pp\.|http|doi|\()', after_year, maxsplit=1, flags=re.IGNORECASE)[0].strip()
                cand = re.sub(r'^[,\.:\s"“\'‘]+|[,\.:\s"”\'’]+$', '', cand).strip()
                if len(cand) > 5 and not re.match(r'^(arXiv|doi|http|vol\.|pp\.)', cand, re.IGNORECASE):
                    title = cand

    # Strategy 3: Check for journal tag [J]., [C]., [M]. or et al. boundary
    if not title:
        tag_match = re.search(r'(.*?)\s*\[[A-Z](/OL)?\]\.?\s*(.*)', cleaned_no_label)
        if tag_match:
            before_tag = tag_match.group(1).strip()
            et_match = re.search(r'\bet\s+al\b\.?\s*,?\s*(.*)', before_tag, re.IGNORECASE)
            if et_match:
                title = et_match.group(1).strip()
            else:
                b_parts = _split_into_sentences(before_tag)
                title = b_parts[-1] if b_parts else before_tag
        else:
            et_match = re.search(r'\bet\s+al\b\.?\s*,?\s*(.*)', cleaned_no_label, re.IGNORECASE)
            if et_match:
                after_et = et_match.group(1).strip()
                a_parts = _split_into_sentences(after_et)
                title = a_parts[0] if a_parts else after_et
            else:
                parts = _split_into_sentences(cleaned_no_label)
                valid_parts = [p.strip() for p in parts if not re.match(r'^\(?\s*(19\d\d|20[0-2]\d)\s*\)?$', p.strip())]
                if len(valid_parts) >= 2:
                    p0 = valid_parts[0]
                    p0_clean = re.sub(r'\(?\b(19\d\d|20[0-2]\d)\b\)?', '', p0).strip()
                    is_author = bool(re.search(r'(,|&|\bet al\b|\b[A-Z]\.|\band\b)', p0_clean)) or len(p0_clean) < 45
                    title = valid_parts[1] if is_author else valid_parts[0]
                elif valid_parts:
                    title = valid_parts[0]

    # Clean extracted title
    if title:
        title = clean_reference_text(title)
        title = re.sub(r'\[[A-Z](/OL)?\]', '', title)
        title = re.sub(r'^[,\.:\s"“\'‘]+|[,\.:\s"”\'’]+$', '', title)
        title = re.sub(r'\s*\(?\b(19\d\d|20[0-2]\d)\b\)?\s*$', '', title)
        title = re.sub(r'[\s,]+in\s+(Proc|Proceedings|IEEE|ACM|Trans|Journal|Conference|International|arXiv).*$', '', title, flags=re.IGNORECASE)
        title = re.sub(r'\s+In\s+[A-Z].*$', '', title)
        title = re.sub(r'^[,\.:\s"“\'‘]+|[,\.:\s"”\'’]+$', '', title)
        title = title.strip()

    # Fallback to cleaned text if title was not isolated cleanly
    if not title or len(title) < 5:
        title = cleaned_no_label

    # Author extraction (Lead author + All authors/co-authors)
    all_authors = extract_all_authors_from_ref(raw_text)
    lead_author = all_authors[0] if all_authors else None
    
    parts_all = _split_into_sentences(cleaned_no_label)
    venue = parts_all[-1] if len(parts_all) > 2 else None
    
    return {
        "raw_text": raw_text,
        "clean_text": cleaned_no_label,
        "title": title,
        "lead_author": lead_author,
        "all_authors": all_authors,
        "year": year,
        "venue": venue,
    }
