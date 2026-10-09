import re
from typing import Dict, Any, List, Optional, Tuple
from rapidfuzz import fuzz
from src.retrieval.paper_lookup import parse_reference_fields, normalize_title
from src.acquisition.openalex import OpenAlexAPI
from src.config import FUZZY_MATCH_THRESHOLD

def parse_name(name_str: str) -> Tuple[str, str]:
    """Returns (given_name, surname) for a name string."""
    clean = re.sub(r'[^a-zA-Z\s]', '', name_str).strip().lower()
    parts = [p for p in clean.split() if p not in {'van', 'der', 'den', 'von', 'del', 'and', 'etal'}]
    if len(parts) >= 2:
        return parts[0], parts[-1]
    elif len(parts) == 1:
        return '', parts[0]
    return '', ''

def authors_match(q_name: str, c_name: str) -> bool:
    """Checks if query author name matches candidate author name (handles initials, full names, particles)."""
    q_given, q_sur = parse_name(q_name)
    c_given, c_sur = parse_name(c_name)
    
    if not q_sur or not c_sur:
        return False
    if q_sur == c_sur and len(q_sur) >= 3:
        if not q_given or not c_given:
            return True
        if q_given == c_given:
            return True
        if q_given[0] == c_given[0]:
            return True
    return False

def check_all_authors_overlap(query_authors: List[str], candidate: Dict[str, Any]) -> Tuple[bool, int, List[str]]:
    """
    Compares ALL query authors and co-authors extracted from reference text
    against ALL candidate authors listed in OpenAlex candidate['authorships'].
    Returns (has_overlap, matching_count, matching_names).
    """
    cand_authorships = candidate.get("authorships", [])
    cand_author_names = []
    if cand_authorships:
        for ash in cand_authorships:
            if isinstance(ash, dict):
                aname = ash.get("author", {}).get("display_name") or ash.get("author", {}).get("name")
                if aname:
                    cand_author_names.append(aname)
                    
    matched = []
    for q_auth in query_authors:
        for c_auth in cand_author_names:
            if authors_match(q_auth, c_auth):
                matched.append(c_auth)
                break
                
    return len(matched) > 0, len(matched), matched

class ReferenceMatcher:
    """Implements 5-stage OpenAlex paper matching cascade with full co-author verification."""

    def __init__(self, openalex_api: Optional[OpenAlexAPI] = None):
        self.api = openalex_api or OpenAlexAPI()

    def match_reference(self, citation_id: str, raw_text: str, citation_context: str) -> Dict[str, Any]:
        """
        Executes the 5-stage matching cascade for a single extracted reference:
        Stage 1: Exact normalized title match
        Stage 2: Title + All Authors/Co-Authors + Year Match
        Stage 3: Fuzzy title similarity with Co-Author Re-ranking
        Stage 4: OpenAlex API search query fallback (Co-Authors + Title)
        Stage 5: Manual review fallback
        """
        parsed = parse_reference_fields(raw_text)
        query_title = parsed["title"]
        query_authors = parsed.get("all_authors", [])
        norm_query_title = normalize_title(query_title)
        
        # Candidate search from OpenAlex
        candidates = self.api.search_works_by_title(query_title, max_results=5)
        
        best_match = None
        match_method = "none"
        match_score = 0.0
        match_status = "unmatched"
        
        if candidates:
            # Stage 1: Exact / Token-Identical normalized title match
            for candidate in candidates:
                cand_title = candidate.get("display_name", "")
                norm_cand_title = normalize_title(cand_title)
                
                if norm_query_title and norm_cand_title:
                    token_sim = fuzz.token_set_ratio(norm_query_title, norm_cand_title)
                    ratio_sim = fuzz.ratio(norm_query_title, norm_cand_title)
                    if norm_query_title == norm_cand_title or (token_sim >= 98 and ratio_sim >= 85):
                        best_match = candidate
                        match_method = "exact_normalized_title"
                        match_score = 1.0
                        match_status = "matched"
                        break
                    
            # Stage 2: Title + All Authors/Co-Authors + Year Match
            if not best_match:
                for candidate in candidates:
                    cand_title = candidate.get("display_name", "")
                    cand_year = candidate.get("publication_year")
                    norm_cand_title = normalize_title(cand_title)
                    sim = max(fuzz.ratio(norm_query_title, norm_cand_title), fuzz.token_set_ratio(norm_query_title, norm_cand_title))
                    
                    has_author_match, match_cnt, matched_names = check_all_authors_overlap(query_authors, candidate)
                    year_match = cand_year and parsed.get("year") and abs(cand_year - parsed["year"]) <= 1
                    
                    if sim > 65 and (has_author_match or year_match):
                        best_match = candidate
                        match_method = "title_coauthor_matched" if has_author_match else "title_year_matched"
                        bonus = 0.15 if has_author_match else 0.0
                        match_score = float(min(1.0, (sim / 100.0) + bonus))
                        match_status = "matched"
                        break

            # Stage 3: Fuzzy title similarity with Co-Author Re-ranking
            if not best_match:
                best_combined_sim = 0.0
                top_cand = None
                top_has_author = False
                
                for candidate in candidates:
                    cand_title = candidate.get("display_name", "")
                    norm_cand_title = normalize_title(cand_title)
                    title_sim = max(
                        fuzz.ratio(norm_query_title, norm_cand_title),
                        fuzz.token_sort_ratio(norm_query_title, norm_cand_title),
                        fuzz.token_set_ratio(norm_query_title, norm_cand_title)
                    )
                    has_author_match, match_cnt, _ = check_all_authors_overlap(query_authors, candidate)
                    combined_sim = title_sim + (20.0 if has_author_match else 0.0)
                    
                    if combined_sim > best_combined_sim:
                        best_combined_sim = combined_sim
                        top_cand = candidate
                        top_has_author = has_author_match
                        
                if top_cand:
                    raw_title_sim = best_combined_sim - (20.0 if top_has_author else 0.0)
                    if top_has_author and raw_title_sim >= 55.0:
                        best_match = top_cand
                        match_method = "fuzzy_coauthor_match"
                        match_score = float(min(1.0, best_combined_sim / 100.0))
                        match_status = "matched"
                    elif raw_title_sim >= FUZZY_MATCH_THRESHOLD:
                        best_match = top_cand
                        match_method = "fuzzy_title_similarity"
                        match_score = float(raw_title_sim / 100.0)
                        match_status = "matched"
                    elif raw_title_sim >= 60.0:
                        best_match = top_cand
                        match_method = "openalex_fallback"
                        match_score = float(raw_title_sim / 100.0)
                        match_status = "uncertain"

        # Stage 4: OpenAlex fallback query using ALL extracted co-authors + title if no match found yet
        if not best_match and query_title:
            authors_str = " ".join(query_authors[:3]) if query_authors else ""
            author_query = f"{authors_str} {query_title}".strip()
            fallback_cands = self.api.search_works_by_title(author_query, max_results=5)
            
            if fallback_cands:
                for candidate in fallback_cands:
                    cand_title = candidate.get("display_name", "")
                    cand_year = candidate.get("publication_year")
                    norm_cand_title = normalize_title(cand_title)
                    sim = max(
                        fuzz.ratio(norm_query_title, norm_cand_title),
                        fuzz.token_sort_ratio(norm_query_title, norm_cand_title),
                        fuzz.token_set_ratio(norm_query_title, norm_cand_title)
                    )
                    has_author_match, match_cnt, _ = check_all_authors_overlap(query_authors, candidate)
                    year_match = cand_year and parsed.get("year") and abs(cand_year - parsed["year"]) <= 1
                    
                    if sim >= FUZZY_MATCH_THRESHOLD or has_author_match or (sim >= 60.0 and year_match):
                        best_match = candidate
                        match_method = "coauthor_title_fallback"
                        bonus = 0.15 if has_author_match else 0.0
                        match_score = float(min(1.0, (sim / 100.0) + bonus))
                        match_status = "matched"
                        break

        # Stage 5: Manual review flag if low confidence / unmatched
        if not best_match:
            match_method = "manual_review"
            match_score = 0.0
            match_status = "unmatched"
            
        matched_openalex_id = best_match.get("id", "").split("/")[-1] if best_match else None
        matched_work_title = best_match.get("display_name") if best_match else None
        publication_year = best_match.get("publication_year") if best_match else None
        cited_by_count = best_match.get("cited_by_count", 0) if best_match else 0
        
        authorships = best_match.get("authorships", []) if best_match else []
        authors_list = []
        if best_match and authorships:
            for ash in authorships:
                if isinstance(ash, dict):
                    aname = ash.get("author", {}).get("display_name")
                    if aname:
                        authors_list.append(aname)

        return {
            "citation_id": citation_id,
            "raw_text": raw_text,
            "citation_context": citation_context,
            "parsed_title": parsed["title"],
            "parsed_year": parsed["year"],
            "parsed_author": parsed["lead_author"],
            "parsed_all_authors": query_authors,
            "authorships": authorships,
            "authors": authors_list,
            "matched_openalex_id": matched_openalex_id,
            "matched_title": matched_work_title,
            "publication_year": publication_year,
            "cited_by_count": cited_by_count,
            "match_method": match_method,
            "match_score": round(match_score, 3),
            "match_status": match_status,
            "competing_candidates_count": len(candidates) if candidates else 0,
        }
