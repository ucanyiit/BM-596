from ap_bm25.rocchio import compute_df, is_stopword, rocchio_reformulate


def test_is_stopword_recognizes_common_function_words() -> None:
    assert is_stopword("the")
    assert is_stopword("OF")
    assert not is_stopword("prisons")
    assert not is_stopword("inmates")


def test_rocchio_reformulate_omits_stopwords() -> None:
    doc_tokens = {
        "d1": ["the", "the", "the", "to", "and", "prison", "inmates", "overcrowded"],
        "d2": ["a", "of", "on", "for", "prisons", "county", "jail", "inmate"],
    }
    df = compute_df(doc_tokens)
    weighted = rocchio_reformulate(
        doc_tokens,
        "Coping with overcrowded prisons",
        relevant_docs=["d1", "d2"],
        df=df,
        num_total_docs=len(doc_tokens),
        nonrelevant_docs=None,
        alpha=1.0,
        beta=2.0,
        gamma=0.0,
    )
    terms = {term for term, _ in weighted}
    assert "prison" in terms or "prisons" in terms or "inmates" in terms
    assert "the" not in terms
    assert "to" not in terms
    assert "of" not in terms
    assert "and" not in terms
    assert "a" not in terms
