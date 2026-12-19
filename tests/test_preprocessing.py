from reqstack.data.preprocessing import TextPreprocessor, is_user_story, parse_user_story, preprocess_dataframe
from reqstack.data.splitting import make_folds, stratified_split


def test_cleaning_steps():
    pre = TextPreprocessor()
    raw = "  - As a <b>User</b>,   I want   https://x.io the “page” to load!!!  "
    assert pre.clean(raw) == 'as a user , i want the "page" to load!'


def test_case_preserved_when_disabled():
    assert TextPreprocessor(lowercase=False).clean("As A User") == "As A User"


def test_parse_user_story():
    p = parse_user_story("As a nurse, I want records encrypted so that data stays private.")
    assert p == {"role": "nurse", "goal": "records encrypted", "benefit": "data stays private"}
    assert not is_user_story("The system shall log all access.")


def test_preprocess_dataframe_encodes_labels(synthetic_df):
    out = preprocess_dataframe(synthetic_df)
    assert {"text", "label", "label_id"} <= set(out.columns)
    assert out["text"].is_unique


def test_stratified_split_is_disjoint_and_stratified(clean_df):
    s = stratified_split(clean_df, seed=1)
    n = len(clean_df)
    assert abs(len(s.train) / n - 0.70) < 0.02 and abs(len(s.test) / n - 0.15) < 0.02
    assert not (set(s.train.text) & set(s.test.text)) and not (set(s.val.text) & set(s.test.text))
    full = clean_df.label.value_counts(normalize=True)
    tr = s.train.label.value_counts(normalize=True)
    assert (full - tr).abs().max() < 0.02


def test_folds_cover_everything_once(clean_df):
    folds = make_folds(clean_df.label_id.values, 5)
    held = sorted(i for _, va in folds for i in va)
    assert held == list(range(len(clean_df)))
