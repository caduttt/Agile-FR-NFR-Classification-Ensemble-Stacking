from reqstack.augmentation import AugmentationPipeline, CallableAugmenter, FilterConfig, QualityFilter, TemplateVariator
from reqstack.augmentation.quality_filter import flesch_reading_ease
from reqstack.data.splitting import stratified_split


def test_template_variator_keeps_goal():
    tv = TemplateVariator(seed=0)
    story = "As a customer, I want my card data encrypted so that it stays private."
    outs = tv.generate([story], n=3)[0]
    assert outs and all("my card data encrypted" in o for o in outs)
    assert all(o.lower() != story.lower() for o in outs)


def test_quality_filter_rejects_bad_candidates(clean_df):
    qf = QualityFilter(FilterConfig(use_sentence_transformers=False, min_label_prob=0.05)).fit(clean_df.text, clean_df.label)
    orig = clean_df[clean_df.label == "SE"].text.iloc[0]
    cands = [orig, "ok", "zzz zzz zzz zzz zzz zzz zzz zzz", orig.replace("as a", "as an end")]
    ok = qf.filter([orig] * 4, cands, "SE")
    accepted = [c for _, c in ok]
    assert orig not in accepted and "ok" not in accepted and cands[2] not in accepted
    assert qf.stats.total == 4


def test_flesch_is_finite():
    assert -100 < flesch_reading_ease("The system shall respond within two seconds.") < 150


def test_pipeline_balances_minority_classes_only_on_train(clean_df):
    s = stratified_split(clean_df, seed=0)
    pipe = AugmentationPipeline([TemplateVariator(seed=0)], target_per_class=60,
                                filter_config=FilterConfig(use_sentence_transformers=False, min_label_prob=0.05))
    aug, report = pipe.run(s.train)
    assert report.after["FR"] == report.before["FR"]            # majority class untouched
    assert aug[aug.is_augmented].label.ne("FR").all()
    assert aug[aug.is_augmented].source_id.isin(aug[~aug.is_augmented].source_id).all()
    for lab, n in report.before.items():
        if lab != "FR":
            assert report.after[lab] >= min(60, n)
    assert not (set(aug.text) & set(s.test.text))


def test_callable_augmenter_plugs_in():
    aug = CallableAugmenter(lambda t, n: [t.upper()] * n, name="upper")
    assert aug.generate(["abc"], 2) == [["ABC", "ABC"]]
