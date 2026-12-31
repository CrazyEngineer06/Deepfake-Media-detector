from itertools import pairwise

import numpy as np
import pytest

from data.build_raid_manifest import assign_split, group_key, group_split, prepare
from detectors.text.cleaning import GIVEAWAY, clean, strip_opening
from detectors.text.dataset import SHORTEST, balanced_passages, random_passage
from detectors.text.inference import (
    MIN_ENGLISH,
    PASSAGE_WORDS,
    english_share,
    passages,
    sentences,
    statistics,
)
from detectors.text.model import STRIDE, WINDOW, window_starts
from detectors.text.train import batches
from scripts.download_raid_attacks import records

STORY = "The old man walked to the sea. It was cold! Did he mind? He did not, and he said so. " * 20


def test_cleaning_removes_how_a_dataset_was_collected():
    wrapped = "We do not know\nwhy it's \u201cwell-known\u201d, or so."
    tokenised = 'We do not know why it \'s " well - known " , or so .'
    assert clean(wrapped) == clean(tokenised) == "We do not know why it's well known, or so."
    assert clean("**Bold**\u200b text\x00 #tag") == "Bold text tag"
    assert clean(clean(wrapped)) == clean(wrapped)


def test_only_an_assistants_opening_is_removed():
    assert strip_opening("Sure! Here is a possible abstract:\n\nWe show X: y.") == "We show X: y."
    for text in ("Here we show that: x", "Certainly not true.", "We are here: now"):
        assert strip_opening(text) == text


def test_giveaways():
    assert GIVEAWAY.search("As an AI language model, I cannot")
    assert not GIVEAWAY.search("As an aide to the mayor, I am sorry for the delay")


def test_related_texts_share_a_split_and_held_out_ones_stay_out_of_training():
    row = {"domain": "books", "title": "A  Title", "source_id": "1"}
    assert group_key(row) == group_key({**row, "title": "a title", "source_id": "2"})
    assert group_key({**row, "title": ""}) == "books|1"
    for index in range(300):
        group = f"books|{index}"
        seen = assign_split(group, "books", "openai")
        assert seen == assign_split(group, "books", "human")
        assert assign_split(group, "books", "cohere") == (
            "test_unseen_llm" if group_split(group) == "test" else None
        )
        assert seen in {"train", "validation", "calibration", "test_seen"}
        assert assign_split(group, "reviews", "openai") == "test_unseen_domain"
        assert assign_split(group, "reviews", "mistral") is None


def test_preparation_is_the_same_for_every_text():
    assert prepare("Here is the text:\nHello\nworld") == "Hello world"


def test_training_passages_are_balanced():
    rows = [{"label": 0, "generator": "human", "text": STORY}] * 10
    rows += [{"label": 1, "generator": name, "text": STORY} for name in "abc" for _ in range(20)]
    texts, truth = balanced_passages(rows, np.random.default_rng(0))
    assert len(texts) == 20 and truth.sum() == 10
    assert all(len(t.split()) >= SHORTEST for t in texts)
    assert random_passage("only three words", np.random.default_rng(0)) == "only three words"


@pytest.mark.parametrize("length", [0, 10, WINDOW, WINDOW + 1, WINDOW + STRIDE, 1000])
def test_windows_cover_the_whole_text(length):
    starts = window_starts(length)
    assert starts[0] == 0 and starts[-1] + WINDOW >= length
    assert all(b - a <= STRIDE for a, b in pairwise(starts))
    assert len(starts) == 1 or starts[-1] + WINDOW == length


def test_batches_use_every_text_once():
    windows = [[1] * n for n in range(1, 103)]
    plan = batches(windows, 8, np.random.default_rng(0))
    assert sorted(np.concatenate(plan).tolist()) == list(range(102))


def test_sentences_and_passages_point_into_the_original_text():
    text = 'One two. "Three?"  Four\n\nfive six! '
    parts = [text[a:b] for a, b in sentences(text)]
    assert parts == ["One two.", '"Three?"', "Four", "five six!"]
    spans = sentences(STORY)
    runs = passages(STORY, spans)
    for first, end in runs:
        words = len(STORY[spans[first][0] : spans[end - 1][1]].split())
        assert words >= PASSAGE_WORDS
    assert runs[-1][1] == len(spans)
    assert passages(text, sentences(text)) == []


def test_statistics():
    facts = statistics(STORY, sentences(STORY))
    assert facts["words"] == len(STORY.split()) and facts["sentences"] == 80
    assert facts["different_words_in_first_100"] < 20
    assert statistics("Hi.", [(0, 3)])["different_words_in_first_100"] is None


def test_language_check():
    french = "Le chat est sur la table et il ne veut pas descendre parce que le chien dort en bas"
    assert english_share(STORY) > MIN_ENGLISH > english_share(french)


def test_records_cut_from_the_middle_of_a_file():
    key = "00000000-0000-0000-0000-00000000000"

    def row(i, text):
        ids = f"{key}{i},{key}{i},{key}{i}"
        return f'{ids},gpt4,greedy,no,synonym,books,"A, title",ask,"{text}"\n'

    piece = "e second half\nof a row\n" + row(1, "two\nlines") + row(2, "x") + row(3, "cu")[:-9]
    found = records(piece.encode())
    assert [r["generation"] for r in found] == ["two\nlines", "x"]
    assert found[0]["title"] == "A, title" and found[0]["attack"] == "synonym"
