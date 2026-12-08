"""The chat mix: prompts that share a 13-word run with a test item never reach the model, a cut-off answer is never
kept, and the mixed copy dataset trains on the chats without letting them into its game-only test split."""

import json
from types import SimpleNamespace

import pytest

datasets = pytest.importorskip("datasets")
pytest.importorskip("openai")

from scrapbench import make_chat_mix  # noqa: E402
from scrapbench.make_sft_dataset import build_sft_dataset  # noqa: E402

TEST_ITEM = "Write a short poem about the sea in exactly four lines and do not use any commas at all please"


def test_a_prompt_sharing_thirteen_words_with_a_test_item_is_dropped(monkeypatch):
    copied = f"Hello there. {TEST_ITEM[:-7]} and thanks"
    fresh = "Write a short poem about mountains in five lines, using rhyme and the word granite twice please"
    prompts = datasets.Dataset.from_list([{"prompt": copied}, {"prompt": fresh}, {"prompt": "x" * 3000}])
    monkeypatch.setattr(make_chat_mix, "load_dataset", lambda *args, **kwargs: prompts)
    monkeypatch.setattr(datasets.Dataset, "shuffle", lambda self, seed: self)
    assert make_chat_mix.pick_prompts(1, make_chat_mix.word_runs(TEST_ITEM)) == [fresh]
    with pytest.raises(ValueError, match="only 1 prompts"):
        make_chat_mix.pick_prompts(2, make_chat_mix.word_runs(TEST_ITEM))


@pytest.mark.parametrize(("finish_reason", "kept"), [("stop", "An answer."), ("length", None)])
def test_an_answer_cut_off_at_the_token_cap_is_not_kept(finish_reason, kept):
    choice = SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content="An answer."))
    create = lambda **kwargs: SimpleNamespace(choices=[choice])  # noqa: E731
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert make_chat_mix.answer(client, "qwen", "Hi", 2048) == kept


def test_the_mixed_copy_dataset_trains_on_the_chats_and_tests_on_games_only(tmp_path):
    chat = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
    datasets.Dataset.from_list([{"messages": json.dumps(chat)}] * 3).save_to_disk(str(tmp_path))
    dataset = build_sft_dataset(train_size=10, test_size=4, chat_mix=tmp_path)
    plain = build_sft_dataset(train_size=10, test_size=4)
    sources = dataset["train"]["source"]
    assert sources.count("chat") == 3 and sources.count("scripted") == len(plain["train"])
    assert set(dataset["test"]["source"]) == {"scripted"} and dataset["test"]["seed"] == plain["test"]["seed"]
    chats = [row for row in dataset["train"] if row["source"] == "chat"]
    assert all(json.loads(row["messages"]) == chat and row["tools"] == "[]" and row["seed"] is None for row in chats)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
