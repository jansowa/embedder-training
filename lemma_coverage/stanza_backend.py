"""Stanza-backed Polish lemmatizer, imported lazily by the CLI."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .core import LemmaToken


class StanzaPolishLemmatizer:
    def __init__(
        self,
        *,
        use_gpu: bool = False,
        download_model: bool = False,
        model_dir: Path | None = None,
    ) -> None:
        try:
            import stanza
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Stanza is not installed. Run: pip install -r lemma_coverage/requirements.txt"
            ) from exc

        if download_model:
            download_options = {"model_dir": str(model_dir)} if model_dir is not None else {}
            stanza.download("pl", processors="tokenize,pos,lemma", verbose=False, **download_options)
        try:
            pipeline_options = {"dir": str(model_dir)} if model_dir is not None else {}
            self._pipeline = stanza.Pipeline(
                lang="pl",
                processors="tokenize,pos,lemma",
                use_gpu=use_gpu,
                verbose=False,
                **pipeline_options,
            )
        except Exception as exc:
            raise RuntimeError(
                "Could not initialize the Polish Stanza model. Run "
                "`python -m stanza.download pl` or pass --download-stanza-model."
            ) from exc

    def lemmatize_batch(self, texts: Sequence[str]) -> list[list[LemmaToken]]:
        if not texts:
            return []
        documents = self._pipeline.bulk_process(list(texts))
        return [
            [
                LemmaToken(word.lemma or word.text, word.upos)
                for sentence in document.sentences
                for word in sentence.words
            ]
            for document in documents
        ]
