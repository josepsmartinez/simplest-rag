from os import PathLike
import json

from simplest_rag.utils.text_processing import (
    apply_title_to_text_stream,
    clean_splitted_text,
)


class DataDocument:
    def __init__(self, title: str, content: str):
        self.title = title
        self.content = content

    @classmethod
    def from_json(cls, json_path: PathLike) -> "DataDocument":
        with open(json_path) as fp:
            document_data = json.load(fp)
        return cls(document_data["title"], document_data["content"])

    def as_sentences(self):
        sentences = map(clean_splitted_text, self.content.split("."))
        return list(apply_title_to_text_stream(sentences, self.title))

    def as_paragraphs(self):
        paragraphs = map(clean_splitted_text, self.content.split("\n\n"))
        return list(apply_title_to_text_stream(paragraphs, self.title))
