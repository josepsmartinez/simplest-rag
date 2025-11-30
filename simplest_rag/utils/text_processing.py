from typing import Iterable

import numpy as np


def clean_splitted_text(s: str) -> str:
    return s.strip(" \n")


def apply_title_to_text_stream(S: Iterable[str], title: str) -> Iterable[str]:
    return map(lambda s: f"{title} {s}", S)


def text_stream_as_array(S: Iterable[str]) -> np.ndarray:
    return np.array(list(S))
