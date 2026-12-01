"""Parquet sources (Sangraha): stream the text column with pyarrow in batches; one row = one document."""
from typing import Iterator

import pyarrow.parquet as pq

from .common import Document, split_paragraphs


def iter_documents(path, column: str = "text", batch_size: int = 1000,
                   max_docs: int | None = None) -> Iterator[Document]:
    n = 0
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(columns=[column], batch_size=batch_size):
        for text in batch.column(0).to_pylist():
            if not text:
                continue
            yield split_paragraphs(text)
            n += 1
            if max_docs and n >= max_docs:
                return
