"""Shared input handling for the store constructors."""

import re
from collections.abc import Callable, Iterator
from itertools import chain
from pathlib import Path
from typing import Any, TypeAlias

from .crawl import CrawlScope, DirectoryCrawler, RootsInput, _path_from_file_uri
from .document import MarkdownDocument

FileAttributes: TypeAlias = Callable[[Path], dict[str, Any]]


def read_files(
    paths: RootsInput, file_attributes: FileAttributes | None
) -> Iterator[MarkdownDocument]:
    # Match explicit extensions, so a directory upload cannot pick up arbitrary
    # files that happen to contain plain text.
    scope = CrawlScope(
        roots=paths,
        include_patterns=[re.compile(r"\.(md|markdown|txt|pdf)$", re.IGNORECASE)],
    )

    def documents() -> Iterator[MarkdownDocument]:
        for doc in DirectoryCrawler().markdown_documents(scope):
            if file_attributes is not None:
                assert doc.origin is not None
                doc.attributes = file_attributes(_path_from_file_uri(doc.origin))
            yield doc

    # Check the first document before creating a database or hosted resource.
    stream = documents()
    first = next(stream, None)
    if first is None:
        raise ValueError("No Markdown, text or PDF files found")
    return chain([first], stream)
