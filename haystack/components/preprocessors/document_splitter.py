# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import re
from collections.abc import Callable
from copy import deepcopy
from typing import Any, Literal

from more_itertools import windowed

from haystack import Document, component, logging
from haystack.components.preprocessors._page_numbers import _leading_page_breaks
from haystack.components.preprocessors.sentence_tokenizer import Language, SentenceSplitter, nltk_imports
from haystack.core.serialization import default_from_dict, default_to_dict
from haystack.lazy_imports import LazyImport
from haystack.utils import deserialize_callable, serialize_callable

with LazyImport("Run 'pip install tiktoken'") as tiktoken_imports:
    import tiktoken

logger = logging.getLogger(__name__)

# mapping of split by character, 'function' and 'sentence' don't split by character
_CHARACTER_SPLIT_BY_MAPPING = {"page": "\f", "passage": "\n\n", "period": ".", "word": " ", "line": "\n"}

_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_TABLE_DELIM_RE = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$|^\s*\|\s*:?-+:?\s*\|\s*$")


def _find_protected_spans(text: str) -> list[tuple[int, int]]:
    """
    Finds the character spans of markdown fenced code blocks and tables.

    Each span covers whole lines, including the trailing newline of its last line. An unclosed fence runs to the
    end of the text.
    """
    lines = text.splitlines(keepends=True)
    offsets = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)
    offsets.append(pos)

    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        fence = _FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)
            j = i + 1
            while j < len(lines):
                stripped = lines[j].strip()
                if (
                    _FENCE_RE.match(lines[j])
                    and stripped.startswith(marker[0] * len(marker))
                    and set(stripped) == {marker[0]}
                ):
                    break
                j += 1
            end_line = min(j, len(lines) - 1)
            spans.append((offsets[i], offsets[end_line + 1]))
            i = end_line + 1
            continue
        if "|" in line and i + 1 < len(lines) and _TABLE_DELIM_RE.match(lines[i + 1].rstrip("\r\n")):
            j = i + 2
            while j < len(lines) and lines[j].strip() and "|" in lines[j]:
                j += 1
            spans.append((offsets[i], offsets[j]))
            i = j
            continue
        i += 1
    return spans


def _split_keep_delimiter(text: str, split_at: str, *, drop_trailing_empty: bool) -> list[str]:
    """
    Splits text by the delimiter, keeping the delimiter at the end of each unit.

    When `drop_trailing_empty` is True, the empty unit that results from text ending with the delimiter is removed.
    """
    units = text.split(split_at)
    for i in range(len(units) - 1):
        units[i] += split_at
    if drop_trailing_empty and units and units[-1] == "":
        units.pop()
    return units


@component
class DocumentSplitter:
    """
    Splits long documents into smaller chunks.

    This is a common preprocessing step during indexing. It helps Embedders create meaningful semantic representations
    and prevents exceeding language model context limits.

    The DocumentSplitter is compatible with the following DocumentStores:
    - [Astra](https://docs.haystack.deepset.ai/docs/astradocumentstore)
    - [Chroma](https://docs.haystack.deepset.ai/docs/chromadocumentstore) limited support, overlapping information is
      not stored
    - [Elasticsearch](https://docs.haystack.deepset.ai/docs/elasticsearch-document-store)
    - [OpenSearch](https://docs.haystack.deepset.ai/docs/opensearch-document-store)
    - [Pgvector](https://docs.haystack.deepset.ai/docs/pgvectordocumentstore)
    - [Pinecone](https://docs.haystack.deepset.ai/docs/pinecone-document-store) limited support, overlapping
       information is not stored
    - [Qdrant](https://docs.haystack.deepset.ai/docs/qdrant-document-store)
    - [Weaviate](https://docs.haystack.deepset.ai/docs/weaviatedocumentstore)

    ### Usage example

    ```python
    from haystack import Document
    from haystack.components.preprocessors import DocumentSplitter

    doc = Document(content="Moonlight shimmered softly, wolves howled nearby, night enveloped everything.")

    splitter = DocumentSplitter(split_by="word", split_length=3, split_overlap=0)
    result = splitter.run(documents=[doc])
    ```
    """

    def __init__(
        self,
        split_by: Literal["function", "page", "passage", "period", "word", "line", "sentence", "token"] = "word",
        split_length: int = 200,
        split_overlap: int = 0,
        split_threshold: int = 0,
        splitting_function: Callable[[str], list[str]] | None = None,
        respect_sentence_boundary: bool = False,
        language: Language = "en",
        use_split_rules: bool = True,
        extend_abbreviations: bool = True,
        *,
        skip_empty_documents: bool = True,
        tokenizer_encoding: str = "o200k_base",
    ) -> None:
        """
        Initialize DocumentSplitter.

        :param split_by: The unit for splitting your documents. Choose from:
            - `word` for splitting by spaces (" ")
            - `period` for splitting by periods (".")
            - `page` for splitting by form feed ("\\f")
            - `passage` for splitting by double line breaks ("\\n\\n")
            - `line` for splitting each line ("\\n")
            - `sentence` for splitting by NLTK sentence tokenizer
            - `token` for splitting by token count using tiktoken (requires `pip install tiktoken`)

        :param split_length: The maximum number of units in each split. When splitting by word with
            `respect_sentence_boundary=True`, a single sentence longer than this limit is kept whole in its own split.
        :param split_overlap: The number of overlapping units for each split.
        :param split_threshold: The minimum number of units per split. If a split has fewer units
            than the threshold, it's attached to the previous split.
        :param splitting_function: Necessary when `split_by` is set to "function".
            This is a function which must accept a single `str` as input and return a `list` of `str` as output,
            representing the chunks after splitting.
        :param respect_sentence_boundary: Choose whether to respect sentence boundaries when splitting by "word".
            If True, uses NLTK to detect sentence boundaries, ensuring splits occur only between sentences.
        :param language: Choose the language for the NLTK tokenizer. The default is English ("en").
        :param use_split_rules: Choose whether to use additional split rules when splitting by `sentence`.
        :param extend_abbreviations: Choose whether to extend NLTK's PunktTokenizer abbreviations with a list
            of curated abbreviations, if available. This is currently supported for English ("en") and German ("de").
        :param skip_empty_documents: Choose whether to skip documents with empty content. Default is True.
            Set to False when downstream components in the Pipeline (like LLMDocumentContentExtractor) can extract text
            from non-textual documents.
        :param tokenizer_encoding: The tiktoken encoding to use when `split_by="token"`. Defaults to
            `"o200k_base"` (current OpenAI models). Only used when `split_by="token"`.
            Special-token strings in document content are encoded as ordinary text.
        """

        self.split_by = split_by
        self.split_length = split_length
        self.split_overlap = split_overlap
        self.split_threshold = split_threshold
        self.splitting_function = splitting_function
        self.respect_sentence_boundary = respect_sentence_boundary
        self.language = language
        self.use_split_rules = use_split_rules
        self.extend_abbreviations = extend_abbreviations
        self.skip_empty_documents = skip_empty_documents
        self.tokenizer_encoding = tokenizer_encoding

        self._init_checks(
            split_by=split_by,
            split_length=split_length,
            split_overlap=split_overlap,
            splitting_function=splitting_function,
            respect_sentence_boundary=respect_sentence_boundary,
        )
        self._use_sentence_splitter = split_by == "sentence" or (respect_sentence_boundary and split_by == "word")
        if self._use_sentence_splitter:
            nltk_imports.check()
            self.sentence_splitter: SentenceSplitter | None = None
        if split_by == "token":
            tiktoken_imports.check()
            self._tiktoken_tokenizer: "tiktoken.Encoding | None" = None

    def _init_checks(
        self,
        *,
        split_by: str,
        split_length: int,
        split_overlap: int,
        splitting_function: Callable | None,
        respect_sentence_boundary: bool,
    ) -> None:
        """
        Validates initialization parameters for DocumentSplitter.

        :param split_by: The unit for splitting documents
        :param split_length: The maximum number of units in each split
        :param split_overlap: The number of overlapping units for each split
        :param splitting_function: Custom function for splitting when split_by="function"
        :param respect_sentence_boundary: Whether to respect sentence boundaries when splitting
        :raises ValueError: If any parameter is invalid
        """
        valid_split_by = ["function", "page", "passage", "period", "word", "line", "sentence", "token"]
        if split_by not in valid_split_by:
            raise ValueError(f"split_by must be one of {', '.join(valid_split_by)}.")

        if split_by == "function" and splitting_function is None:
            raise ValueError("When 'split_by' is set to 'function', a valid 'splitting_function' must be provided.")

        if split_length <= 0:
            raise ValueError("split_length must be greater than 0.")

        if split_overlap < 0:
            raise ValueError("split_overlap must be greater than or equal to 0.")

        if split_overlap >= split_length:
            raise ValueError("split_overlap must be less than split_length.")

        if respect_sentence_boundary and split_by != "word":
            logger.warning(
                "The 'respect_sentence_boundary' option is only supported for `split_by='word'`. "
                "The option `respect_sentence_boundary` will be set to `False`."
            )
            self.respect_sentence_boundary = False

    def warm_up(self) -> None:
        """
        Warm up the DocumentSplitter by loading the sentence tokenizer or tiktoken encoder.
        """
        if self._use_sentence_splitter and self.sentence_splitter is None:
            self.sentence_splitter = SentenceSplitter(
                language=self.language,
                use_split_rules=self.use_split_rules,
                extend_abbreviations=self.extend_abbreviations,
                keep_white_spaces=True,
            )
        if self.split_by == "token" and self._tiktoken_tokenizer is None:
            self._tiktoken_tokenizer = tiktoken.get_encoding(self.tokenizer_encoding)

    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        """
        Split documents into smaller parts.

        Splits documents by the unit expressed in `split_by`, with a length of `split_length`
        and an overlap of `split_overlap`.

        :param documents: The documents to split.
        :returns: A dictionary with the following key:
            - `documents`: List of documents with the split texts. Each document includes:
                - A metadata field `source_id` to track the original document.
                - A metadata field `page_number` with the page the chunk starts on, counting form feed
                  ("\f") characters in the original document.
                - All other metadata copied from the original document.

        :raises TypeError: if the input is not a list of Documents.
        :raises ValueError: if the content of a document is None.
        """
        if self._use_sentence_splitter and self.sentence_splitter is None:
            self.warm_up()
        if self.split_by == "token" and self._tiktoken_tokenizer is None:
            self.warm_up()

        if not isinstance(documents, list) or (documents and not isinstance(documents[0], Document)):
            raise TypeError("DocumentSplitter expects a List of Documents as input.")

        split_docs: list[Document] = []
        for doc in documents:
            if doc.content is None:
                raise ValueError(
                    f"DocumentSplitter only works with text documents but content for document ID {doc.id} is None."
                )
            if doc.content == "" and self.skip_empty_documents:
                logger.warning("Document ID {doc_id} has an empty content. Skipping this document.", doc_id=doc.id)
                continue

            split_docs += self._split_document(doc)
        return {"documents": split_docs}

    def _split_document(self, doc: Document) -> list[Document]:
        if self.split_by == "sentence" or self.respect_sentence_boundary:
            return self._split_by_nltk_sentence(doc)

        if self.split_by == "function" and self.splitting_function is not None:
            return self._split_by_function(doc)

        if self.split_by == "token":
            return self._split_by_token(doc)

        return self._split_by_character(doc)

    def _split_by_nltk_sentence(self, doc: Document) -> list[Document]:
        split_docs = []

        result = self.sentence_splitter.split_sentences(doc.content)  # type: ignore # None check is done in run()
        units = [sentence["sentence"] for sentence in result]

        if self.respect_sentence_boundary:
            text_splits, splits_pages, splits_start_idxs = self._concatenate_sentences_based_on_word_amount(
                sentences=units, split_length=self.split_length, split_overlap=self.split_overlap
            )
        else:
            text_splits, splits_pages, splits_start_idxs = self._concatenate_units(
                elements=units,
                split_length=self.split_length,
                split_overlap=self.split_overlap,
                split_threshold=self.split_threshold,
            )
        metadata = deepcopy(doc.meta)
        metadata["source_id"] = doc.id
        split_docs += self._create_docs_from_splits(
            text_splits=text_splits, splits_pages=splits_pages, splits_start_idxs=splits_start_idxs, meta=metadata
        )

        return split_docs

    def _split_by_token(self, doc: Document) -> list[Document]:
        """
        Split a document by token count using tiktoken.

        Encodes the full document text to tokens, slices into chunks of `split_length` tokens
        with `split_overlap` overlap, then decodes each chunk back to a string.
        Stops once a chunk reaches the end of the document, avoiding overlap-only trailing chunks.
        """
        tokens = self._tiktoken_tokenizer.encode_ordinary(doc.content)  # type: ignore[union-attr, arg-type]
        if not tokens:
            if self.skip_empty_documents:
                return []
            metadata = deepcopy(doc.meta)
            metadata["source_id"] = doc.id
            return self._create_docs_from_splits(
                text_splits=[""], splits_pages=[1], splits_start_idxs=[0], meta=metadata
            )

        step = self.split_length - self.split_overlap
        full_text, offsets = self._tiktoken_tokenizer.decode_with_offsets(tokens)  # type: ignore[union-attr]
        offsets.append(len(full_text))

        text_splits: list[str] = []
        splits_pages: list[int] = []
        splits_start_idxs: list[int] = []
        cur_page = 1
        prev_end = 0

        for i in range(0, len(tokens), step):
            chunk_token_count = min(self.split_length, len(tokens) - i)
            chunk_start = offsets[i]
            chunk_end = offsets[i + chunk_token_count]

            if chunk_token_count < self.split_threshold and len(text_splits) > 0:
                overlap_start = offsets[min(i + self.split_overlap, len(tokens))]
                text_splits[-1] += full_text[overlap_start:chunk_end]
            else:
                text_splits.append(full_text[chunk_start:chunk_end])
                splits_pages.append(cur_page)
                splits_start_idxs.append(chunk_start)

            if i + chunk_token_count == len(tokens):
                break

            non_overlap_end = offsets[min(i + step, len(tokens))]
            cur_page += full_text[prev_end:non_overlap_end].count("\f")
            prev_end = non_overlap_end

        metadata = deepcopy(doc.meta)
        metadata["source_id"] = doc.id
        return self._create_docs_from_splits(
            text_splits=text_splits, splits_pages=splits_pages, splits_start_idxs=splits_start_idxs, meta=metadata
        )

    def _split_by_character(self, doc: Document) -> list[Document]:
        split_at = _CHARACTER_SPLIT_BY_MAPPING[self.split_by]
        content: str = doc.content  # type: ignore[assignment]
        protected = _find_protected_spans(content)
        if not protected:
            units = content.split(split_at)
            # Add the delimiter back to all units except the last one
            for i in range(len(units) - 1):
                units[i] += split_at
            text_splits, splits_pages, splits_start_idxs = self._concatenate_units(
                units, self.split_length, self.split_overlap, self.split_threshold
            )
        else:
            # Fenced code blocks and tables are kept whole as single units; only prose is split.
            # A protected unit weighs as many split units as it really contains, so the chunk limit is respected
            # around it and an oversized block ends up alone in its own chunk.
            units = []
            weights = []
            pos = 0
            for start, end in protected:
                if start > pos:
                    prose = _split_keep_delimiter(content[pos:start], split_at, drop_trailing_empty=True)
                    units.extend(prose)
                    weights.extend([1] * len(prose))
                block_units = _split_keep_delimiter(content[start:end], split_at, drop_trailing_empty=True)
                block_weight = max(1, len(block_units))
                # absorb blank lines directly following the block so they don't form whitespace-only chunks
                while end < len(content):
                    nl = content.find("\n", end)
                    line_end = len(content) if nl == -1 else nl + 1
                    if content[end:line_end].strip():
                        break
                    end = line_end
                    if nl == -1:
                        break
                units.append(content[start:end])
                weights.append(block_weight)
                pos = end
            if pos < len(content):
                prose = _split_keep_delimiter(content[pos:], split_at, drop_trailing_empty=False)
                units.extend(prose)
                weights.extend([1] * len(prose))
            text_splits, splits_pages, splits_start_idxs = self._concatenate_weighted_units(units, weights)
        metadata = deepcopy(doc.meta)
        metadata["source_id"] = doc.id
        return self._create_docs_from_splits(
            text_splits=text_splits, splits_pages=splits_pages, splits_start_idxs=splits_start_idxs, meta=metadata
        )

    def _split_by_function(self, doc: Document) -> list[Document]:
        # the check for None is done already in the run method
        splits = self.splitting_function(doc.content)  # type: ignore
        content: str = doc.content  # type: ignore[assignment]

        text_splits: list[str] = []
        splits_pages: list[int] = []
        splits_start_idxs: list[int] = []
        cur_start_idx = 0
        cur_page = 1
        prev_start_idx = 0

        for split in splits:
            if self.skip_empty_documents and len(split) == 0:
                continue

            # A splitting function may transform the text, so a split is not guaranteed to appear
            # verbatim in the source. Locate it when possible and fall back to the running offset.
            found_idx = content.find(split, cur_start_idx)
            if found_idx == -1 and text_splits:
                # The split may legitimately start before the end of the previous split, e.g. an
                # overlapping/sliding-window splitting function. Retry allowing it to be found
                # anywhere after the start of the previous split, so it isn't missed just because
                # the forward-only search above already moved past it.
                found_idx = content.find(split, prev_start_idx + 1)

            if found_idx != -1:
                cur_start_idx = found_idx
                cur_page = 1 + content.count("\f", 0, found_idx)

            text_splits.append(split)
            splits_start_idxs.append(cur_start_idx)
            splits_pages.append(cur_page)

            prev_start_idx = cur_start_idx
            cur_start_idx += len(split)
            if found_idx == -1:
                cur_page += split.count("\f")

        metadata = deepcopy(doc.meta)
        metadata["source_id"] = doc.id
        return self._create_docs_from_splits(
            text_splits=text_splits, splits_pages=splits_pages, splits_start_idxs=splits_start_idxs, meta=metadata
        )

    def _concatenate_weighted_units(
        self, units: list[str], weights: list[int]
    ) -> tuple[list[str], list[int], list[int]]:
        """
        Greedily packs units into chunks whose total weight stays within `split_length`.

        A unit heavier than `split_length` (a protected code block or table) is placed alone in its own chunk.
        Overlap and threshold merging work on weights and never add prose to a chunk that is already oversized.
        """
        split_length, split_overlap, split_threshold = self.split_length, self.split_overlap, self.split_threshold
        offsets = [0]
        for unit in units:
            offsets.append(offsets[-1] + len(unit))

        text_splits: list[str] = []
        splits_pages: list[int] = []
        splits_start_idxs: list[int] = []
        chunk_bounds: list[tuple[int, int]] = []
        chunk_weights: list[int] = []
        full_text = "".join(units)

        i = 0
        n = len(units)
        while i < n:
            start = i
            overlap_weight = 0
            if chunk_bounds and split_overlap > 0:
                prev_start = chunk_bounds[-1][0]
                while start - 1 >= prev_start and overlap_weight + weights[start - 1] <= split_overlap:
                    start -= 1
                    overlap_weight += weights[start]
                # never let overlapping units push the next unit over the limit
                while start < i and overlap_weight + weights[i] > split_length:
                    overlap_weight -= weights[start]
                    start += 1
            total = overlap_weight
            j = i
            while j < n and (j == i or total + weights[j] <= split_length):
                total += weights[j]
                j += 1

            new_text = "".join(units[i:j])
            if (
                chunk_bounds
                and total < split_threshold
                and chunk_weights[-1] <= split_length
            ):
                text_splits[-1] += new_text
                chunk_bounds[-1] = (chunk_bounds[-1][0], j)
                chunk_weights[-1] += sum(weights[i:j])
            elif chunk_bounds and split_overlap > 0 and not new_text:
                pass
            elif not self.skip_empty_documents or "".join(units[start:j]):
                text_splits.append("".join(units[start:j]))
                splits_start_idxs.append(offsets[start])
                splits_pages.append(1 + full_text.count("\f", 0, offsets[start]))
                chunk_bounds.append((start, j))
                chunk_weights.append(total)
            i = j

        return text_splits, splits_pages, splits_start_idxs

    def _concatenate_units(
        self, elements: list[str], split_length: int, split_overlap: int, split_threshold: int
    ) -> tuple[list[str], list[int], list[int]]:
        """
        Concatenates the elements into parts of split_length units.

        Keeps track of the original page number that each element belongs. If the length of the current units is less
        than the pre-defined `split_threshold`, it does not create a new split. Instead, it concatenates the current
        units with the last split, preventing the creation of excessively small splits.
        A trailing segment that adds no new text beyond the already covered units (an overlap-only window,
        or a window holding only the empty artifact of a trailing delimiter) is skipped instead of
        creating a redundant chunk.
        """
        step = split_length - split_overlap

        text_splits: list[str] = []
        splits_pages: list[int] = []
        splits_start_idxs: list[int] = []
        cur_start_idx = 0
        cur_page = 1
        segments = windowed(elements, n=split_length, step=step)
        # Number of leading units already covered by previous segments. The yielded segments advance by
        # `step`, so the segment at index i starts at unit i * step.
        covered_unit_count = 0

        for seg_index, seg in enumerate(segments):
            current_units = [unit for unit in seg if unit is not None]
            txt = "".join(current_units)

            # Skip a segment that adds no new text: every unit past the already covered ones is empty.
            # Emitting it would create a chunk fully contained in a previous chunk. This mirrors the
            # overlap-only trailing chunk fix of `_split_by_token` for the character-based split modes.
            new_units = current_units[max(0, covered_unit_count - seg_index * step) :]
            if split_overlap > 0 and text_splits and not "".join(new_units):
                continue
            covered_unit_count = max(covered_unit_count, seg_index * step + len(current_units))

            # check if length of current units is below split_threshold
            if len(current_units) < split_threshold and len(text_splits) > 0:
                # concatenate the last split with the current one. The first `split_overlap` units
                # of this segment are already part of the previous split (that is what the overlap
                # is), so only append the units beyond the overlap; otherwise the overlapping text
                # would be duplicated and the merged chunk would not be present in the source.
                text_splits[-1] += "".join(current_units[split_overlap:])

            # NOTE: If skip_empty_documents is True, this line skips documents that have content=""
            elif not self.skip_empty_documents or len(txt) > 0:
                text_splits.append(txt)
                splits_pages.append(cur_page)
                splits_start_idxs.append(cur_start_idx)

            processed_units = current_units[: split_length - split_overlap]
            cur_start_idx += len("".join(processed_units))

            if self.split_by == "page":
                num_page_breaks = len(processed_units)
            else:
                num_page_breaks = sum(processed_unit.count("\f") for processed_unit in processed_units)

            cur_page += num_page_breaks

        return text_splits, splits_pages, splits_start_idxs

    def _create_docs_from_splits(
        self, text_splits: list[str], splits_pages: list[int], splits_start_idxs: list[int], meta: dict[str, Any]
    ) -> list[Document]:
        """
        Creates Document objects from splits enriching them with page number and the metadata of the original document.
        """
        documents: list[Document] = []

        for i, (txt, split_idx) in enumerate(zip(text_splits, splits_start_idxs, strict=True)):
            copied_meta = deepcopy(meta)
            copied_meta["page_number"] = splits_pages[i] + _leading_page_breaks(txt)
            copied_meta["split_id"] = i
            copied_meta["split_idx_start"] = split_idx
            doc = Document(content=txt, meta=copied_meta)
            documents.append(doc)

            if self.split_overlap <= 0:
                continue

            doc.meta["_split_overlap"] = []

            if i == 0:
                continue

            doc_start_idx = splits_start_idxs[i]
            previous_doc = documents[i - 1]
            previous_doc_start_idx = splits_start_idxs[i - 1]
            self._add_split_overlap_information(doc, doc_start_idx, previous_doc, previous_doc_start_idx)

        return documents

    @staticmethod
    def _add_split_overlap_information(
        current_doc: Document, current_doc_start_idx: int, previous_doc: Document, previous_doc_start_idx: int
    ) -> None:
        """
        Adds split overlap information to the current and previous Document's meta.

        :param current_doc: The Document that is being split.
        :param current_doc_start_idx: The starting index of the current Document.
        :param previous_doc: The Document that was split before the current Document.
        :param previous_doc_start_idx: The starting index of the previous Document.
        """
        overlapping_range = (current_doc_start_idx - previous_doc_start_idx, len(previous_doc.content))  # type: ignore

        if overlapping_range[0] < overlapping_range[1]:
            overlapping_str = previous_doc.content[overlapping_range[0] : overlapping_range[1]]  # type: ignore

            if current_doc.content.startswith(overlapping_str):  # type: ignore
                # add split overlap information to this Document regarding the previous Document
                current_doc.meta["_split_overlap"].append({"doc_id": previous_doc.id, "range": overlapping_range})

                # add split overlap information to previous Document regarding this Document
                overlapping_range = (0, overlapping_range[1] - overlapping_range[0])
                previous_doc.meta["_split_overlap"].append({"doc_id": current_doc.id, "range": overlapping_range})

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.
        """
        serialized = default_to_dict(
            self,
            split_by=self.split_by,
            split_length=self.split_length,
            split_overlap=self.split_overlap,
            split_threshold=self.split_threshold,
            respect_sentence_boundary=self.respect_sentence_boundary,
            language=self.language,
            use_split_rules=self.use_split_rules,
            extend_abbreviations=self.extend_abbreviations,
            skip_empty_documents=self.skip_empty_documents,
            tokenizer_encoding=self.tokenizer_encoding,
        )
        if self.splitting_function:
            serialized["init_parameters"]["splitting_function"] = serialize_callable(self.splitting_function)
        return serialized

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentSplitter":
        """
        Deserializes the component from a dictionary.
        """
        init_params = data.get("init_parameters", {})

        splitting_function = init_params.get("splitting_function", None)
        if splitting_function:
            init_params["splitting_function"] = deserialize_callable(splitting_function)

        return default_from_dict(cls, data)

    @staticmethod
    def _concatenate_sentences_based_on_word_amount(
        sentences: list[str], split_length: int, split_overlap: int
    ) -> tuple[list[str], list[int], list[int]]:
        """
        Groups the sentences into chunks of `split_length` words while respecting sentence boundaries.

        This function is only used when splitting by `word` and `respect_sentence_boundary` is set to `True`, i.e.:
        with NLTK sentence tokenizer.

        :param sentences: The list of sentences to split.
        :param split_length: The maximum number of words in each split.
        :param split_overlap: The number of overlapping words in each split.
        :returns: A tuple containing the concatenated sentences, the start page numbers, and the start indices.
        """
        # chunk information
        chunk_word_count = 0
        chunk_starting_page_number = 1
        chunk_start_idx = 0
        current_chunk: list[str] = []
        # output lists
        split_start_page_numbers = []
        list_of_splits: list[list[str]] = []
        split_start_indices = []

        for sentence_idx, sentence in enumerate(sentences):
            current_chunk.append(sentence)
            chunk_word_count += len(sentence.split())
            next_sentence_word_count = (
                len(sentences[sentence_idx + 1].split()) if sentence_idx < len(sentences) - 1 else 0
            )

            # Number of words in the current chunk plus the next sentence is larger than the split_length,
            # or we reached the last sentence
            if (chunk_word_count + next_sentence_word_count) > split_length or sentence_idx == len(sentences) - 1:
                #  Save current chunk and start a new one
                list_of_splits.append(current_chunk)
                split_start_page_numbers.append(chunk_starting_page_number)
                split_start_indices.append(chunk_start_idx)

                # Get the number of sentences that overlap with the next chunk
                num_sentences_to_keep = DocumentSplitter._number_of_sentences_to_keep(
                    sentences=current_chunk,
                    split_overlap=split_overlap,
                    overlap_word_budget=split_length - next_sentence_word_count,
                )
                # Set up information for the new chunk
                if num_sentences_to_keep > 0:
                    # Processed sentences are the ones that are not overlapping with the next chunk
                    processed_sentences = current_chunk[:-num_sentences_to_keep]
                    chunk_starting_page_number += sum(sent.count("\f") for sent in processed_sentences)
                    chunk_start_idx += len("".join(processed_sentences))
                    # Next chunk starts with the sentences that were overlapping with the previous chunk
                    current_chunk = current_chunk[-num_sentences_to_keep:]
                    chunk_word_count = sum(len(s.split()) for s in current_chunk)
                else:
                    # Here processed_sentences is the same as current_chunk since there is no overlap
                    chunk_starting_page_number += sum(sent.count("\f") for sent in current_chunk)
                    chunk_start_idx += len("".join(current_chunk))
                    current_chunk = []
                    chunk_word_count = 0

        # Concatenate the sentences together within each split
        text_splits = []
        for split in list_of_splits:
            text = "".join(split)
            if len(text) > 0:
                text_splits.append(text)

        return text_splits, split_start_page_numbers, split_start_indices

    @staticmethod
    def _number_of_sentences_to_keep(sentences: list[str], split_overlap: int, overlap_word_budget: int) -> int:
        """
        Returns the number of sentences to keep in the next chunk based on `split_overlap` and `overlap_word_budget`.

        :param sentences: The list of sentences to split.
        :param split_overlap: The number of overlapping words in each split.
        :param overlap_word_budget: The space left for overlap after accounting for the next sentence, in words.
        :returns: The number of sentences to keep in the next chunk.
        """
        # If the split_overlap is 0, we don't need to keep any sentences
        if split_overlap == 0:
            return 0

        num_sentences_to_keep = 0
        num_words = 0
        # Next overlapping Document should not start exactly the same as the previous one, so we skip the first sentence
        for sent in reversed(sentences[1:]):
            num_words += len(sent.split())
            if num_words > overlap_word_budget:
                break
            num_sentences_to_keep += 1
            if num_words >= split_overlap:
                break
        return num_sentences_to_keep
