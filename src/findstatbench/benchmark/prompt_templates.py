"""Centralized prompt templates for FindStatBench."""

from __future__ import annotations

from typing import Any, Iterable, Mapping


def _render_notes(lines: Iterable[str], heading: str) -> str:
    cleaned = [line for line in lines if line]
    if not cleaned:
        return f"{heading}: None provided."
    return "\n".join([f"{heading}:", *[f"- {line}" for line in cleaned]])


def _show_raw(value: str) -> str:
    return value if value else '""'


def format_examples(examples: Iterable[Mapping[str, Any]]) -> str:
    """Render public example pairs for prompts."""
    lines: list[str] = []
    for example in examples:
        lhs = _show_raw(example["input_object"]["normalized"])
        rhs = example.get("output_int")
        if rhs is None:
            rhs = _show_raw(example["output_object"]["normalized"])
        lines.append(f"- obj = {lhs} -> {rhs}")
    return "\n".join(lines) if lines else "- No public examples available."


def render_statistic_prompt(
    statistic: Mapping[str, Any],
    collection: Mapping[str, Any] | None,
    public_examples: Iterable[Mapping[str, Any]],
) -> str:
    """Render a statistic-synthesis prompt."""
    collection = collection or {}
    encoding_details = collection.get("encoding_details") or collection.get("canonicalization_notes") or []
    enumerative = collection.get("enumerative_info") or []
    return "\n".join(
        [
            "Write only Python code that defines `def solve(obj):`.",
            "Do not include explanation, prose, tests, or Markdown.",
            "The function must return an integer.",
            "You may use the Python standard library only.",
            "",
            f"FindStat statistic identifier: {statistic['statistic_id']}",
            f"Statistic name: {statistic['title']}",
            f"Collection: {statistic['collection']['name']}",
            f"Collection URL: {collection.get('url') or statistic['collection'].get('url') or ''}",
            "",
            "Collection definition:",
            collection.get("definition") or "Not available.",
            "",
            _render_notes(encoding_details, "Encoding notes"),
            "",
            _render_notes(enumerative, "Enumerative notes"),
            "",
            "Statistic description:",
            statistic["full_description"] or statistic["description_first_line"],
            "",
            "Public examples:",
            format_examples(public_examples),
            "",
            "Return only Python code defining `def solve(obj):`.",
        ]
    )


def render_closed_book_statistic_prompt(
    statistic: Mapping[str, Any],
    collection: Mapping[str, Any] | None,
    public_examples: Iterable[Mapping[str, Any]],
) -> str:
    """Render a closed-book statistic prompt without source attribution."""
    collection = collection or {}
    encoding_details = collection.get("encoding_details") or collection.get("canonicalization_notes") or []
    enumerative = collection.get("enumerative_info") or []
    return "\n".join(
        [
            "Write only Python code that defines `def solve(obj):`.",
            "Do not include explanation, prose, tests, or Markdown.",
            "The function must return an integer.",
            "You may use the Python standard library only.",
            "",
            f"Task name: {statistic['title']}",
            f"Collection: {statistic['collection']['name']}",
            "",
            "Collection definition:",
            collection.get("definition") or "Not available.",
            "",
            _render_notes(encoding_details, "Encoding notes"),
            "",
            _render_notes(enumerative, "Enumerative notes"),
            "",
            "Task description:",
            statistic["full_description"] or statistic["description_first_line"],
            "",
            "Public examples:",
            format_examples(public_examples),
            "",
            "Return only Python code defining `def solve(obj):`.",
        ]
    )


def render_map_prompt(
    mapping_record: Mapping[str, Any],
    domain_collection: Mapping[str, Any] | None,
    codomain_collection: Mapping[str, Any] | None,
    public_examples: Iterable[Mapping[str, Any]],
) -> str:
    """Render a map-synthesis prompt."""
    domain_collection = domain_collection or {}
    codomain_collection = codomain_collection or {}
    domain_notes = domain_collection.get("encoding_details") or domain_collection.get("canonicalization_notes") or []
    codomain_notes = codomain_collection.get("encoding_details") or codomain_collection.get("canonicalization_notes") or []
    return "\n".join(
        [
            "Write only Python code that defines `def solve(obj):`.",
            "Do not include explanation, prose, tests, or Markdown.",
            "The function must return the mapped object in canonical encoding.",
            "You may use the Python standard library only.",
            "",
            f"FindStat map identifier: {mapping_record['map_id']}",
            f"Map name: {mapping_record['title']}",
            f"Domain collection: {mapping_record['domain']['name']}",
            f"Codomain collection: {mapping_record['codomain']['name']}",
            "",
            "Domain definition:",
            domain_collection.get("definition") or "Not available.",
            "",
            _render_notes(domain_notes, "Domain encoding notes"),
            "",
            "Codomain definition:",
            codomain_collection.get("definition") or "Not available.",
            "",
            _render_notes(codomain_notes, "Codomain encoding notes"),
            "",
            "Map description:",
            mapping_record["full_description"] or mapping_record["title"],
            "",
            _render_notes(mapping_record.get("properties", []), "Map properties"),
            "",
            "Public examples:",
            format_examples(public_examples),
            "",
            "Return only Python code defining `def solve(obj):`.",
        ]
    )


def render_closed_book_map_prompt(
    mapping_record: Mapping[str, Any],
    domain_collection: Mapping[str, Any] | None,
    codomain_collection: Mapping[str, Any] | None,
    public_examples: Iterable[Mapping[str, Any]],
) -> str:
    """Render a closed-book map prompt without source attribution."""
    domain_collection = domain_collection or {}
    codomain_collection = codomain_collection or {}
    domain_notes = domain_collection.get("encoding_details") or domain_collection.get("canonicalization_notes") or []
    codomain_notes = codomain_collection.get("encoding_details") or codomain_collection.get("canonicalization_notes") or []
    return "\n".join(
        [
            "Write only Python code that defines `def solve(obj):`.",
            "Do not include explanation, prose, tests, or Markdown.",
            "The function must return the mapped object in canonical encoding.",
            "You may use the Python standard library only.",
            "",
            f"Task name: {mapping_record['title']}",
            f"Domain collection: {mapping_record['domain']['name']}",
            f"Codomain collection: {mapping_record['codomain']['name']}",
            "",
            "Domain definition:",
            domain_collection.get("definition") or "Not available.",
            "",
            _render_notes(domain_notes, "Domain encoding notes"),
            "",
            "Codomain definition:",
            codomain_collection.get("definition") or "Not available.",
            "",
            _render_notes(codomain_notes, "Codomain encoding notes"),
            "",
            "Task description:",
            mapping_record["full_description"] or mapping_record["title"],
            "",
            _render_notes(mapping_record.get("properties", []), "Task properties"),
            "",
            "Public examples:",
            format_examples(public_examples),
            "",
            "Return only Python code defining `def solve(obj):`.",
        ]
    )


def render_direct_answer_prompt(
    task_type: str,
    source_id: str,
    source_name: str,
    description: str,
    public_examples: Iterable[Mapping[str, Any]],
    evaluation_input: Mapping[str, Any],
) -> str:
    """Render a direct-answer prompt for a concrete instance."""
    question = (
        "Return only the integer."
        if task_type == "statistic"
        else "Return only the mapped object in canonical encoding."
    )
    return "\n".join(
        [
            f"FindStat {task_type} identifier: {source_id}",
            f"Name: {source_name}",
            "",
            "Description:",
            description,
            "",
            "Public examples:",
            format_examples(public_examples),
            "",
            f"Question: what is the answer for obj = {_show_raw(evaluation_input['normalized'])}?",
            question,
        ]
    )
