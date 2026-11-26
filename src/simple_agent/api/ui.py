"""Безопасное отображение Markdown-ответа и найденных источников."""

from html import escape

from markdown_it import MarkdownIt

from simple_agent.api.schemas import AnswerResponse


def render_answer(result: AnswerResponse) -> str:
    # HTML модели не исполняется; переносы, списки и выделения Markdown сохраняются.
    markdown = MarkdownIt("commonmark", {"html": False, "breaks": True})
    content = markdown.render(result.answer)
    if not result.sources:
        return content
    sources = []
    for source in result.sources:
        title = escape(source.title or source.slug)
        edition = escape(source.edition)
        text = escape(source.text)
        sources.append(
            f"<details><summary>[{source.reference}] {title}</summary>"
            f'<p class="source-meta">{edition} · Сходство: {source.cosine:.3f}</p>'
            f'<div class="source-text">{text}</div></details>'
        )
    return (
        content
        + '<section class="sources"><h2>Найденные источники</h2>'
        + "".join(sources)
        + "</section>"
    )
