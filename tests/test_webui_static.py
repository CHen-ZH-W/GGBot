"""Static WebUI product-contract checks."""

from pathlib import Path

STATIC_DIR = Path(__file__).parents[1] / "ggbot" / "channels" / "webui" / "static"


def test_webui_does_not_render_reasoning_payloads() -> None:
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    assert "m.reasoning" not in app_js
    assert 'class="reasoning"' not in app_js


def test_webui_reconnect_preserves_live_messages_during_active_run() -> None:
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    assert "loadChatMessages(s.session_key, s.chat_id, { preserveLive: !!s.active })" in app_js
    assert "if (opts.preserveLive && chat.messages.length > 0)" in app_js


def test_webui_reconnect_keeps_only_one_current_socket_and_timer() -> None:
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")

    assert "const socket = new WebSocket(wsUrl);" in app_js
    assert "if (ws !== socket) return;" in app_js
    assert "previous.onclose = null;" in app_js
    assert "clearTimeout(reconnectTimer);" in app_js


def test_watcher_empty_report_completion_shows_neutral_detail() -> None:
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    app_css = (STATIC_DIR / "app.css").read_text(encoding="utf-8")

    assert "execution.completion_detail" in app_js
    assert 'class="background-run-detail"' in app_js
    assert "No activity in this period. Report was not generated." in app_js
    assert "schedule.next_run_at" in app_js
    assert "schedule.enabled === false ? 'disabled' : 'scheduled'" in app_js
    assert "schedule.due_today || schedule.execution_today || active" in app_js
    assert "schedule.execution_today || savedActive ? savedExecution : {}" in app_js
    assert 'class="report-run-status-list"' in app_js
    assert ".report-run-status-list .background-run-row" in app_css
    assert "grid-column: 1 / -1" in app_css
    assert ".filter(schedule => schedule.execution && schedule.execution.execution_id)" not in app_js
    assert ".background-run-detail" in app_css


def test_webui_preserves_and_typesets_latex_math() -> None:
    index_html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    app_css = (STATIC_DIR / "app.css").read_text(encoding="utf-8")

    assert "katex@0.18.0/dist/katex.min.css" in index_html
    assert "katex@0.18.0/dist/katex.min.js" in index_html
    assert "katex@0.18.0/dist/contrib/auto-render.min.js" in index_html
    assert "function splitMathSegments(value)" in app_js
    assert "function protectMathSegments(text)" in app_js
    assert "html = html.split(item.token).join(renderMathSource(item.value));" in app_js
    assert "{ left: '$$', right: '$$', display: true }" in app_js
    assert "{ left: '$', right: '$', display: false }" in app_js
    assert "typesetMath(dom.messages);" in app_js
    assert "typesetMath(dom.paperReaderBody);" in app_js
    assert "typesetMath(dom.drawerBody);" in app_js
    assert ".markdown .katex-display, .md-doc .katex-display" in app_css


def test_paper_batch_completion_renders_as_collapsed_process_detail() -> None:
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    app_css = (STATIC_DIR / "app.css").read_text(encoding="utf-8")

    assert "function isPaperBatchProcessMessage(m)" in app_js
    assert "function renderPaperBatchProcessMessage(m)" in app_js
    assert "metadata.presentation === 'collapsed_process_detail'" in app_js
    assert "'<details>'" in app_js
    assert "原批次过程详情" in app_js
    assert "metadata: data.metadata || {}" in app_js
    assert "metadata: m.metadata || {}" in app_js
    assert ".batch-process-card {" in app_css
    assert ".batch-process-card summary {" in app_css


def test_papers_can_edit_and_delete_year_and_authors() -> None:
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    app_css = (STATIC_DIR / "app.css").read_text(encoding="utf-8")

    assert "function editPaperYear(paperId)" in app_js
    assert "function editPaperAuthors(paperId)" in app_js
    assert 'ondblclick="editPaperYear(' in app_js
    assert 'ondblclick="editPaperAuthors(' in app_js
    assert "input.addEventListener('blur', finishYearEdit)" in app_js
    assert "input.addEventListener('blur', finishAuthorsEdit)" in app_js
    assert "value === originalValue" in app_js
    assert "JSON.stringify(authors) === JSON.stringify(originalAuthors)" in app_js
    assert "metadata-save-btn" not in app_js
    assert "metadata-delete-btn" not in app_js
    assert ".metadata-save-btn" not in app_css
    assert ".metadata-delete-btn" not in app_css


def test_papers_use_stable_icons_and_ten_item_pagination() -> None:
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    app_css = (STATIC_DIR / "app.css").read_text(encoding="utf-8")

    assert "const PAPERS_PER_PAGE = 10;" in app_js
    assert "sortedPapers.slice(pageStart, pageStart + PAPERS_PER_PAGE)" in app_js
    assert "function changePapersPage(page)" in app_js
    assert 'class="papers-pagination"' in app_js
    assert 'class="papers-page-picker"' in app_js
    assert 'onchange="changePapersPage(this.value)"' in app_js
    assert "&larr;" in app_js
    assert "&rarr;" in app_js
    assert ">Previous</button>" not in app_js
    assert ">Next</button>" not in app_js
    icon_button_rule = app_css.split("\n.icon-btn {", 1)[1].split("}", 1)[0]
    assert "position: relative;" in icon_button_rule
    watcher_card_rule = app_css.split(".watcher-card {", 1)[1].split("}", 1)[0]
    workflow_card_rule = app_css.split(".workflow-run-card {", 1)[1].split("}", 1)[0]
    assert "position: relative;" in watcher_card_rule
    assert "position: relative;" in workflow_card_rule


def test_papers_table_uses_stable_columns_and_compact_rows() -> None:
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    app_css = (STATIC_DIR / "app.css").read_text(encoding="utf-8")

    assert '<col class="paper-col-title">' in app_js
    assert '<col class="paper-col-actions">' in app_js
    assert "table-layout: fixed;" in app_css
    papers_table_rule = app_css.split(".papers-table table {", 1)[1].split("}", 1)[0]
    assert "min-width:" not in papers_table_rule
    papers_wrapper_rule = app_css.split(".papers-table {", 1)[1].split("}", 1)[0]
    assert "overflow-x:" not in papers_wrapper_rule
    assert ".papers-table tbody tr { height: 64px; }" in app_css
    assert ".paper-title-view strong {" in app_css
    assert "-webkit-line-clamp: 2;" in app_css
    assert ".papers-table .paper-col-authors { width: 15%; }" in app_css


def test_paper_collection_move_picker_is_a_collapsed_directory_tree() -> None:
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    app_css = (STATIC_DIR / "app.css").read_text(encoding="utf-8")

    assert "function renderPaperCollectionPicker(paper)" in app_js
    assert "function renderPaperCollectionPickerNodes(parentId, paperId, selectedId, depth)" in app_js
    assert "if (!collectionId) return '-';" in app_js
    assert "'Unclassified') +" in app_js
    assert "\\', \\'\\')\">Unclassified</button>" in app_js
    assert "const expandedMoveCollectionIds = new Set();" in app_js
    assert "if (children.length && expanded)" in app_js
    assert "ancestors.slice(0, -1)" in app_js
    assert 'aria-haspopup="tree"' in app_js
    assert 'class="paper-collection-cell">' in app_js
    assert '<select class="paper-collection-select"' not in app_js
    assert ".paper-collection-picker-menu {" in app_css
    assert "max-height: 280px;" in app_css


def test_papers_sort_by_title_year_and_authors_with_newest_year_default() -> None:
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    app_css = (STATIC_DIR / "app.css").read_text(encoding="utf-8")

    assert "let paperSortKey = 'year';" in app_js
    assert "let paperSortDirection = 'desc';" in app_js
    assert "function sortedPapersForDisplay(papers)" in app_js
    assert "function changePaperSort(key)" in app_js
    assert "leftMissing ? 1 : -1" in app_js
    assert "renderPaperSortHeader('title', 'Title')" in app_js
    assert "renderPaperSortHeader('year', 'Year')" in app_js
    assert "renderPaperSortHeader('authors', 'Authors')" in app_js
    assert "currentPapersPage = 1;" in app_js
    assert ".papers-table th.paper-sortable button {" in app_css
