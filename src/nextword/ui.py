import argparse
import socket
import sys
from typing import Optional, Sequence

from nextword.editing import insert_suggestion
from nextword.errors import NextWordError, RuntimeFailure, UsageError
from nextword.ui_state import DEFAULT_COUNT, SuggestionService, clamp_count, format_label


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nextword-ui", description="Local web page that suggests the next word of your lyrics."
    )
    parser.add_argument("--model", default="models/next_word", help="folder with the saved model")
    parser.add_argument("--host", default="127.0.0.1", help="address to bind to (default: local only)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    return parser


def _check_port(host: str, port: int) -> None:
    if not 1 <= port <= 65535:
        raise UsageError("--port must be between 1 and 65535.")
    with socket.socket() as probe:
        try:
            probe.bind((host, port))
        except OSError as exc:
            raise RuntimeFailure(
                f"port {port} is already in use or not available ({exc.strerror}). Use --port to choose another."
            ) from exc


def build_page(service: SuggestionService) -> None:
    from nicegui import ui

    @ui.page("/")
    def index() -> None:
        ui.label("Lyrics next-word suggestions").classes("text-h5")
        status = ui.label().classes("text-grey-7")
        buttons = ui.row().classes("items-center gap-2")
        area = (
            ui.textarea(label="Write your lyrics here", on_change=lambda _e: refresh())
            .props("autofocus outlined debounce=150")
            .classes("w-full")
            .style("min-height: 12rem")
        )
        count = ui.number(
            label="Number of suggestions",
            value=DEFAULT_COUNT,
            min=1,
            max=10,
            step=1,
            precision=0,
            on_change=lambda _e: refresh(),
        ).classes("w-48")

        def refresh() -> None:
            result = service.suggest(area.value or "", clamp_count(count.value))
            buttons.clear()
            with buttons:
                for suggestion in result.suggestions:
                    ui.button(
                        format_label(suggestion),
                        on_click=lambda _e, w=suggestion.word: choose(w),
                    )
            status.set_text(result.status)

        def choose(word: str) -> None:
            area.value = insert_suggestion(area.value or "", word)
            area.run_method("focus")

        if not service.ready:
            status.classes("text-negative")
        refresh()


def run_app(service: SuggestionService, host: str, port: int, show: bool) -> None:
    from nicegui import ui

    build_page(service)
    ui.run(host=host, port=port, show=show, reload=False, title="Lyrics next-word suggestions")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _check_port(args.host, args.port)
        service = SuggestionService.load(args.model)
        if service.problem:
            print(f"warning: {service.problem}", file=sys.stderr)
        run_app(service, args.host, args.port, show=not args.no_browser)
    except NextWordError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        pass
    return 0


if __name__ in {"__main__", "__mp_main__"}:
    sys.exit(main())
