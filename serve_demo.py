import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "web"
DEFAULT_CONFIG = ROOT / "config" / "demo_paths.json"
EXAMPLE_CONFIG = ROOT / "config" / "demo_paths.example.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Serve the semantic reconstruction demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args(argv)


def load_demo_config(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if EXAMPLE_CONFIG.exists():
        return json.loads(EXAMPLE_CONFIG.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Missing demo config: {path}")


def build_demo_payload(config: dict) -> dict:
    sample_name = config.get("sample_name", "kodim15")
    return {
        "pages": [1, 2, 3, 4],
        "hero_cards": config.get(
            "hero_cards",
            [
                f"{sample_name} / Kodak sample",
                "ImageTextCoding author model",
                "Mask-guided semantic reconstruction",
            ],
        ),
        "assets": {
            "original": config["assets"]["original"],
            "box": config["assets"]["page2_box"],
            "overlay": config["assets"]["page2_overlay"],
            "prior": config["assets"]["prior"],
            "global_restore": config["assets"]["global_restore"],
            "subject_restore_mock": config["assets"]["region_restore"],
        },
        "mask_route": config.get(
            "mask_route",
            ["manual subject selection", "SAM3 prompts", "mask merge", "region map"],
        ),
        "semantic_route": config.get(
            "semantic_route",
            ["global caption", "local face prompt", "local sweater prompt"],
        ),
        "llm_output": {
            "main_subject": config.get("main_subject", "young girl"),
            "visible_regions": config.get("visible_regions", ["background", "face", "hair", "sweater"]),
            "segmentation_guidance": config.get(
                "segmentation_guidance",
                "segment the image into background, face, hair and sweater regions",
            ),
            "semantic_tags": config.get("semantic_tags", ["portrait", "girl", "face", "sweater"]),
            "detail_tags": config.get(
                "detail_tags",
                ["painted face", "hair silhouette", "knit sweater texture"],
            ),
        },
        "subject_spots": config.get(
            "subject_spots",
            ["background / context", "face / subject", "sweater / texture"],
        ),
        "compression": config.get(
            "compression",
            {
                "bpp": "0.0576",
                "stream_bits": "33,980",
                "model": "ITC-Tuned",
            },
        ),
    }


def json_response(handler: BaseHTTPRequestHandler, status: int, payload: dict):
    body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.end_headers()
    handler.wfile.write(body)


def file_response(handler: BaseHTTPRequestHandler, path: Path):
    if not path.exists() or not path.is_file():
        return json_response(
            handler,
            HTTPStatus.NOT_FOUND,
            {"error": "file_not_found", "path": str(path)},
        )
    mime, _ = mimetypes.guess_type(str(path))
    body = path.read_bytes()
    handler.send_response(HTTPStatus.OK)
    handler.send_header("Content-Type", mime or "application/octet-stream")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.end_headers()
    handler.wfile.write(body)


def make_handler(payload: dict):
    class Handler(BaseHTTPRequestHandler):
        server_version = "SemanticReconstructionDemo/1.0"

        def do_GET(self):
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            if parsed.path in {"/", "/index.html"}:
                return file_response(self, WEB_ROOT / "index.html")
            if parsed.path == "/api/demo":
                return json_response(self, HTTPStatus.OK, payload)
            if parsed.path == "/media":
                media_path = query.get("path", [""])[0]
                if not media_path:
                    return json_response(self, HTTPStatus.BAD_REQUEST, {"error": "missing_path"})
                return file_response(self, Path(media_path))
            if parsed.path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            return json_response(self, HTTPStatus.NOT_FOUND, {"error": "not_found"})

        def log_message(self, format, *args):
            return

    return Handler


def main(argv=None):
    args = parse_args(argv)
    payload = build_demo_payload(load_demo_config(args.config))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(payload))
    print(f"Semantic reconstruction demo serving on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
